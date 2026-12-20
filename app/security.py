from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from secrets import compare_digest
from uuid import UUID

import httpx
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient, PyJWKClientConnectionError

from app.config import settings

logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)
_ALLOWED_ASYMMETRIC_ALGORITHMS = {"ES256", "RS256", "EdDSA"}
# Protect process memory if many distinct account IDs touch the API.
MAX_RATE_WINDOW_KEYS = 10_000
_rate_windows: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
_rate_lock = threading.Lock()


@dataclass(frozen=True)
class CurrentUser:
    """Verified identity. The access token is hidden from repr and logs."""

    id: str
    email: str | None = None
    role: str = "authenticated"
    access_token: str | None = field(default=None, repr=False)


@lru_cache(maxsize=2)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    # Keep the cache bounded; Supabase's JWKS endpoint is itself edge-cached.
    return PyJWKClient(
        jwks_url,
        cache_keys=True,
        cache_jwk_set=True,
        lifespan=300,
        timeout=8,
    )


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Your session is missing, invalid, or expired. Please sign in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _user_id(value: object) -> str:
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as exc:
        raise _unauthorized() from exc


def _verify_supabase_hs256_with_auth_server(token: str) -> CurrentUser:
    """For legacy HS256 projects, ask Supabase Auth to verify the token."""
    base_url = settings.supabase_url.rstrip("/")
    try:
        response = httpx.get(
            f"{base_url}/auth/v1/user",
            headers={
                "apikey": settings.supabase_publishable_key,
                "Authorization": f"Bearer {token}",
            },
            timeout=httpx.Timeout(8.0, connect=4.0),
        )
    except httpx.HTTPError as exc:
        logger.warning("Supabase Auth user verification request failed.")
        raise HTTPException(
            status_code=503,
            detail="Authentication verification is temporarily unavailable.",
        ) from exc

    if response.status_code == 401 or response.status_code == 403:
        raise _unauthorized()
    if response.status_code != 200:
        logger.warning("Supabase Auth user verification returned HTTP %s.", response.status_code)
        raise HTTPException(
            status_code=503,
            detail="Authentication verification is temporarily unavailable.",
        )

    try:
        payload = response.json()
        user_id = _user_id(payload.get("id"))
        email = payload.get("email")
    except (ValueError, AttributeError) as exc:
        raise _unauthorized() from exc

    return CurrentUser(
        id=user_id,
        email=email if isinstance(email, str) else None,
        role="authenticated",
        access_token=token,
    )


def _verify_supabase_access_token(token: str) -> CurrentUser:
    base_url = settings.supabase_url.strip().rstrip("/")
    publishable_key = settings.supabase_publishable_key.strip()
    if not base_url or not publishable_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured on this server.",
        )

    try:
        header = jwt.get_unverified_header(token)
        algorithm = header.get("alg")

        if algorithm == "HS256":
            return _verify_supabase_hs256_with_auth_server(token)

        if algorithm not in _ALLOWED_ASYMMETRIC_ALGORITHMS:
            raise _unauthorized()

        issuer = f"{base_url}/auth/v1"
        jwks_url = f"{issuer}/.well-known/jwks.json"
        signing_key = _get_jwks_client(jwks_url).get_signing_key_from_jwt(token)

        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=[algorithm],
            audience="authenticated",
            issuer=issuer,
            leeway=30,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )

        if claims.get("role") != "authenticated":
            raise _unauthorized()

        user_id = _user_id(claims.get("sub"))
        email = claims.get("email")
        return CurrentUser(
            id=user_id,
            email=email if isinstance(email, str) else None,
            role="authenticated",
            access_token=token,
        )

    except HTTPException:
        raise
    except PyJWKClientConnectionError as exc:
        logger.warning("Supabase JWKS endpoint is unavailable.")
        raise HTTPException(
            status_code=503,
            detail="Authentication verification is temporarily unavailable.",
        ) from exc
    except (jwt.PyJWTError, KeyError, TypeError, ValueError) as exc:
        raise _unauthorized() from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> CurrentUser:
    """Authenticate a local developer token or a Supabase access token."""

    mode = settings.auth_mode.casefold()

    if mode == "supabase":
        if credentials is None or credentials.scheme.casefold() != "bearer":
            raise _unauthorized()
        return _verify_supabase_access_token(credentials.credentials)

    if mode != "local":
        raise HTTPException(
            status_code=503,
            detail="The configured authentication mode is not supported.",
        )

    if settings.environment.casefold() == "production":
        raise HTTPException(
            status_code=503,
            detail="Shared-token authentication is disabled in production.",
        )

    expected_token = settings.api_token.strip()
    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="Local API authentication is not configured.",
        )

    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise _unauthorized()

    token = credentials.credentials
    if not compare_digest(token.encode("utf-8"), expected_token.encode("utf-8")):
        raise _unauthorized()

    return CurrentUser(id="local-development", role="local")

def _enforce_rate_limit(request: Request, user: CurrentUser) -> None:
    """Per-user in-process limit. Add a gateway/WAF limit in multi-instance deployments."""
    path = request.url.path
    if path.endswith("/documents/upload"):
        group, limit = "upload", min(10, settings.rate_limit_per_minute)
    elif path.endswith(("/ask", "/graph-ask", "/graph-chat")):
        group, limit = "generation", min(20, settings.rate_limit_per_minute)
    else:
        group, limit = "general", settings.rate_limit_per_minute

    key = (user.id, group)
    now = time.monotonic()

    with _rate_lock:
        window = _rate_windows.get(key)
        if window is None:
            window = deque()
            _rate_windows[key] = window
        else:
            _rate_windows.move_to_end(key)

        while window and now - window[0] >= 60:
            window.popleft()

        if len(window) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please retry shortly.",
                headers={"Retry-After": "60"},
            )

        window.append(now)

        while len(_rate_windows) > MAX_RATE_WINDOW_KEYS:
            _rate_windows.popitem(last=False)


def require_api_token(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """Backward-compatible dependency name; returns the verified principal."""
    _enforce_rate_limit(request, user)
    return user


def get_api_auth_headers() -> dict[str, str]:
    """Shared-token helper used by local evaluation scripts only."""
    token = settings.api_token.strip()
    if settings.auth_mode.casefold() != "local" or not token:
        raise RuntimeError(
            "Evaluation helper requires local auth mode and AEGIS_API_TOKEN."
        )
    return {"Authorization": f"Bearer {token}"}
