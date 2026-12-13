
from __future__ import annotations

from secrets import compare_digest

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings


bearer_scheme = HTTPBearer(auto_error=False)


def require_api_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> None:
    """Reject requests without a valid configured Bearer token."""

    expected_token = settings.api_token.strip()

    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured.",
        )

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    supplied = credentials.credentials

    is_valid = compare_digest(
        supplied.encode("utf-8"),
        expected_token.encode("utf-8"),
    )

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_api_auth_headers() -> dict[str, str]:
    """Return authentication headers for trusted evaluation clients."""

    token = settings.api_token.strip()

    if not token:
        raise RuntimeError(
            "AEGIS_API_TOKEN is not configured. "
            "Set it in the local .env file before running evaluations."
        )

    return {
        "Authorization": f"Bearer {token}",
    }
