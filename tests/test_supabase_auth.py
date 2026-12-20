from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException

from app import security
from app.config import settings


@pytest.fixture
def signing_pair(monkeypatch):
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    now = datetime.now(timezone.utc)
    user_id = str(uuid4())
    issuer = "https://aegis-test.supabase.co/auth/v1"
    monkeypatch.setattr(settings, "supabase_url", "https://aegis-test.supabase.co")
    monkeypatch.setattr(settings, "supabase_publishable_key", "sb_publishable_test")
    monkeypatch.setattr(
        security,
        "_get_jwks_client",
        lambda _: SimpleNamespace(
            get_signing_key_from_jwt=lambda _: SimpleNamespace(key=public_key)
        ),
    )
    return private_key, user_id, now, issuer


def make_token(pair, **overrides):
    private, user_id, now, issuer = pair
    claims = {
        "sub": user_id,
        "aud": "authenticated",
        "iss": issuer,
        "role": "authenticated",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
        "email": "student@example.com",
    }
    claims.update(overrides)
    return jwt.encode(claims, private, algorithm="ES256", headers={"kid": "unit-test-key"})


def test_supabase_jwt_returns_verified_user(signing_pair):
    token = make_token(signing_pair)
    user = security._verify_supabase_access_token(token)
    assert user.id == signing_pair[1]
    assert user.email == "student@example.com"
    assert user.access_token == token


@pytest.mark.parametrize("changes", [
    {"aud": "anon"},
    {"role": "service_role"},
    {"iss": "https://wrong-project.supabase.co/auth/v1"},
])
def test_supabase_jwt_rejects_invalid_claims(signing_pair, changes):
    with pytest.raises(HTTPException) as exc:
        security._verify_supabase_access_token(make_token(signing_pair, **changes))
    assert exc.value.status_code == 401


def test_supabase_jwt_rejects_expired_token(signing_pair):
    private, user_id, now, issuer = signing_pair
    token = jwt.encode(
        {
            "sub": user_id,
            "aud": "authenticated",
            "iss": issuer,
            "role": "authenticated",
            "iat": int((now - timedelta(hours=1)).timestamp()),
            "exp": int((now - timedelta(minutes=1)).timestamp()),
        },
        private,
        algorithm="ES256",
        headers={"kid": "unit-test-key"},
    )
    with pytest.raises(HTTPException):
        security._verify_supabase_access_token(token)


def test_supabase_hs256_tokens_are_verified_by_auth_server(monkeypatch, signing_pair):
    user_id = signing_pair[1]
    monkeypatch.setattr(
        security,
        "_verify_supabase_hs256_with_auth_server",
        lambda token: security.CurrentUser(id=user_id, access_token=token),
    )
    token = jwt.encode({"sub": user_id}, "legacy-secret-that-is-at-least-thirty-two-bytes-long", algorithm="HS256")
    user = security._verify_supabase_access_token(token)
    assert user.id == user_id
