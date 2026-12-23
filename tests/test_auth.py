
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings


TEST_TOKEN = "test-token-for-aegisrag-only"


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("GET", "/api/v1/documents", {}),
        (
            "POST",
            "/api/v1/documents/upload",
            {"files": {"file": ("test.txt", b"test content", "text/plain")}},
        ),
        ("POST", "/api/v1/search", {"json": {"query": "test question"}}),
        ("POST", "/api/v1/hybrid-search", {"json": {"query": "test question"}}),
        ("POST", "/api/v1/reranked-search", {"json": {"query": "test question"}}),
        ("POST", "/api/v1/ask", {"json": {"query": "test question"}}),
        ("POST", "/api/v1/graph-ask", {"json": {"query": "test question"}}),
        ("POST", "/api/v1/graph-chat", {"json": {"query": "test question"}}),
    ],
)
def test_protected_routes_reject_missing_token(
    client,
    monkeypatch,
    method,
    path,
    kwargs,
):
    monkeypatch.setattr(settings, "api_token", TEST_TOKEN)

    response = client.request(method, path, **kwargs)

    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"


def test_protected_route_rejects_incorrect_token(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", TEST_TOKEN)

    response = client.get(
        "/api/v1/documents",
        headers={"Authorization": "Bearer incorrect-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Your session is missing, invalid, or expired. Please sign in again."


def test_protected_route_rejects_basic_auth(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", TEST_TOKEN)

    response = client.get(
        "/api/v1/documents",
        headers={"Authorization": "Basic incorrect-token"},
    )

    assert response.status_code == 401


def test_missing_server_token_fails_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "")

    response = client.get("/api/v1/documents")

    assert response.status_code == 503
    assert response.json()["detail"] == "Local API authentication is not configured."


def test_health_endpoint_remains_public(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "")

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_token_allows_protected_request(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", TEST_TOKEN)

    class FakeVectorStore:
        def get(self, *, include, where=None):
            assert where == {"owner_id": "local-development"}
            return {"metadatas": [], "ids": []}

    monkeypatch.setattr(
        main,
        "get_vector_store",
        lambda: FakeVectorStore(),
    )

    response = client.get(
        "/api/v1/documents",
        headers={"Authorization": f"Bearer {TEST_TOKEN}"},
    )

    assert response.status_code == 200
    assert response.json()["total_documents"] == 0



def test_request_has_correlation_id_and_security_headers(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "")
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.headers.get("x-request-id")
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_request_body_content_length_limit_returns_413(client, monkeypatch):
    monkeypatch.setattr(settings, "request_body_max_mb", 1)
    response = client.post(
        "/api/v1/ask",
        content=b"",
        headers={"Content-Length": str(2 * 1024 * 1024)},
    )
    assert response.status_code == 413
    assert response.headers.get("x-request-id")


def test_rate_limit_cache_is_bounded(monkeypatch):
    from types import SimpleNamespace

    from app import security
    from app.security import CurrentUser

    monkeypatch.setattr(security, "MAX_RATE_WINDOW_KEYS", 2)
    security._rate_windows.clear()
    request = SimpleNamespace(url=SimpleNamespace(path="/api/v1/search"))

    security._enforce_rate_limit(request, CurrentUser(id="alice"))
    security._enforce_rate_limit(request, CurrentUser(id="bob"))
    security._enforce_rate_limit(request, CurrentUser(id="charlie"))

    assert list(security._rate_windows) == [
        ("bob", "general"),
        ("charlie", "general"),
    ]
