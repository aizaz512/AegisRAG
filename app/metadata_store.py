from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import httpx

from app.config import settings
from app.security import CurrentUser


class MetadataStoreError(RuntimeError):
    """Safe category for Supabase metadata service failures."""


def _request(
    method: str,
    table: str,
    user: CurrentUser,
    *,
    params: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    prefer: str | None = None,
) -> list[dict[str, Any]]:
    if not user.access_token:
        raise MetadataStoreError("A verified Supabase access token is required.")
    if not settings.supabase_url or not settings.supabase_publishable_key:
        raise MetadataStoreError("Supabase metadata service is not configured.")

    headers = {
        "apikey": settings.supabase_publishable_key,
        "Authorization": f"Bearer {user.access_token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer

    try:
        response = httpx.request(
            method,
            f"{settings.supabase_url.rstrip('/')}/rest/v1/{table}",
            params=params,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(8.0, connect=4.0),
        )
    except httpx.HTTPError as exc:
        raise MetadataStoreError("Supabase metadata service is unavailable.") from exc

    if response.status_code == 204 or not response.content:
        return []
    if response.status_code >= 400:
        raise MetadataStoreError(
            f"Supabase metadata request failed with HTTP {response.status_code}."
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise MetadataStoreError("Supabase returned an invalid metadata response.") from exc
    if not isinstance(body, list):
        raise MetadataStoreError("Supabase returned an unexpected metadata response.")
    return [row for row in body if isinstance(row, dict)]


def upsert_document(
    user: CurrentUser,
    *,
    document_id: str,
    filename: str,
    content_sha256: str,
    chunk_count: int,
    pages_read: int | None,
) -> None:
    _request(
        "POST",
        "aegis_documents",
        user,
        params={"on_conflict": "document_id"},
        payload={
            "document_id": document_id,
            "owner_id": user.id,
            "filename": filename,
            "content_sha256": content_sha256,
            "chunk_count": chunk_count,
            "pages_read": pages_read,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        },
        prefer="resolution=merge-duplicates,return=minimal",
    )


def list_documents(user: CurrentUser) -> list[dict[str, Any]]:
    return _request(
        "GET",
        "aegis_documents",
        user,
        params={
            "select": "document_id,filename,chunk_count,pages_read,uploaded_at",
            "order": "uploaded_at.desc",
        },
    )


def get_document(user: CurrentUser, document_id: str) -> dict[str, Any] | None:
    rows = _request(
        "GET",
        "aegis_documents",
        user,
        params={"select": "document_id,filename", "document_id": f"eq.{document_id}", "limit": "1"},
    )
    return rows[0] if rows else None


def delete_document(user: CurrentUser, document_id: str) -> bool:
    rows = _request(
        "DELETE",
        "aegis_documents",
        user,
        params={"document_id": f"eq.{document_id}"},
        prefer="return=representation",
    )
    return bool(rows)


def create_conversation(user: CurrentUser, conversation_id: UUID) -> None:
    _request(
        "POST",
        "aegis_conversations",
        user,
        payload={
            "id": str(conversation_id),
            "owner_id": user.id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        prefer="return=minimal",
    )


def get_conversation(user: CurrentUser, conversation_id: UUID) -> dict[str, Any] | None:
    rows = _request(
        "GET",
        "aegis_conversations",
        user,
        params={"select": "id", "id": f"eq.{conversation_id}", "limit": "1"},
    )
    return rows[0] if rows else None


def touch_conversation(user: CurrentUser, conversation_id: UUID) -> None:
    rows = _request(
        "PATCH",
        "aegis_conversations",
        user,
        params={"id": f"eq.{conversation_id}"},
        payload={"updated_at": datetime.now(timezone.utc).isoformat()},
        prefer="return=representation",
    )
    if not rows:
        raise MetadataStoreError("The conversation could not be updated.")
