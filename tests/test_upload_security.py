
from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile
from langchain_core.documents import Document

from app import main
from app.security import CurrentUser

TEST_USER = CurrentUser(id="local-development", role="local")
AUTH_USER = CurrentUser(id="student-001", access_token="test-access-token")


class FakeVectorStore:
    def __init__(self):
        self.deleted = []
        self.added_documents = []
        self.added_ids = []

    def delete(self, *, where):
        self.deleted.append(where)

    def add_documents(self, *, documents, ids):
        self.added_documents.extend(documents)
        self.added_ids.extend(ids)


def make_upload(
    content: bytes,
    filename: str = "sample.txt",
) -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
    )


def run_upload(upload: UploadFile, user=TEST_USER):
    return asyncio.run(main.upload_document(upload, user=user))


def configure_successful_upload(monkeypatch, filename="sample.txt"):
    store = FakeVectorStore()
    captured = {}

    def fake_loader(received_filename, content):
        captured["filename"] = received_filename
        captured["content"] = content

        return [
            Document(
                page_content="A test document.",
                metadata={"source": received_filename},
            )
        ], None

    monkeypatch.setattr(
        main,
        "load_and_split_document",
        fake_loader,
    )
    monkeypatch.setattr(
        main,
        "get_vector_store",
        lambda: store,
    )
    monkeypatch.setattr(
        main,
        "invalidate_bm25_index",
        lambda owner_id=None: None,
    )

    return store, captured


def test_upload_accepts_valid_document(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1)

    store, captured = configure_successful_upload(monkeypatch)

    content = b"A valid test document."
    upload = make_upload(content)

    response = run_upload(upload)

    expected_id = hashlib.sha256(b"local-development\0" + content).hexdigest()[:24]

    assert response.status == "success"
    assert response.document_id == expected_id
    assert response.filename == "sample.txt"
    assert response.chunks_created == 1

    assert captured["content"] == content
    assert captured["filename"] == "sample.txt"

    assert store.deleted == [
        {"$and": [{"owner_id": "local-development"}, {"document_id": expected_id}]}
    ]

    assert len(store.added_documents) == 1
    assert store.added_ids == [f"{expected_id}-0"]

    assert store.added_documents[0].metadata["document_id"] == expected_id
    assert store.added_documents[0].metadata["owner_id"] == "local-development"
    assert upload.file.closed


def test_upload_rejects_file_over_configured_size(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1)

    store = FakeVectorStore()
    loader_called = False

    def fake_loader(*args):
        nonlocal loader_called
        loader_called = True
        raise AssertionError("Oversized document reached the loader.")

    monkeypatch.setattr(main, "load_and_split_document", fake_loader)
    monkeypatch.setattr(main, "get_vector_store", lambda: store)

    upload = make_upload(b"x" * (1024 * 1024 + 10))

    with pytest.raises(HTTPException) as exc:
        run_upload(upload)

    assert exc.value.status_code == 413
    assert loader_called is False
    assert store.added_documents == []
    assert upload.file.closed


def test_upload_accepts_file_exactly_at_size_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1)

    _, captured = configure_successful_upload(monkeypatch)

    content = b"x" * (1024 * 1024)
    upload = make_upload(content)

    response = run_upload(upload)

    assert response.status == "success"
    assert len(captured["content"]) == 1024 * 1024
    assert upload.file.closed


def test_upload_rejects_missing_filename(monkeypatch):
    upload = make_upload(b"Some content", filename="")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload)

    assert exc.value.status_code == 400
    assert upload.file.closed


def test_upload_sanitizes_windows_filename(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1)

    _, captured = configure_successful_upload(monkeypatch)

    upload = make_upload(
        b"Some content",
        filename=r"C:\fakepath\sample.txt",
    )

    response = run_upload(upload)

    assert response.filename == "sample.txt"
    assert captured["filename"] == "sample.txt"
    assert upload.file.closed


def test_upload_converts_validation_error_to_http_400(monkeypatch):
    def fake_loader(*args):
        raise ValueError("Unsupported file type.")

    monkeypatch.setattr(
        main,
        "load_and_split_document",
        fake_loader,
    )

    upload = make_upload(b"invalid content")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload)

    assert exc.value.status_code == 400
    assert "Unsupported file type" in exc.value.detail
    assert upload.file.closed


def test_upload_hides_internal_error_details(monkeypatch):
    def fake_loader(*args):
        raise RuntimeError("private database connection details")

    monkeypatch.setattr(
        main,
        "load_and_split_document",
        fake_loader,
    )

    upload = make_upload(b"valid-looking content")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload)

    assert exc.value.status_code == 500
    assert exc.value.detail == "Document ingestion failed."
    assert "private database" not in exc.value.detail
    assert upload.file.closed


def test_authenticated_upload_enforces_per_student_document_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "max_documents_per_user", 1)
    monkeypatch.setattr(
        main,
        "read_document_list",
        lambda user: [{"document_id": "another-document", "chunk_count": 1}],
    )
    store, _ = configure_successful_upload(monkeypatch)
    loader_called = False

    def fake_loader(*args):
        nonlocal loader_called
        loader_called = True
        return [Document(page_content="new content", metadata={})], None

    monkeypatch.setattr(main, "load_and_split_document", fake_loader)
    upload = make_upload(b"new document")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload, user=AUTH_USER)

    assert exc.value.status_code == 409
    assert "limited to 1 documents" in exc.value.detail
    assert loader_called is False
    assert store.deleted == []
    assert upload.file.closed


def test_authenticated_upload_enforces_per_student_chunk_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "max_documents_per_user", 10)
    monkeypatch.setattr(main.settings, "max_chunks_per_user", 2)
    monkeypatch.setattr(
        main,
        "read_document_list",
        lambda user: [{"document_id": "existing-document", "chunk_count": 2}],
    )
    store, _ = configure_successful_upload(monkeypatch)
    monkeypatch.setattr(main, "get_collection_count", lambda: 2)
    upload = make_upload(b"one more chunk")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload, user=AUTH_USER)

    assert exc.value.status_code == 409
    assert "limited to 2 indexed text chunks" in exc.value.detail
    assert store.deleted == []
    assert store.added_documents == []
    assert upload.file.closed


def test_authenticated_upload_enforces_global_collection_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "max_documents_per_user", 10)
    monkeypatch.setattr(main.settings, "max_chunks_per_user", 10)
    monkeypatch.setattr(main.settings, "max_global_chunks", 1)
    monkeypatch.setattr(main, "read_document_list", lambda user: [])
    store, _ = configure_successful_upload(monkeypatch)
    monkeypatch.setattr(main, "get_collection_count", lambda: 1)
    upload = make_upload(b"one more chunk")

    with pytest.raises(HTTPException) as exc:
        run_upload(upload, user=AUTH_USER)

    assert exc.value.status_code == 507
    assert "shared free-pilot document capacity" in exc.value.detail
    assert store.deleted == []
    assert store.added_documents == []
    assert upload.file.closed


def test_reuploading_same_content_does_not_consume_another_document_slot(monkeypatch):
    content = b"same document content"
    document_id = hashlib.sha256(
        AUTH_USER.id.encode("utf-8") + b"\\0" + content
    ).hexdigest()[:24]

    monkeypatch.setattr(main.settings, "max_documents_per_user", 1)
    monkeypatch.setattr(main.settings, "max_chunks_per_user", 2)
    monkeypatch.setattr(main.settings, "max_global_chunks", 10)
    monkeypatch.setattr(
        main,
        "read_document_list",
        lambda user: [{"document_id": document_id, "chunk_count": 1}],
    )
    store, _ = configure_successful_upload(monkeypatch)
    monkeypatch.setattr(main, "get_collection_count", lambda: 1)
    monkeypatch.setattr(main, "upsert_document", lambda *args, **kwargs: None)
    upload = make_upload(content)

    response = run_upload(upload, user=AUTH_USER)

    assert response.status == "success"
    assert response.document_id == document_id
    assert len(store.added_documents) == 1
    assert upload.file.closed
