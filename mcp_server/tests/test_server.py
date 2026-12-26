from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp import Client

from mcp_server import server as server_module


class FakeVectorStore:
    def __init__(
        self,
        *,
        metadatas: list[dict[str, Any]] | None = None,
        documents: list[str] | None = None,
        source_metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.metadatas = metadatas or []
        self.documents = documents or []
        self.source_metadatas = source_metadatas or []

    def get(
        self,
        *,
        include: list[str],
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if where is not None:
            return {
                "documents": self.documents,
                "metadatas": self.source_metadatas,
            }
        return {"metadatas": self.metadatas}


def call_tool(name: str, arguments: dict[str, Any] | None = None):
    async def run():
        async with Client(server_module.mcp, raise_exceptions=True) as client:
            return await client.call_tool(name, arguments or {})
    return asyncio.run(run())


def parse_result(result) -> dict[str, Any]:
    assert result.is_error is not True
    assert result.content
    return json.loads(result.content[0].text)


def test_list_documents_groups_chunks(monkeypatch):
    store = FakeVectorStore(
        metadatas=[
            {"document_id": "doc-a", "source": "guide.pdf", "uploaded_at": "2026-12-01"},
            {"document_id": "doc-a", "source": "guide.pdf", "uploaded_at": "2026-12-01"},
            {"document_id": "doc-b", "source": "notes.md"},
        ]
    )
    monkeypatch.setattr(server_module, "_get_vector_store", lambda: store)

    payload = parse_result(call_tool("list_documents", {"limit": 10}))

    assert payload["total_documents"] == 2
    assert payload["returned_documents"] == 2
    by_id = {item["document_id"]: item for item in payload["documents"]}
    assert by_id["doc-a"]["chunk_count"] == 2
    assert by_id["doc-b"]["chunk_count"] == 1


def test_list_documents_applies_limit(monkeypatch):
    store = FakeVectorStore(
        metadatas=[
            {"document_id": f"doc-{i}", "source": f"file-{i}.txt"}
            for i in range(4)
        ]
    )
    monkeypatch.setattr(server_module, "_get_vector_store", lambda: store)

    payload = parse_result(call_tool("list_documents", {"limit": 2}))

    assert payload["total_documents"] == 4
    assert payload["returned_documents"] == 2


def test_search_uses_hybrid_retrieval_and_returns_source_metadata(monkeypatch):
    from types import SimpleNamespace

    document = SimpleNamespace(
        page_content="AegisRAG uses dense retrieval and BM25.",
        metadata={
            "document_id": "doc-a",
            "source": "architecture.pdf",
            "page": 3,
            "chunk_index": 4,
        },
    )
    monkeypatch.setattr(
        server_module,
        "_hybrid_search",
        lambda **kwargs: [
            {
                "document": document,
                "dense_rank": 1,
                "bm25_rank": 2,
                "rrf_score": 0.032,
            }
        ],
    )

    payload = parse_result(
        call_tool(
            "search_knowledge_base",
            {"query": "How does retrieval work?", "top_k": 5},
        )
    )

    assert payload["fusion_method"] == "reciprocal_rank_fusion"
    assert payload["result_count"] == 1
    result = payload["results"][0]
    assert result["document_id"] == "doc-a"
    assert result["source"] == "architecture.pdf"
    assert result["page"] == 3
    assert result["chunk_index"] == 4
    assert result["dense_rank"] == 1


def test_get_source_excerpt_returns_exact_chunk(monkeypatch):
    store = FakeVectorStore(
        documents=["first chunk", "target chunk"],
        source_metadatas=[
            {"document_id": "doc-a", "chunk_index": 1, "source": "notes.md"},
            {"document_id": "doc-a", "chunk_index": 2, "source": "notes.md", "page": 5},
        ],
    )
    monkeypatch.setattr(server_module, "_get_vector_store", lambda: store)

    payload = parse_result(
        call_tool(
            "get_source_excerpt",
            {"document_id": "doc-a", "chunk_index": 2, "max_chars": 200},
        )
    )

    assert payload["content"] == "target chunk"
    assert payload["page"] == 5
    assert payload["chunk_index"] == 2
    assert payload["truncated"] is False


def test_get_source_excerpt_rejects_unknown_chunk(monkeypatch):
    store = FakeVectorStore(
        documents=["first chunk"],
        source_metadatas=[{"document_id": "doc-a", "chunk_index": 1}],
    )
    monkeypatch.setattr(server_module, "_get_vector_store", lambda: store)

    result = call_tool(
        "get_source_excerpt",
        {"document_id": "doc-a", "chunk_index": 99, "max_chars": 200},
    )
    assert result.is_error is True
