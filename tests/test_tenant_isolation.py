from __future__ import annotations

from langchain_core.documents import Document

import app.hybrid_search as hybrid


class FakeStore:
    def __init__(self):
        self.dense_filters = []
        self.get_filters = []

    def similarity_search_with_score(self, *, query, k, filter):
        self.dense_filters.append(filter)
        owner = filter["owner_id"]
        return [(
            Document(
                page_content=f"private knowledge for {owner}",
                metadata={"owner_id": owner, "document_id": owner, "chunk_index": 0},
            ),
            0.1,
        )]

    def get(self, *, where, include):
        self.get_filters.append(where)
        owner = where["owner_id"]
        return {
            "documents": [f"private knowledge for {owner}"],
            "metadatas": [{
                "owner_id": owner,
                "document_id": owner,
                "chunk_index": 0,
                "source": f"{owner}.txt",
            }],
        }


def test_dense_and_bm25_retrieval_are_separated_by_owner(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(hybrid, "get_vector_store", lambda: store)
    hybrid.invalidate_bm25_index()

    alice = hybrid.hybrid_search("private knowledge", owner_id="alice", top_k=3, candidate_k=5)
    bob = hybrid.hybrid_search("private knowledge", owner_id="bob", top_k=3, candidate_k=5)

    assert store.dense_filters == [{"owner_id": "alice"}, {"owner_id": "bob"}]
    assert store.get_filters == [{"owner_id": "alice"}, {"owner_id": "bob"}]
    assert {item["document"].metadata["owner_id"] for item in alice} == {"alice"}
    assert {item["document"].metadata["owner_id"] for item in bob} == {"bob"}
    assert hybrid._snapshots["alice"] is not hybrid._snapshots["bob"]


def test_dense_search_discards_other_tenants_even_if_vector_adapter_leaks(monkeypatch):
    class LeakyStore(FakeStore):
        def similarity_search_with_score(self, *, query, k, filter):
            owner = filter["owner_id"]
            return [
                (Document("foreign passage", metadata={"owner_id": "other", "document_id": "foreign"}), 0.001),
                (Document(f"private knowledge for {owner}", metadata={"owner_id": owner, "document_id": owner}), 0.02),
            ]

    store = LeakyStore()
    monkeypatch.setattr(hybrid, "get_vector_store", lambda: store)
    hybrid.invalidate_bm25_index()

    results = hybrid.hybrid_search("private knowledge", owner_id="alice", top_k=5, candidate_k=5)
    assert all(item["document"].metadata["owner_id"] == "alice" for item in results)


def test_bm25_tenant_cache_is_bounded_and_evicts_least_recently_used(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(hybrid, "get_vector_store", lambda: store)
    monkeypatch.setattr(hybrid, "MAX_CACHED_TENANT_SNAPSHOTS", 2)
    hybrid.invalidate_bm25_index()

    hybrid.hybrid_search("private knowledge", owner_id="alice", top_k=1, candidate_k=2)
    hybrid.hybrid_search("private knowledge", owner_id="bob", top_k=1, candidate_k=2)
    # Alice is the least-recently-used cache entry after Bob's access.
    hybrid.hybrid_search("private knowledge", owner_id="charlie", top_k=1, candidate_k=2)

    assert list(hybrid._snapshots) == ["bob", "charlie"]

    # A later Alice request rebuilds its own snapshot without changing another tenant's data.
    hybrid.hybrid_search("private knowledge", owner_id="alice", top_k=1, candidate_k=2)
    assert list(hybrid._snapshots) == ["charlie", "alice"]
    assert all(
        row["document"].metadata["owner_id"] == owner
        for owner, items in (
            ("alice", hybrid.hybrid_search("private knowledge", owner_id="alice", top_k=1, candidate_k=2)),
            ("charlie", hybrid.hybrid_search("private knowledge", owner_id="charlie", top_k=1, candidate_k=2)),
        )
        for row in items
    )
