from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.vector_store import get_vector_store

_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
_DEFAULT_RRF_K = 60


@dataclass
class _BM25Snapshot:
    """A lexical index containing only one authenticated user's documents."""

    documents: list[Document]
    tokenized_documents: list[list[str]]
    bm25: BM25Okapi


# Bound cached per-user corpora to protect process memory on the single-instance profile.
MAX_CACHED_TENANT_SNAPSHOTS = 8
_snapshots: OrderedDict[str, _BM25Snapshot] = OrderedDict()
_snapshot_lock = threading.RLock()


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def invalidate_bm25_index(owner_id: str | None = None) -> None:
    """Invalidate one tenant's index, or all cached tenant indexes."""
    with _snapshot_lock:
        if owner_id is None:
            _snapshots.clear()
        else:
            _snapshots.pop(owner_id, None)


def _build_bm25_snapshot(owner_id: str) -> _BM25Snapshot:
    raw: dict[str, Any] = get_vector_store().get(
        where={"owner_id": owner_id},
        include=["documents", "metadatas"],
    )

    documents: list[Document] = []
    tokenized_corpus: list[list[str]] = []

    for text, metadata in zip(raw.get("documents") or [], raw.get("metadatas") or []):
        if not isinstance(text, str) or not text.strip():
            continue

        clean_metadata = dict(metadata or {})
        # Fail closed if the vector store returns a record without the requested tenant.
        if clean_metadata.get("owner_id") != owner_id:
            continue

        tokens = tokenize(text)
        if not tokens:
            continue

        documents.append(Document(page_content=text, metadata=clean_metadata))
        tokenized_corpus.append(tokens)

    if not documents:
        raise ValueError("No indexed document chunks are available for this account.")

    return _BM25Snapshot(
        documents=documents,
        tokenized_documents=tokenized_corpus,
        bm25=BM25Okapi(tokenized_corpus),
    )


def _get_bm25_snapshot(owner_id: str) -> _BM25Snapshot:
    if not owner_id:
        raise ValueError("An authenticated document owner is required.")

    with _snapshot_lock:
        snapshot = _snapshots.get(owner_id)
        if snapshot is not None:
            _snapshots.move_to_end(owner_id)
            return snapshot

        snapshot = _build_bm25_snapshot(owner_id)
        _snapshots[owner_id] = snapshot
        _snapshots.move_to_end(owner_id)

        while len(_snapshots) > MAX_CACHED_TENANT_SNAPSHOTS:
            _snapshots.popitem(last=False)

        return snapshot


def _document_key(document: Document) -> tuple[str, str]:
    metadata = document.metadata or {}
    document_id = str(metadata.get("document_id", "unknown"))
    chunk_index = metadata.get("chunk_index")

    if chunk_index is not None:
        return document_id, str(chunk_index)

    source = str(metadata.get("source", "unknown"))
    page = str(metadata.get("page", "unknown"))
    return document_id, f"{source}:{page}:{hash(document.page_content)}"


def fuse_ranked_results(
    dense_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    rank_constant: int = _DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

    fused: dict[tuple[str, str], dict[str, Any]] = {}

    def add_ranked_list(results, rank_field: str, raw_score_field: str) -> None:
        for rank, (document, raw_score) in enumerate(results, start=1):
            key = _document_key(document)
            item = fused.setdefault(key, {
                "document": document,
                "dense_rank": None,
                "bm25_rank": None,
                "dense_distance": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            })
            item[rank_field] = rank
            item[raw_score_field] = float(raw_score)
            item["rrf_score"] += 1.0 / (rank_constant + rank)

    add_ranked_list(dense_results, "dense_rank", "dense_distance")
    add_ranked_list(bm25_results, "bm25_rank", "bm25_score")

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            min(item["dense_rank"] or 10**9, item["bm25_rank"] or 10**9),
        ),
    )


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rank_constant: int = _DEFAULT_RRF_K,
    owner_id: str = "local-development",
) -> list[dict[str, Any]]:
    """Run dense retrieval and BM25 only over the selected owner's records."""

    query_tokens = tokenize(query)
    if not query_tokens:
        raise ValueError("The query must contain at least one searchable term.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if candidate_k < top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k.")
    if not owner_id:
        raise ValueError("An authenticated document owner is required.")

    store = get_vector_store()
    dense_matches = store.similarity_search_with_score(
        query=query,
        k=candidate_k,
        filter={"owner_id": owner_id},
    )
    # A second check protects against a faulty or mocked vector adapter.
    dense_matches = [
        (document, score)
        for document, score in dense_matches
        if (document.metadata or {}).get("owner_id") == owner_id
    ]

    snapshot = _get_bm25_snapshot(owner_id)
    lexical_scores = snapshot.bm25.get_scores(query_tokens)
    lexical_order = sorted(
        range(len(lexical_scores)),
        key=lambda index: float(lexical_scores[index]),
        reverse=True,
    )

    lexical_matches: list[tuple[Document, float]] = []
    query_term_set = set(query_tokens)
    for index in lexical_order:
        score = float(lexical_scores[index])
        document_terms = set(snapshot.tokenized_documents[index])
        if not query_term_set.intersection(document_terms):
            continue
        lexical_matches.append((snapshot.documents[index], score))
        if len(lexical_matches) >= candidate_k:
            break

    return fuse_ranked_results(
        dense_results=dense_matches,
        bm25_results=lexical_matches,
        rank_constant=rank_constant,
    )[:top_k]
