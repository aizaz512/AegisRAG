from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.vector_store import get_vector_store


_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
_DEFAULT_RRF_K = 60


@dataclass
class _BM25Snapshot:
    """In-memory lexical index built from the Chroma collection."""

    documents: list[Document]
    tokenized_documents: list[list[str]]
    bm25: BM25Okapi


_snapshot: _BM25Snapshot | None = None
_snapshot_lock = threading.RLock()


def tokenize(text: str) -> list[str]:
    """Apply the same basic normalization to indexed text and user queries."""
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def invalidate_bm25_index() -> None:
    """Force the lexical index to rebuild after document ingestion/deletion."""
    global _snapshot
    with _snapshot_lock:
        _snapshot = None


def _build_bm25_snapshot() -> _BM25Snapshot:
    raw: dict[str, Any] = get_vector_store().get(include=["documents", "metadatas"])
    raw_documents = raw.get("documents") or []
    raw_metadatas = raw.get("metadatas") or []

    documents: list[Document] = []
    tokenized_corpus: list[list[str]] = []

    for text, metadata in zip(raw_documents, raw_metadatas):
        if not isinstance(text, str) or not text.strip():
            continue

        tokens = tokenize(text)
        if not tokens:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata=dict(metadata or {}),
            )
        )
        tokenized_corpus.append(tokens)

    if not documents:
        raise ValueError("No indexed document chunks are available for hybrid search.")

    return _BM25Snapshot(
        documents=documents,
        tokenized_documents=tokenized_corpus,
        bm25=BM25Okapi(tokenized_corpus),
    )


def _get_bm25_snapshot() -> _BM25Snapshot:
    global _snapshot
    with _snapshot_lock:
        if _snapshot is None:
            _snapshot = _build_bm25_snapshot()
        return _snapshot


def _document_key(document: Document) -> tuple[str, str]:
    """Create a stable key shared by Chroma and BM25 result objects."""
    metadata = document.metadata or {}
    document_id = str(metadata.get("document_id", "unknown"))
    chunk_index = metadata.get("chunk_index")

    if chunk_index is not None:
        return document_id, str(chunk_index)

    # Defensive fallback for records created without document/chunk metadata.
    source = str(metadata.get("source", "unknown"))
    page = str(metadata.get("page", "unknown"))
    return document_id, f"{source}:{page}:{hash(document.page_content)}"


def fuse_ranked_results(
    dense_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    rank_constant: int = _DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """Combine ranked dense and BM25 lists with Reciprocal Rank Fusion.

    RRF uses rank positions, not the raw Chroma distance or BM25 score, because
    those raw scores have different scales and should not be added directly.
    """
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

    fused: dict[tuple[str, str], dict[str, Any]] = {}

    def add_ranked_list(
        results: list[tuple[Document, float]],
        rank_field: str,
        raw_score_field: str,
    ) -> None:
        for rank, (document, raw_score) in enumerate(results, start=1):
            key = _document_key(document)
            item = fused.setdefault(
                key,
                {
                    "document": document,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_distance": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                },
            )
            item[rank_field] = rank
            item[raw_score_field] = float(raw_score)
            item["rrf_score"] += 1.0 / (rank_constant + rank)

    add_ranked_list(dense_results, "dense_rank", "dense_distance")
    add_ranked_list(bm25_results, "bm25_rank", "bm25_score")

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            min(
                item["dense_rank"] or 10**9,
                item["bm25_rank"] or 10**9,
            ),
        ),
    )


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rank_constant: int = _DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """Run dense vector retrieval + BM25 keyword retrieval + RRF fusion."""
    query_tokens = tokenize(query)
    if not query_tokens:
        raise ValueError("The query must contain at least one searchable term.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if candidate_k < top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k.")

    store = get_vector_store()
    dense_matches = store.similarity_search_with_score(query=query, k=candidate_k)

    snapshot = _get_bm25_snapshot()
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
        # Do not add documents with no matching query terms. BM25 scores can
        # be zero or negative for common terms, so score > 0 is not a safe test.
        if not query_term_set.intersection(document_terms):
            continue
        lexical_matches.append((snapshot.documents[index], score))
        if len(lexical_matches) >= candidate_k:
            break

    fused = fuse_ranked_results(
        dense_results=dense_matches,
        bm25_results=lexical_matches,
        rank_constant=rank_constant,
    )
    return fused[:top_k]
