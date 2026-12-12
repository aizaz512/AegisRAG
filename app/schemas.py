
from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


# ============================================================
# HEALTH
# ============================================================

class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    embedding_model: str
    vector_store: str


# ============================================================
# DENSE SEMANTIC SEARCH
# ============================================================

class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    content: str
    source: str
    page: int | None = None
    chunk_index: int | None = None
    document_id: str | None = None

    distance: float = Field(
        description="Chroma cosine distance; lower is a closer vector match."
    )


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    result_count: int


# ============================================================
# HYBRID SEARCH
# ============================================================

class HybridSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)

    top_k: int = Field(default=5, ge=1, le=20)

    candidate_k: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Number of candidates requested from each retriever before fusion.",
    )

    rank_constant: int = Field(
        default=60,
        ge=1,
        le=200,
    )


class HybridSearchResult(BaseModel):
    content: str
    source: str
    page: int | None = None
    chunk_index: int | None = None
    document_id: str | None = None

    dense_rank: int | None = Field(
        default=None,
        description="Position in dense vector results.",
    )

    bm25_rank: int | None = Field(
        default=None,
        description="Position in BM25 results.",
    )

    dense_distance: float | None = Field(
        default=None,
        description="Raw Chroma cosine distance; lower is closer.",
    )

    bm25_score: float | None = Field(
        default=None,
        description="Raw BM25 lexical relevance score.",
    )

    rrf_score: float = Field(
        description="Reciprocal Rank Fusion score; not a probability.",
    )


class HybridSearchResponse(BaseModel):
    query: str
    results: list[HybridSearchResult]
    result_count: int
    candidate_k: int
    rank_constant: int

    fusion_method: str = "reciprocal_rank_fusion"


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

class RerankedSearchRequest(BaseModel):
    query: str = Field(
        min_length=3,
        max_length=2000,
    )

    top_k: int = Field(default=5, ge=1, le=20)

    candidate_k: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Number of hybrid candidates to rerank.",
    )

    rank_constant: int = Field(
        default=60,
        ge=1,
        le=200,
    )

    batch_size: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Number of query-document pairs processed per inference batch.",
    )


class RerankedSearchResult(BaseModel):
    content: str
    source: str

    page: int | None = None
    chunk_index: int | None = None
    document_id: str | None = None

    # Original retrieval diagnostics
    dense_rank: int | None = None
    bm25_rank: int | None = None

    dense_distance: float | None = None
    bm25_score: float | None = None
    rrf_score: float

    # Cross-Encoder diagnostics
    rerank_score: float = Field(
        description=(
            "Raw Cross-Encoder relevance score. "
            "Higher indicates a stronger match; not a probability."
        )
    )

    rerank_rank: int = Field(
        ge=1,
        description="Final position after Cross-Encoder reranking.",
    )


class RerankedSearchResponse(BaseModel):
    query: str
    results: list[RerankedSearchResult]
    result_count: int

    candidate_k: int
    rank_constant: int
    batch_size: int

    fusion_method: str = "reciprocal_rank_fusion"

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    reranking_method: str = "cross_encoder"


# ============================================================
# PHASE 3: RAG QUESTION ANSWERING
# ============================================================

class AskRequest(BaseModel):
    """Request for document-grounded question answering."""

    query: str = Field(
        min_length=3,
        max_length=2000,
        description="Question to answer using uploaded documents.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of reranked passages used for context.",
    )

    candidate_k: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Number of hybrid candidates to retrieve before reranking.",
    )

    rank_constant: int = Field(
        default=60,
        ge=1,
        le=200,
        description="Reciprocal Rank Fusion rank constant.",
    )

    batch_size: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Cross-Encoder inference batch size.",
    )

    max_context_chars: int = Field(
        default=12000,
        ge=500,
        le=30000,
        description="Maximum characters included in the Gemini context.",
    )


class RAGSource(BaseModel):
    """Source metadata associated with a generated answer."""

    source_id: str = Field(
        description="Citation identifier used in the answer, such as S1.",
    )

    source: str

    page: int | None = None
    chunk_index: int | None = None
    document_id: str | None = None

    rerank_score: float | None = None

    rerank_rank: int = Field(ge=1)

    truncated: bool = False


class AskResponse(BaseModel):
    """Document-grounded answer and its source references."""

    query: str
    answer: str

    sources: list[RAGSource]

    candidate_count: int = Field(ge=0)
    retrieved_count: int = Field(ge=0)

    retrieval_method: str
    reranker_model: str

    generation_used: bool


# ============================================================
# PHASE 4: PERSISTENT GRAPH CHAT
# ============================================================

class GraphChatRequest(AskRequest):
    """
    Request for a persistent LangGraph conversation.

    Omit conversation_id to start a new conversation.
    Supply the returned ID to continue an existing conversation.
    """

    conversation_id: UUID | None = Field(
        default=None,
        description=(
            "Existing conversation ID. "
            "Omit this field to create a new conversation."
        ),
    )


class GraphChatResponse(AskResponse):
    """Grounded answer associated with a persistent conversation."""

    conversation_id: UUID = Field(
        description="ID to use for subsequent messages in this conversation."
    )


# ============================================================
# DOCUMENT INGESTION
# ============================================================

class IngestResponse(BaseModel):
    status: str
    document_id: str
    filename: str
    chunks_created: int
    pages_read: int | None = None
    message: str


# ============================================================
# DOCUMENT LISTING
# ============================================================

class DocumentSummary(BaseModel):
    document_id: str
    source: str
    chunk_count: int

    extra: dict[str, Any] = Field(
        default_factory=dict,
    )


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total_documents: int
