from __future__ import annotations

import hashlib
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import AsyncIterator
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.document_loader import load_and_split_document
from app.graph import (
    clear_conversation_graph_cache,
    run_graph_chat,
    run_graph_pipeline,
)
from app.graph.persistence import (
    close_checkpointer,
    initialize_checkpointer,
)
from app.hybrid_search import hybrid_search, invalidate_bm25_index
from app.llm_service import (
    GeminiConfigurationError,
    GeminiGenerationError,
)
from app.rag_pipeline import run_rag_pipeline
from app.reranking import (
    MODEL_NAME as RERANKER_MODEL_NAME,
    rerank_hybrid_results,
)
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentListResponse,
    DocumentSummary,
    GraphChatRequest,
    GraphChatResponse,
    HealthResponse,
    HybridSearchRequest,
    HybridSearchResponse,
    HybridSearchResult,
    IngestResponse,
    RerankedSearchRequest,
    RerankedSearchResponse,
    RerankedSearchResult,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.security import require_api_token
from app.vector_store import get_vector_store


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """
    Manage persistent SQLite checkpoint resources.

    Startup:
        Initialize the shared SQLite checkpointer.

    Shutdown:
        Clear the compiled conversation graph.
        Close the SQLite connection.
    """

    initialize_checkpointer()

    try:
        yield
    finally:
        clear_conversation_graph_cache()
        close_checkpointer()


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

app = FastAPI(
    title="AegisRAG API",
    description=(
        "Document ingestion, dense and hybrid retrieval, "
        "BM25, Reciprocal Rank Fusion, Cross-Encoder reranking, "
        "Gemini-powered Retrieval-Augmented Generation, "
        "LangGraph orchestration, and persistent conversations."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# HEALTH ENDPOINTS (PUBLIC)
# ============================================================

@app.get("/", response_model=HealthResponse)
def root() -> HealthResponse:
    return health()


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=app.version,
        embedding_model=settings.embedding_model,
        vector_store="Chroma (persistent local collection)",
    )


# ============================================================
# DOCUMENT UPLOAD (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/documents/upload",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_token)],
)
async def upload_document(
    file: UploadFile = File(...),
) -> IngestResponse:
    """Validate, process, and store an uploaded document."""

    try:
        # Handle both Windows and POSIX-style path separators so a client
        # cannot submit a path instead of a plain filename.
        raw_filename = file.filename or ""
        filename = PureWindowsPath(raw_filename.replace("/", "\\")).name
        filename = filename.strip()

        if not filename or filename in {".", ".."}:
            raise HTTPException(
                status_code=400,
                detail="A valid filename is required.",
            )

        max_bytes = settings.max_upload_mb * 1024 * 1024

        # Read at most one byte beyond the configured limit. This bounds the
        # amount read by this endpoint; configure an upstream body-size limit
        # as well when deploying behind a proxy or production ASGI server.
        content = await file.read(max_bytes + 1)

        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File exceeds the {settings.max_upload_mb} MB upload limit."
                ),
            )

        try:
            chunks, pages_read = load_and_split_document(
                filename,
                content,
            )

            document_id = hashlib.sha256(content).hexdigest()[:20]
            uploaded_at = datetime.now(timezone.utc).isoformat()

            for chunk in chunks:
                chunk.metadata.update(
                    {
                        "document_id": document_id,
                        "uploaded_at": uploaded_at,
                    }
                )

            store = get_vector_store()

            # Replace previous chunks if identical content was uploaded before.
            store.delete(where={"document_id": document_id})
            invalidate_bm25_index()

            chunk_ids = [
                f"{document_id}-{index}"
                for index in range(len(chunks))
            ]

            store.add_documents(
                documents=chunks,
                ids=chunk_ids,
            )

            # Ensure the keyword index is rebuilt on the next search.
            invalidate_bm25_index()

            return IngestResponse(
                status="success",
                document_id=document_id,
                filename=filename,
                chunks_created=len(chunks),
                pages_read=pages_read,
                message=(
                    "Document extracted, split, embedded, "
                    "and stored in Chroma."
                ),
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        except HTTPException:
            raise

        except Exception as exc:
            # Do not return storage, parser, model, or infrastructure details
            # to an API caller. Full exception details remain in server logs.
            raise HTTPException(
                status_code=500,
                detail="Document ingestion failed.",
            ) from exc

    finally:
        await file.close()


# ============================================================
# DENSE SEMANTIC SEARCH (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/search",
    response_model=SearchResponse,
    dependencies=[Depends(require_api_token)],
)
def semantic_search(
    request: SearchRequest,
) -> SearchResponse:
    """Baseline dense-only retrieval, retained for comparison."""

    try:
        matches = get_vector_store().similarity_search_with_score(
            query=request.query,
            k=request.top_k,
        )

        results: list[SearchResult] = []

        for document, distance in matches:
            metadata = document.metadata or {}
            results.append(
                SearchResult(
                    content=document.page_content,
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    chunk_index=metadata.get("chunk_index"),
                    document_id=metadata.get("document_id"),
                    distance=float(distance),
                )
            )

        return SearchResponse(
            query=request.query,
            results=results,
            result_count=len(results),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Semantic search failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# HYBRID SEARCH (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/hybrid-search",
    response_model=HybridSearchResponse,
    dependencies=[Depends(require_api_token)],
)
def hybrid_semantic_search(
    request: HybridSearchRequest,
) -> HybridSearchResponse:
    """Combine dense retrieval and BM25 using Reciprocal Rank Fusion."""

    try:
        matches = hybrid_search(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
        )

        results: list[HybridSearchResult] = []

        for item in matches:
            document = item["document"]
            metadata = document.metadata or {}
            results.append(
                HybridSearchResult(
                    content=document.page_content,
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    chunk_index=metadata.get("chunk_index"),
                    document_id=metadata.get("document_id"),
                    dense_rank=item["dense_rank"],
                    bm25_rank=item["bm25_rank"],
                    dense_distance=item["dense_distance"],
                    bm25_score=item["bm25_score"],
                    rrf_score=item["rrf_score"],
                )
            )

        return HybridSearchResponse(
            query=request.query,
            results=results,
            result_count=len(results),
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Hybrid search failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# HYBRID SEARCH + CROSS-ENCODER RERANKING (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/reranked-search",
    response_model=RerankedSearchResponse,
    dependencies=[Depends(require_api_token)],
)
def reranked_search(
    request: RerankedSearchRequest,
) -> RerankedSearchResponse:
    try:
        if request.candidate_k < request.top_k:
            raise ValueError(
                "candidate_k must be greater than or equal to top_k."
            )

        candidates = hybrid_search(
            query=request.query,
            top_k=request.candidate_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
        )

        reranked = rerank_hybrid_results(
            query=request.query,
            hybrid_results=candidates,
            top_k=request.top_k,
            batch_size=request.batch_size,
        )

        results: list[RerankedSearchResult] = []

        for item in reranked:
            document = item["document"]
            metadata = document.metadata or {}
            results.append(
                RerankedSearchResult(
                    content=document.page_content,
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    chunk_index=metadata.get("chunk_index"),
                    document_id=metadata.get("document_id"),
                    dense_rank=item["dense_rank"],
                    bm25_rank=item["bm25_rank"],
                    dense_distance=item["dense_distance"],
                    bm25_score=item["bm25_score"],
                    rrf_score=item["rrf_score"],
                    rerank_score=item["rerank_score"],
                    rerank_rank=item["rerank_rank"],
                )
            )

        return RerankedSearchResponse(
            query=request.query,
            results=results,
            result_count=len(results),
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            batch_size=request.batch_size,
            fusion_method="reciprocal_rank_fusion",
            reranker_model=RERANKER_MODEL_NAME,
            reranking_method="cross_encoder",
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Reranked search failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# ORIGINAL RAG QUESTION ANSWERING (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_api_token)],
)
def ask_documents(
    request: AskRequest,
) -> AskResponse:
    """Original sequential RAG endpoint."""

    try:
        result = run_rag_pipeline(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            batch_size=request.batch_size,
            max_context_chars=request.max_context_chars,
        )
        return AskResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"RAG question answering failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# LANGGRAPH RAG QUESTION ANSWERING (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/graph-ask",
    response_model=AskResponse,
    dependencies=[Depends(require_api_token)],
)
def graph_ask_documents(
    request: AskRequest,
) -> AskResponse:
    """Stateless LangGraph RAG endpoint."""

    try:
        result = run_graph_pipeline(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            batch_size=request.batch_size,
            max_context_chars=request.max_context_chars,
        )
        return AskResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"LangGraph question answering failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# PERSISTENT LANGGRAPH CONVERSATIONS (PROTECTED)
# ============================================================

@app.post(
    "/api/v1/graph-chat",
    response_model=GraphChatResponse,
    dependencies=[Depends(require_api_token)],
)
def graph_chat(
    request: GraphChatRequest,
) -> GraphChatResponse:
    """Run a persistent conversation backed by the SQLite checkpointer."""

    conversation_id = request.conversation_id or uuid4()

    try:
        result = run_graph_chat(
            query=request.query,
            conversation_id=str(conversation_id),
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            batch_size=request.batch_size,
            max_context_chars=request.max_context_chars,
        )
        return GraphChatResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Persistent graph chat failed: {type(exc).__name__}: {exc}"
            ),
        ) from exc


# ============================================================
# DOCUMENT LISTING (PROTECTED)
# ============================================================

@app.get(
    "/api/v1/documents",
    response_model=DocumentListResponse,
    dependencies=[Depends(require_api_token)],
)
def list_documents() -> DocumentListResponse:
    try:
        raw = get_vector_store().get(include=["metadatas"])

        grouped: dict[str, dict] = defaultdict(
            lambda: {
                "source": "unknown",
                "chunk_count": 0,
            }
        )

        for metadata in raw.get("metadatas") or []:
            metadata = metadata or {}
            document_id = str(metadata.get("document_id", "unknown"))

            grouped[document_id]["source"] = str(
                metadata.get("source", "unknown")
            )
            grouped[document_id]["chunk_count"] += 1
            grouped[document_id]["uploaded_at"] = metadata.get("uploaded_at")

        documents = [
            DocumentSummary(
                document_id=document_id,
                source=values["source"],
                chunk_count=values["chunk_count"],
                extra={"uploaded_at": values.get("uploaded_at")},
            )
            for document_id, values in sorted(grouped.items())
        ]

        return DocumentListResponse(
            documents=documents,
            total_documents=len(documents),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Could not list documents: {type(exc).__name__}: {exc}"
            ),
        ) from exc
