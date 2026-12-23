from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from time import perf_counter
from typing import AsyncIterator
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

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
from app.metadata_store import (
    MetadataStoreError,
    create_conversation as save_conversation,
    delete_document as delete_document_metadata,
    get_conversation as read_conversation,
    get_document as read_document_metadata,
    list_documents as read_document_list,
    touch_conversation,
    upsert_document,
)
from app.security import CurrentUser, require_api_token
from app.vector_store import get_collection_count, get_vector_store


logger = logging.getLogger("aegisrag.api")


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """
    Manage persistent LangGraph checkpoint resources.

    Startup:
        Initialize PostgreSQL in production or SQLite for local development.

    Shutdown:
        Clear the compiled conversation graph and close the checkpoint pool/connection.
    """

    if settings.environment.casefold() == "production":
        if settings.auth_mode.casefold() != "supabase":
            raise RuntimeError("Supabase Auth is required in production.")
        if not settings.supabase_url or not settings.supabase_publishable_key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY are required.")
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is required in production.")
        if not settings.cors_origin_list or "*" in settings.cors_origin_list:
            raise RuntimeError("Production CORS must contain explicit trusted origins.")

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
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "ngrok-skip-browser-warning"],
)


@app.middleware("http")
async def request_observability_and_size_guard(request, call_next):
    """Attach a request ID, log safe timing metadata and reject oversized bodies."""
    supplied_id = request.headers.get("x-request-id", "").strip()
    if supplied_id and len(supplied_id) <= 64 and all(
        character.isalnum() or character in "-_" for character in supplied_id
    ):
        request_id = supplied_id
    else:
        request_id = str(uuid4())

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            request_size = int(content_length)
        except ValueError:
            response = JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
            )
            response.headers["X-Request-ID"] = request_id
            return response

        maximum_bytes = settings.request_body_max_mb * 1024 * 1024
        if request_size < 0 or request_size > maximum_bytes:
            response = JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds the configured size limit."},
            )
            response.headers["X-Request-ID"] = request_id
            return response

    started = perf_counter()
    response = await call_next(request)
    elapsed_ms = (perf_counter() - started) * 1000

    response.headers["X-Request-ID"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

    logger.info(
        "api_request method=%s path=%s status=%s duration_ms=%.1f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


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


@app.get("/api/v1/health/ready")
def readiness() -> dict[str, str]:
    """Deployment readiness probe; internal connection details are never returned."""
    try:
        get_vector_store().get(limit=1, include=["metadatas"])
        from app.graph.persistence import check_database_connection, get_checkpointer_backend
        if not check_database_connection():
            raise RuntimeError("Database readiness check failed.")
        return {
            "status": "ready",
            "database": get_checkpointer_backend(),
            "vector_store": "ready",
        }
    except Exception as exc:
        logger.exception("Readiness check failed.")
        raise HTTPException(status_code=503, detail="AegisRAG is not ready.") from exc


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
    user: CurrentUser = Depends(require_api_token),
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
            document_id = hashlib.sha256(
                user.id.encode("utf-8") + b"\0" + content
            ).hexdigest()[:24]

            # Production uploads are checked against the authenticated student's
            # existing registry before expensive parsing and embedding work.
            student_documents: list[dict] | None = None
            existing_document: dict | None = None
            if user.access_token:
                try:
                    student_documents = read_document_list(user)
                except MetadataStoreError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="Your document library is temporarily unavailable. Please retry.",
                    ) from exc

                existing_document = next(
                    (
                        row for row in student_documents
                        if row.get("document_id") == document_id
                    ),
                    None,
                )
                if (
                    existing_document is None
                    and len(student_documents) >= settings.max_documents_per_user
                ):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Your library is limited to "
                            f"{settings.max_documents_per_user} documents in this free pilot. "
                            "Delete an existing document before uploading another."
                        ),
                    )

            chunks, pages_read = load_and_split_document(
                filename,
                content,
            )
            uploaded_at = datetime.now(timezone.utc).isoformat()

            for chunk in chunks:
                chunk.metadata.update(
                    {
                        "document_id": document_id,
                        "owner_id": user.id,
                        "uploaded_at": uploaded_at,
                    }
                )

            store = get_vector_store()

            if student_documents is not None:
                try:
                    existing_chunk_count = int(
                        (existing_document or {}).get("chunk_count") or 0
                    )
                    current_user_chunk_count = sum(
                        int(row.get("chunk_count") or 0)
                        for row in student_documents
                    )
                    projected_user_chunks = (
                        current_user_chunk_count - existing_chunk_count + len(chunks)
                    )
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="Your document usage could not be checked. Please retry.",
                    ) from exc

                if projected_user_chunks > settings.max_chunks_per_user:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Your library is limited to {settings.max_chunks_per_user} "
                            "indexed text chunks in this free pilot. Delete documents "
                            "before adding more content."
                        ),
                    )

                try:
                    current_global_chunks = get_collection_count()
                except Exception as exc:
                    logger.exception("Could not determine the shared vector-store usage.")
                    raise HTTPException(
                        status_code=503,
                        detail="Document storage capacity is temporarily unavailable.",
                    ) from exc

                projected_global_chunks = (
                    max(0, current_global_chunks - existing_chunk_count) + len(chunks)
                )
                if projected_global_chunks > settings.max_global_chunks:
                    raise HTTPException(
                        status_code=507,
                        detail=(
                            "The shared free-pilot document capacity has been reached. "
                            "Please try again later or contact the administrator."
                        ),
                    )

            # Replace only the same user's previous copy of this document.
            owner_filter = {"$and": [{"owner_id": user.id}, {"document_id": document_id}]}
            store.delete(where=owner_filter)
            invalidate_bm25_index(user.id)

            chunk_ids = [
                f"{document_id}-{index}"
                for index in range(len(chunks))
            ]

            store.add_documents(
                documents=chunks,
                ids=chunk_ids,
            )

            if user.access_token:
                try:
                    upsert_document(
                        user,
                        document_id=document_id,
                        filename=filename,
                        content_sha256=hashlib.sha256(content).hexdigest(),
                        chunk_count=len(chunks),
                        pages_read=pages_read,
                    )
                except MetadataStoreError as exc:
                    store.delete(where=owner_filter)
                    invalidate_bm25_index(user.id)
                    raise HTTPException(
                        status_code=503,
                        detail="Document metadata could not be saved. Please retry.",
                    ) from exc

            # Rebuild the lexical cache for this tenant only.
            invalidate_bm25_index(user.id)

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
    user: CurrentUser = Depends(require_api_token),
) -> SearchResponse:
    """Baseline dense-only retrieval, retained for comparison."""

    try:
        matches = get_vector_store().similarity_search_with_score(
            query=request.query,
            k=request.top_k,
            filter={"owner_id": user.id},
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
            detail="Semantic search failed. Please retry.",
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
    user: CurrentUser = Depends(require_api_token),
) -> HybridSearchResponse:
    """Combine dense retrieval and BM25 using Reciprocal Rank Fusion."""

    try:
        matches = hybrid_search(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            owner_id=user.id,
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
            detail="Hybrid search failed. Please retry.",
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
    user: CurrentUser = Depends(require_api_token),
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
            owner_id=user.id,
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
            detail="Reranked search failed. Please retry.",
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
    user: CurrentUser = Depends(require_api_token),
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
            owner_id=user.id,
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
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Question answering failed. Please retry.",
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
    user: CurrentUser = Depends(require_api_token),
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
            owner_id=user.id,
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
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Graph question answering failed. Please retry.",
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
    user: CurrentUser = Depends(require_api_token),
) -> GraphChatResponse:
    """Run a persistent conversation backed by the SQLite checkpointer."""

    conversation_id = request.conversation_id or uuid4()

    try:
        if user.access_token:
            if request.conversation_id is None:
                save_conversation(user, conversation_id)
            elif read_conversation(user, conversation_id) is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")

        result = run_graph_chat(
            query=request.query,
            conversation_id=str(conversation_id),
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rank_constant=request.rank_constant,
            batch_size=request.batch_size,
            max_context_chars=request.max_context_chars,
            owner_id=user.id,
        )
        if user.access_token:
            touch_conversation(user, conversation_id)
        return GraphChatResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except GeminiGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail="The AI provider is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Conversation processing failed. Please retry.",
        ) from exc


# ============================================================
# DOCUMENT DELETE (PROTECTED)
# ============================================================

@app.delete("/api/v1/documents/{document_id}")
def remove_document(
    document_id: str,
    user: CurrentUser = Depends(require_api_token),
) -> dict[str, str]:
    """Delete only a document owned by the authenticated account."""
    document_id = document_id.strip()
    if not document_id or len(document_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid document identifier.")

    try:
        if user.access_token and read_document_metadata(user, document_id) is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        owner_filter = {"$and": [{"owner_id": user.id}, {"document_id": document_id}]}
        stored = get_vector_store().get(where=owner_filter, include=["metadatas"])
        if not (stored.get("ids") or []):
            raise HTTPException(status_code=404, detail="Document not found.")

        get_vector_store().delete(where=owner_filter)
        invalidate_bm25_index(user.id)

        if user.access_token and not delete_document_metadata(user, document_id):
            logger.error("Vector chunks were deleted but the document registry row remains.")
            raise HTTPException(
                status_code=503,
                detail="Document search data was removed, but its registry needs repair.",
            )

        return {"status": "deleted", "document_id": document_id}

    except HTTPException:
        raise
    except MetadataStoreError as exc:
        logger.exception("Document registry operation failed.")
        raise HTTPException(status_code=503, detail="Document metadata service is unavailable.") from exc
    except Exception as exc:
        logger.exception("Document deletion failed.")
        raise HTTPException(status_code=500, detail="Document could not be deleted.") from exc


# ============================================================
# DOCUMENT LISTING (PROTECTED)
# ============================================================

@app.get(
    "/api/v1/documents",
    response_model=DocumentListResponse,
    dependencies=[Depends(require_api_token)],
)
def list_documents(
    user: CurrentUser = Depends(require_api_token),
) -> DocumentListResponse:
    try:
        if user.access_token:
            rows = read_document_list(user)
            documents = [
                DocumentSummary(
                    document_id=str(row["document_id"]),
                    source=str(row["filename"]),
                    chunk_count=int(row["chunk_count"]),
                    extra={
                        "uploaded_at": row.get("uploaded_at"),
                        "pages_read": row.get("pages_read"),
                    },
                )
                for row in rows
            ]
            return DocumentListResponse(
                documents=documents,
                total_documents=len(documents),
            )

        raw = get_vector_store().get(
            where={"owner_id": user.id},
            include=["metadatas"],
        )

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
            detail="Could not list documents. Please retry.",
        ) from exc
