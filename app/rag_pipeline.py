
from __future__ import annotations

import logging
import math
from typing import Any

from app.hybrid_search import hybrid_search
from app.llm_service import (
    ABSTENTION_MESSAGE,
    analyze_answer_citations,
    generate_grounded_answer,
    is_abstention_answer,
)
from app.reranking import MODEL_NAME, rerank_hybrid_results


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger(__name__)

# Temporary local debugging.
# Disable after the Q004 investigation.
LOG_REJECTED_GEMINI_ANSWER = False


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20
DEFAULT_RANK_CONSTANT = 60
DEFAULT_BATCH_SIZE = 4

DEFAULT_MAX_CONTEXT_CHARS = 12000

# Keep the existing relevance threshold.
# Adjacent continuation chunks receive a separate, controlled check.
MIN_RERANK_SCORE = -5.0

# Maximum additional Gemini generation attempts after
# the initial response fails citation validation.
MAX_CITATION_RETRIES = 1

INSUFFICIENT_EVIDENCE_MESSAGE = ABSTENTION_MESSAGE


# ============================================================
# ABSTENTION RESPONSE
# ============================================================

def _build_abstention_response(
    query: str,
    candidate_count: int,
    retrieval_method: str,
    generation_used: bool,
) -> dict[str, Any]:

    return {
        "query": query,
        "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
        "sources": [],
        "candidate_count": candidate_count,
        "retrieved_count": 0,
        "retrieval_method": retrieval_method,
        "reranker_model": MODEL_NAME,
        "generation_used": generation_used,
    }


# ============================================================
# DOCUMENT METADATA HELPERS
# ============================================================

def _get_document_metadata(
    document: Any,
) -> dict[str, Any]:
    """Return document metadata safely."""

    metadata = getattr(document, "metadata", None)

    if isinstance(metadata, dict):
        return metadata

    return {}


def _get_document_identity(
    document: Any,
) -> tuple[str, str] | None:
    """
    Identify the source document containing a chunk.

    Prefer document_id because filenames are not guaranteed to
    be unique. Fall back to source when document_id is unavailable.
    """

    metadata = _get_document_metadata(document)

    document_id = metadata.get("document_id")

    if document_id is not None:
        normalized_id = str(document_id).strip()

        if normalized_id:
            return ("document_id", normalized_id)

    source = metadata.get("source")

    if source is not None:
        normalized_source = str(source).strip()

        if normalized_source and normalized_source.lower() != "unknown":
            return ("source", normalized_source)

    return None


def _get_chunk_index(
    document: Any,
) -> int | None:
    """Read a valid chunk index from document metadata."""

    metadata = _get_document_metadata(document)
    value = metadata.get("chunk_index")

    if value is None or isinstance(value, bool):
        return None

    try:
        chunk_index = int(value)
    except (TypeError, ValueError, OverflowError):
        return None

    # Do not silently convert a fractional chunk index.
    if isinstance(value, float) and not value.is_integer():
        return None

    return chunk_index


# ============================================================
# ADJACENT CHUNK RECOVERY
# ============================================================

def include_adjacent_continuation_chunks(
    reranked_results: list[dict[str, Any]],
    relevant_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Preserve immediately adjacent chunks belonging to a relevant
    passage from the same source document.

    Why this is necessary:

    A document may split a meaningful explanation across multiple
    chunks. The first chunk can receive a strong Cross-Encoder score,
    while its continuation receives a lower score because it does
    not repeat the complete question context.

    We preserve a neighboring chunk only when:

    1. At least one result already passed the relevance threshold.
    2. Both chunks belong to the same document.
    3. Their chunk indexes differ by exactly one.
    4. The candidate has a finite numeric reranking score.

    This function does not rescue unrelated chunks, distant chunks,
    or chunks from a query where every result failed the threshold.
    """

    if not reranked_results or not relevant_results:
        return relevant_results

    selected_item_ids = {
        id(item)
        for item in relevant_results
    }

    # Build anchors exclusively from results that passed the
    # original relevance threshold.
    relevant_anchors: list[tuple[tuple[str, str], int]] = []

    for item in relevant_results:
        document = item.get("document")

        if document is None:
            continue

        document_identity = _get_document_identity(document)
        chunk_index = _get_chunk_index(document)

        if document_identity is None or chunk_index is None:
            continue

        relevant_anchors.append(
            (document_identity, chunk_index)
        )

    if not relevant_anchors:
        return relevant_results

    # Check rejected candidates against the original relevant anchors.
    # This avoids chaining multiple rejected chunks together.
    for item in reranked_results:
        if id(item) in selected_item_ids:
            continue

        document = item.get("document")

        if document is None:
            continue

        # A candidate without a valid finite score must not be rescued.
        score = item.get("rerank_score")

        if not isinstance(score, (int, float)):
            continue

        if isinstance(score, bool):
            continue

        if not math.isfinite(float(score)):
            continue

        document_identity = _get_document_identity(document)
        chunk_index = _get_chunk_index(document)

        if document_identity is None or chunk_index is None:
            continue

        for anchor_identity, anchor_chunk_index in relevant_anchors:
            same_document = (
                document_identity == anchor_identity
            )

            immediately_adjacent = (
                abs(chunk_index - anchor_chunk_index) == 1
            )

            if same_document and immediately_adjacent:
                selected_item_ids.add(id(item))

                logger.info(
                    "Preserving adjacent continuation chunk: "
                    "document=%s chunk_index=%s score=%.4f "
                    "anchor_chunk_index=%s",
                    document_identity,
                    chunk_index,
                    float(score),
                    anchor_chunk_index,
                )

                break

    # Preserve the original Cross-Encoder ranking order.
    return [
        item
        for item in reranked_results
        if id(item) in selected_item_ids
    ]


# ============================================================
# CONTEXT CONSTRUCTION
# ============================================================

def build_rag_context(
    reranked_results: list[dict[str, Any]],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, list[dict[str, Any]]]:

    if max_context_chars < 500:
        raise ValueError(
            "max_context_chars must be at least 500."
        )

    if not reranked_results:
        return "", []

    context_blocks: list[str] = []
    sources: list[dict[str, Any]] = []

    characters_used = 0

    for item in reranked_results:

        document = item.get("document")

        if document is None:
            continue

        content = getattr(
            document,
            "page_content",
            None,
        )

        if not isinstance(content, str) or not content.strip():
            continue

        metadata = _get_document_metadata(document)

        source_id = f"S{len(sources) + 1}"

        source_name = str(
            metadata.get("source", "unknown")
        )

        page = metadata.get("page")

        page_label = (
            str(page)
            if page is not None
            else "Unknown"
        )

        chunk_index = metadata.get("chunk_index")
        document_id = metadata.get("document_id")

        header = (
            f"[{source_id}]\n"
            f"Source: {source_name}\n"
            f"Page: {page_label}\n"
            f"Content:\n"
        )

        remaining = max_context_chars - characters_used

        available_content = remaining - len(header) - 2

        if available_content <= 100:
            break

        cleaned_content = content.strip()

        truncated = (
            len(cleaned_content) > available_content
        )

        if truncated:
            cleaned_content = (
                cleaned_content[:available_content - 20]
                + "\n[Passage truncated]"
            )

        block = (
            header
            + cleaned_content
            + "\n"
        )

        context_blocks.append(block)

        characters_used += len(block)

        sources.append(
            {
                "source_id": source_id,
                "source": source_name,
                "page": page,
                "chunk_index": chunk_index,
                "document_id": document_id,
                "rerank_score": item.get("rerank_score"),
                "rerank_rank": item.get("rerank_rank"),
                "truncated": truncated,
            }
        )

        if truncated:
            break

    context = "\n".join(context_blocks).strip()

    return context, sources


# ============================================================
# CITATION RETRY PROMPT
# ============================================================

def _build_citation_retry_question(
    original_query: str,
    diagnostics: dict[str, Any],
) -> str:
    """
    Ask Gemini to regenerate an answer with corrected citations.

    The original retrieved context remains unchanged.
    """

    failure_reasons = diagnostics.get(
        "reason_codes",
        [],
    )

    return f"""
{original_query}

IMPORTANT: REGENERATE YOUR ANSWER WITH CORRECT CITATIONS.

Your previous response did not pass citation validation.

Validation problems:
{", ".join(failure_reasons) or "Citation formatting error"}

Use only the document excerpts supplied in the context.

Requirements:

1. Answer the original question directly.
2. Do not invent facts or citations.
3. Use only source identifiers supplied in the context.
4. Every factual paragraph must contain at least one citation.
5. Every numbered list item must have its own citation.
6. Place citations at the end of the relevant sentence or list item.
7. Do not put factual claims in uncited headings.
8. Avoid unnecessary blank lines inside numbered lists.
9. You may group citations, for example [S1, S2].
10. Keep the answer concise and clear.

Regenerate the answer from the supplied evidence.
Do not refer to the previous validation attempt.

If the evidence is insufficient, return exactly:

{ABSTENTION_MESSAGE}
""".strip()


# ============================================================
# CITATION FAILURE LOGGING
# ============================================================

def _log_citation_validation_failure(
    query: str,
    answer: str,
    diagnostics: dict[str, Any],
    attempt: int,
) -> None:

    logger.warning("=" * 75)
    logger.warning(
        "AEGISRAG CITATION VALIDATION FAILURE - ATTEMPT %s",
        attempt,
    )

    logger.warning("Query: %s", query)

    logger.warning(
        "Reason codes: %s",
        diagnostics.get("reason_codes"),
    )

    logger.warning(
        "Detected citations: %s",
        diagnostics.get("unique_citation_ids"),
    )

    logger.warning(
        "Allowed source IDs: %s",
        diagnostics.get("allowed_source_ids"),
    )

    logger.warning(
        "Unknown source IDs: %s",
        diagnostics.get("unknown_source_ids"),
    )

    logger.warning(
        "Uncited paragraphs: %s",
        diagnostics.get("uncited_paragraphs"),
    )

    logger.warning(
        "Paragraphs with unknown IDs: %s",
        diagnostics.get("paragraphs_with_unknown_ids"),
    )

    if LOG_REJECTED_GEMINI_ANSWER:
        logger.warning(
            "BEGIN REJECTED ANSWER\n%s\nEND REJECTED ANSWER",
            answer,
        )

    logger.warning("=" * 75)


# ============================================================
# COMPLETE RAG PIPELINE
# ============================================================

def run_rag_pipeline(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rank_constant: int = DEFAULT_RANK_CONSTANT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    min_rerank_score: float = MIN_RERANK_SCORE,
    owner_id: str = "local-development",
) -> dict[str, Any]:

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    query = query.strip()

    if len(query) < 3:
        raise ValueError(
            "Question must contain at least 3 characters."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k."
        )

    if rank_constant < 1:
        raise ValueError(
            "rank_constant must be at least 1."
        )

    if batch_size < 1:
        raise ValueError(
            "batch_size must be at least 1."
        )

    if not math.isfinite(min_rerank_score):
        raise ValueError(
            "min_rerank_score must be a finite number."
        )

    if max_context_chars < 500:
        raise ValueError(
            "max_context_chars must be at least 500."
        )

    # --------------------------------------------------------
    # STEP 1: HYBRID RETRIEVAL
    # --------------------------------------------------------

    candidates = hybrid_search(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rank_constant=rank_constant,
        owner_id=owner_id,
    )

    if not candidates:
        return _build_abstention_response(
            query=query,
            candidate_count=0,
            retrieval_method="hybrid_rrf",
            generation_used=False,
        )

    # --------------------------------------------------------
    # STEP 2: CROSS-ENCODER RERANKING
    # --------------------------------------------------------

    reranked_results = rerank_hybrid_results(
        query=query,
        hybrid_results=candidates,
        top_k=top_k,
        batch_size=batch_size,
    )

    if not reranked_results:
        return _build_abstention_response(
            query=query,
            candidate_count=len(candidates),
            retrieval_method="hybrid_rrf_plus_cross_encoder",
            generation_used=False,
        )

    # --------------------------------------------------------
    # STEP 3: RELEVANCE FILTERING
    # --------------------------------------------------------

    relevant_results: list[dict[str, Any]] = []

    for item in reranked_results:

        score = item.get("rerank_score")

        if not isinstance(score, (int, float)):
            continue

        if isinstance(score, bool):
            continue

        score = float(score)

        if not math.isfinite(score):
            continue

        if score >= min_rerank_score:
            relevant_results.append(item)

    # Keep the existing protection against entirely weak retrieval.
    # Adjacent chunks are considered only after at least one passage
    # has passed the original relevance threshold.

    if not relevant_results:
        return _build_abstention_response(
            query=query,
            candidate_count=len(candidates),
            retrieval_method=(
                "hybrid_rrf_plus_cross_encoder_relevance_filter"
            ),
            generation_used=False,
        )

    # --------------------------------------------------------
    # STEP 3B: ADJACENT CONTINUATION RECOVERY
    # --------------------------------------------------------

    threshold_passed_count = len(relevant_results)

    relevant_results = include_adjacent_continuation_chunks(
        reranked_results=reranked_results,
        relevant_results=relevant_results,
    )

    rescued_count = (
        len(relevant_results) - threshold_passed_count
    )

    if rescued_count > 0:
        logger.info(
            "RAG adjacent-chunk recovery preserved %s "
            "additional continuation passage(s).",
            rescued_count,
        )

    # --------------------------------------------------------
    # STEP 4: BUILD GROUNDED CONTEXT
    # --------------------------------------------------------

    context, sources = build_rag_context(
        reranked_results=relevant_results,
        max_context_chars=max_context_chars,
    )

    if not context or not sources:
        return _build_abstention_response(
            query=query,
            candidate_count=len(candidates),
            retrieval_method=(
                "hybrid_rrf_plus_cross_encoder"
            ),
            generation_used=False,
        )

    allowed_source_ids = {
        source["source_id"]
        for source in sources
    }

    # --------------------------------------------------------
    # STEP 5: INITIAL GEMINI GENERATION
    # --------------------------------------------------------

    answer = generate_grounded_answer(
        question=query,
        context=context,
    )

    # --------------------------------------------------------
    # STEP 6: CITATION VALIDATION AND BOUNDED RETRY
    # --------------------------------------------------------

    for attempt in range(MAX_CITATION_RETRIES + 1):

        if is_abstention_answer(answer):
            return _build_abstention_response(
                query=query,
                candidate_count=len(candidates),
                retrieval_method=(
                    "hybrid_rrf_plus_cross_encoder"
                ),
                generation_used=True,
            )

        diagnostics = analyze_answer_citations(
            answer=answer,
            allowed_source_ids=allowed_source_ids,
        )

        if diagnostics["valid"]:
            logger.info(
                "AegisRAG citation validation passed "
                "on generation attempt %s.",
                attempt + 1,
            )

            return {
                "query": query,
                "answer": answer,
                "sources": sources,
                "candidate_count": len(candidates),
                "retrieved_count": len(sources),
                "retrieval_method": (
                    "hybrid_rrf_plus_cross_encoder"
                ),
                "reranker_model": MODEL_NAME,
                "generation_used": True,
            }

        _log_citation_validation_failure(
            query=query,
            answer=answer,
            diagnostics=diagnostics,
            attempt=attempt + 1,
        )

        # No more attempts. Fail closed.
        if attempt >= MAX_CITATION_RETRIES:
            break

        # ----------------------------------------------------
        # STEP 7: REGENERATE WITH CITATION CORRECTION
        # ----------------------------------------------------

        logger.warning(
            "Citation validation failed. "
            "Requesting one corrected Gemini response."
        )

        retry_question = _build_citation_retry_question(
            original_query=query,
            diagnostics=diagnostics,
        )

        answer = generate_grounded_answer(
            question=retry_question,
            context=context,
        )

    # --------------------------------------------------------
    # STEP 8: FINAL SAFE ABSTENTION
    # --------------------------------------------------------

    logger.error(
        "AegisRAG rejected the answer after %s generation attempts.",
        MAX_CITATION_RETRIES + 1,
    )

    return _build_abstention_response(
        query=query,
        candidate_count=len(candidates),
        retrieval_method=(
            "hybrid_rrf_plus_cross_encoder_citation_validation"
        ),
        generation_used=True,
    )
