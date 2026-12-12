
from __future__ import annotations

import threading
from typing import Any, Sequence

from sentence_transformers import CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# CPU-friendly settings for the development laptop.
DEVICE = "cpu"
MAX_LENGTH = 384
DEFAULT_BATCH_SIZE = 4


# ============================================================
# MODEL MANAGEMENT
# ============================================================

_reranker: CrossEncoder | None = None

_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def get_reranker() -> CrossEncoder:
    """
    Load the Cross-Encoder only once.

    Subsequent requests reuse the already-loaded model.
    """

    global _reranker

    if _reranker is None:
        with _model_lock:

            # Check again after acquiring the lock.
            if _reranker is None:

                print(
                    f"Loading Cross-Encoder model: {MODEL_NAME}"
                )

                _reranker = CrossEncoder(
                    model_name_or_path=MODEL_NAME,
                    device=DEVICE,
                    max_length=MAX_LENGTH,
                    trust_remote_code=False,
                )

                print("Cross-Encoder loaded successfully!")

    return _reranker


# ============================================================
# SCORE CONVERSION
# ============================================================

def _convert_score(value: Any) -> float:
    """
    Convert a model output into a normal Python float.
    """

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, (list, tuple)):

        if len(value) != 1:
            raise ValueError(
                "Expected exactly one relevance score per passage."
            )

        value = value[0]

        if hasattr(value, "item"):
            value = value.item()

    return float(value)


# ============================================================
# PASSAGE SCORING
# ============================================================

def score_query_passages(
    query: str,
    passages: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[float]:
    """
    Score document passages against a user query.

    The Cross-Encoder processes each query-passage pair
    jointly and produces a relevance score.

    Higher scores indicate stronger relevance according
    to the model. They are not calibrated probabilities.
    """

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    if not passages:
        return []

    cleaned_passages: list[str] = []

    for index, passage in enumerate(passages):

        if not isinstance(passage, str):
            raise ValueError(
                f"Passage at index {index} must be a string."
            )

        cleaned = passage.strip()

        if not cleaned:
            raise ValueError(
                f"Passage at index {index} cannot be empty."
            )

        cleaned_passages.append(cleaned)

    # Build query-passage pairs.
    pairs = [
        (query, passage)
        for passage in cleaned_passages
    ]

    # Load the model on the first request.
    model = get_reranker()

    # Avoid concurrent CPU inference requests consuming
    # excessive memory on smaller machines.
    with _inference_lock:

        raw_scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

    scores = [
        _convert_score(score)
        for score in raw_scores
    ]

    if len(scores) != len(cleaned_passages):
        raise RuntimeError(
            "The Cross-Encoder returned an unexpected "
            "number of scores."
        )

    return scores


# ============================================================
# HYBRID RESULTS RERANKING
# ============================================================

def rerank_hybrid_results(
    query: str,
    hybrid_results: list[dict[str, Any]],
    top_k: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """
    Rerank existing Hybrid Search results using a Cross-Encoder.

    Preserves original information such as:

    - Document object
    - Dense rank
    - BM25 rank
    - Chroma distance
    - BM25 score
    - RRF score

    Adds:

    - rerank_score
    - rerank_rank
    """

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if not hybrid_results:
        return []

    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1.")

    passages: list[str] = []

    # Extract document text from Hybrid Search results.
    for index, item in enumerate(hybrid_results):

        if not isinstance(item, dict):
            raise ValueError(
                f"Hybrid result at index {index} must be a dictionary."
            )

        document = item.get("document")

        if document is None:
            raise ValueError(
                f"Missing document at hybrid result index {index}."
            )

        content = getattr(document, "page_content", None)

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Invalid document content at index {index}."
            )

        passages.append(content)

    # Calculate Cross-Encoder relevance scores.
    scores = score_query_passages(
        query=query,
        passages=passages,
        batch_size=batch_size,
    )

    # Preserve the original Hybrid Search results.
    reranked_results: list[dict[str, Any]] = []

    for item, score in zip(
        hybrid_results,
        scores,
        strict=True,
    ):

        reranked_results.append(
            {
                **item,
                "rerank_score": score,
            }
        )

    # Higher Cross-Encoder scores rank first.
    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    # Assign the new ranking positions.
    for rank, item in enumerate(
        reranked_results,
        start=1,
    ):
        item["rerank_rank"] = rank

    # Return only the requested number of results.
    if top_k is not None:
        reranked_results = reranked_results[:top_k]

    return reranked_results
