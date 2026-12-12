from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import rag_pipeline
from app.llm_service import (
    ABSTENTION_MESSAGE,
    validate_answer_citations,
)


# ============================================================
# TEST HELPERS
# ============================================================

def make_document(
    content: str = "The document discusses task requirements and latency.",
    source: str = "AI Engineering week 1.pdf",
    page: int = 11,
    chunk_index: int = 28,
) -> SimpleNamespace:
    """Create a lightweight document object for testing."""

    return SimpleNamespace(
        page_content=content,
        metadata={
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "document_id": "test-document-123",
        },
    )


def make_reranked_result(
    score: float = 0.75,
    content: str = "The document discusses task requirements and latency.",
) -> dict:
    """Create a mock Cross-Encoder result."""

    return {
        "document": make_document(content=content),
        "rerank_score": score,
        "rerank_rank": 1,
    }


def mock_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    reranked_results: list[dict],
) -> None:
    """Mock hybrid retrieval and Cross-Encoder reranking."""

    monkeypatch.setattr(
        rag_pipeline,
        "hybrid_search",
        lambda **kwargs: [{"mock_candidate": True}],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "rerank_hybrid_results",
        lambda **kwargs: reranked_results,
    )


# ============================================================
# CONTEXT CONSTRUCTION TESTS
# ============================================================

def test_build_rag_context_assigns_source_identifiers():
    results = [
        make_reranked_result(score=0.8),
        {
            "document": make_document(
                content="The second passage discusses evaluation.",
                page=12,
                chunk_index=32,
            ),
            "rerank_score": 0.6,
            "rerank_rank": 2,
        },
    ]

    context, sources = rag_pipeline.build_rag_context(
        reranked_results=results,
    )

    assert "[S1]" in context
    assert "[S2]" in context

    assert len(sources) == 2

    assert sources[0]["source_id"] == "S1"
    assert sources[0]["page"] == 11

    assert sources[1]["source_id"] == "S2"
    assert sources[1]["page"] == 12


def test_build_rag_context_handles_empty_results():
    context, sources = rag_pipeline.build_rag_context(
        reranked_results=[],
    )

    assert context == ""
    assert sources == []


def test_build_rag_context_rejects_invalid_context_limit():
    with pytest.raises(ValueError):
        rag_pipeline.build_rag_context(
            reranked_results=[],
            max_context_chars=100,
        )


# ============================================================
# CITATION VALIDATION TESTS
# ============================================================

def test_valid_citations_are_accepted():
    answer = (
        "Task requirements and latency matter [S1].\n\n"
        "Privacy is another consideration [S2]."
    )

    assert validate_answer_citations(
        answer=answer,
        allowed_source_ids={"S1", "S2"},
    ) is True


def test_unknown_citation_is_rejected():
    answer = "The document supports this statement [S99]."

    assert validate_answer_citations(
        answer=answer,
        allowed_source_ids={"S1", "S2"},
    ) is False


def test_uncited_factual_paragraph_is_rejected():
    answer = (
        "Task requirements are important [S1].\n\n"
        "Privacy requirements also matter."
    )

    assert validate_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    ) is False


def test_answer_without_citations_is_rejected():
    answer = "The document discusses AI model selection."

    assert validate_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    ) is False


def test_abstention_does_not_require_citations():
    assert validate_answer_citations(
        answer=ABSTENTION_MESSAGE,
        allowed_source_ids=set(),
    ) is True


# ============================================================
# RELEVANCE FILTERING TESTS
# ============================================================

def test_weak_passages_are_rejected_before_gemini(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify that weak Cross-Encoder results do not reach Gemini.
    """

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            make_reranked_result(score=-11.13),
            make_reranked_result(score=-11.20),
        ],
    )

    def fail_if_called(**kwargs):
        raise AssertionError(
            "Gemini should not run when every passage is below threshold."
        )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_grounded_answer",
        fail_if_called,
    )

    result = rag_pipeline.run_rag_pipeline(
        query="What is the capital of France?",
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["retrieved_count"] == 0
    assert result["generation_used"] is False

    assert (
        result["retrieval_method"]
        == "hybrid_rrf_plus_cross_encoder_relevance_filter"
    )


def test_relevant_passage_reaches_gemini(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify that a relevant passage reaches answer generation."""

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            make_reranked_result(score=0.75),
        ],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_grounded_answer",
        lambda **kwargs: (
            "Task requirements and latency matter [S1]."
        ),
    )

    result = rag_pipeline.run_rag_pipeline(
        query="Which factors should be considered?",
    )

    assert result["generation_used"] is True
    assert result["answer"].endswith("[S1].")

    assert result["retrieved_count"] == 1
    assert result["sources"][0]["source_id"] == "S1"


# ============================================================
# ANSWER SAFETY TESTS
# ============================================================

def test_fabricated_citation_causes_abstention(
    monkeypatch: pytest.MonkeyPatch,
):
    """A citation not present in context must not be returned."""

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            make_reranked_result(score=0.75),
        ],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_grounded_answer",
        lambda **kwargs: (
            "This answer uses an invented source [S99]."
        ),
    )

    result = rag_pipeline.run_rag_pipeline(
        query="Which factors should be considered?",
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["generation_used"] is True

    assert (
        result["retrieval_method"]
        == "hybrid_rrf_plus_cross_encoder_citation_validation"
    )


def test_gemini_abstention_returns_no_sources(
    monkeypatch: pytest.MonkeyPatch,
):
    """A model abstention should not expose irrelevant sources."""

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            make_reranked_result(score=0.75),
        ],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_grounded_answer",
        lambda **kwargs: ABSTENTION_MESSAGE,
    )

    result = rag_pipeline.run_rag_pipeline(
        query="A question not answered by the document.",
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["generation_used"] is True


def test_empty_retrieval_returns_abstention(
    monkeypatch: pytest.MonkeyPatch,
):
    """No retrieved candidates should result in an abstention."""

    monkeypatch.setattr(
        rag_pipeline,
        "hybrid_search",
        lambda **kwargs: [],
    )

    result = rag_pipeline.run_rag_pipeline(
        query="What does the document explain?",
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["candidate_count"] == 0
    assert result["generation_used"] is False