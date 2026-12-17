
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
    document_id: str = "test-document-123",
) -> SimpleNamespace:
    """Create a lightweight document object for testing."""

    return SimpleNamespace(
        page_content=content,
        metadata={
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "document_id": document_id,
        },
    )


def make_reranked_result(
    score: float = 0.75,
    content: str = "The document discusses task requirements and latency.",
    source: str = "AI Engineering week 1.pdf",
    page: int = 11,
    chunk_index: int = 28,
    document_id: str = "test-document-123",
    rerank_rank: int = 1,
) -> dict:
    """Create a mock Cross-Encoder result."""

    return {
        "document": make_document(
            content=content,
            source=source,
            page=page,
            chunk_index=chunk_index,
            document_id=document_id,
        ),
        "rerank_score": score,
        "rerank_rank": rerank_rank,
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
        make_reranked_result(
            content="The second passage discusses evaluation.",
            page=12,
            chunk_index=32,
            rerank_rank=2,
        ),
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
    Weak passages must remain rejected, even when they are adjacent.
    """

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            make_reranked_result(
                score=-11.13,
                chunk_index=6,
                rerank_rank=1,
            ),
            make_reranked_result(
                score=-11.20,
                chunk_index=7,
                rerank_rank=2,
            ),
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


def test_q006_adjacent_continuation_chunk_reaches_gemini(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Regression test for Q006.

    Chunk 6 contains the beginning of the training-stages section.
    Chunk 7 contains its continuation and all three stages.

    Chunk 7 has a score below -5.0, but it must survive because
    it immediately follows a relevant chunk in the same document.

    The unrelated chunk 0 must remain excluded.
    """

    chunk_6 = make_reranked_result(
        score=2.27949,
        content=(
            "4. How chat models are trained\n"
            "Stage Simple meaning\n"
            "Pretraining Learn patterns from large amounts "
            "of data, often using token prediction."
        ),
        page=3,
        chunk_index=6,
        document_id="q006-document",
        rerank_rank=1,
    )

    unrelated_chunk_0 = make_reranked_result(
        score=-6.2009,
        content=(
            "An unrelated introduction discussing general "
            "AI engineering concepts."
        ),
        page=1,
        chunk_index=0,
        document_id="q006-document",
        rerank_rank=2,
    )

    chunk_7 = make_reranked_result(
        score=-7.25995,
        content=(
            "Instruction tuning: learn to respond to "
            "instructions and examples of desired answers.\n"
            "Preference / feedback training: encourage "
            "responses that are more helpful and appropriate."
        ),
        page=3,
        chunk_index=7,
        document_id="q006-document",
        rerank_rank=3,
    )

    mock_retrieval(
        monkeypatch,
        reranked_results=[
            chunk_6,
            unrelated_chunk_0,
            chunk_7,
        ],
    )

    captured_context: dict[str, str] = {}

    def mock_generation(**kwargs):
        context = kwargs["context"]
        captured_context["value"] = context

        # The continuation must reach Gemini.
        assert "Instruction tuning" in context
        assert "Preference / feedback training" in context

        # The unrelated, non-adjacent passage must not be included.
        assert "unrelated introduction" not in context

        return (
            "The three stages are pretraining, instruction tuning, "
            "and preference or feedback training [S1, S2]."
        )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_grounded_answer",
        mock_generation,
    )

    result = rag_pipeline.run_rag_pipeline(
        query="What are the three stages of chat-model training described in the guide?",
    )

    assert result["generation_used"] is True
    assert result["answer"].endswith("[S1, S2].")

    assert result["retrieved_count"] == 2

    assert [
        source["chunk_index"]
        for source in result["sources"]
    ] == [6, 7]

    assert [
        source["source_id"]
        for source in result["sources"]
    ] == ["S1", "S2"]

    assert "Instruction tuning" in captured_context["value"]
    assert "Preference / feedback training" in captured_context["value"]


def test_adjacent_chunk_from_another_document_is_not_rescued():
    """Adjacent chunk indexes from different documents must not mix."""

    relevant = make_reranked_result(
        score=1.5,
        content="Relevant passage.",
        chunk_index=6,
        document_id="document-A",
    )

    unrelated = make_reranked_result(
        score=-7.0,
        content="Passage from another document.",
        chunk_index=7,
        document_id="document-B",
        rerank_rank=2,
    )

    results = rag_pipeline.include_adjacent_continuation_chunks(
        reranked_results=[relevant, unrelated],
        relevant_results=[relevant],
    )

    assert results == [relevant]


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
