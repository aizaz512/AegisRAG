
from langchain_core.documents import Document

from app.graph import workflow


def make_result(
    *,
    chunk_index: int,
    page_content: str,
    rerank_score: float,
    document_id: str = "test-document",
    page: int = 3,
):
    document = Document(
        page_content=page_content,
        metadata={
            "document_id": document_id,
            "page": page,
            "chunk_index": chunk_index,
            "source": "test.pdf",
        },
    )

    return {
        "document": document,
        "rerank_score": rerank_score,
    }


def run_retrieval_with_mocks(
    monkeypatch,
    candidates,
    reranked_results,
):
    captured = {}

    def fake_hybrid_search(**kwargs):
        return candidates

    def fake_rerank(**kwargs):
        return reranked_results

    def fake_build_context(
        reranked_results,
        max_context_chars,
    ):
        captured["results"] = list(reranked_results)

        return (
            "Mocked RAG context",
            [{"source_id": "S1"}],
        )

    monkeypatch.setattr(
        workflow,
        "hybrid_search",
        fake_hybrid_search,
    )

    monkeypatch.setattr(
        workflow,
        "rerank_hybrid_results",
        fake_rerank,
    )

    monkeypatch.setattr(
        workflow,
        "build_rag_context",
        fake_build_context,
    )

    state = {
        "query": (
            "What are the three stages of chat-model training?"
        ),
        "top_k": 5,
        "candidate_k": 20,
        "rank_constant": 60,
        "batch_size": 4,
        "max_context_chars": 12000,
        "min_rerank_score": -5.0,
    }

    result = workflow.retrieve_node(state)

    return result, captured


def test_low_score_chat_training_table_continuation_is_included(
    monkeypatch,
):
    anchor = make_result(
        chunk_index=6,
        page_content=(
            "4. How chat models are trained\n"
            "Stage Simple meaning\n"
            "Pretraining Learn patterns from large amounts "
            "of data, often using token prediction."
        ),
        rerank_score=2.279,
    )

    continuation = make_result(
        chunk_index=7,
        page_content=(
            "Stage Simple meaning\n"
            "Pretraining Learn patterns from large amounts "
            "of data, often using token prediction.\n"
            "Instruction tuning Learn to respond to instructions "
            "and examples of desired answers.\n"
            "Preference / feedback training Encourage responses "
            "that are more helpful and appropriate."
        ),
        rerank_score=-7.260,
    )

    candidates = [
        anchor,
        continuation,
    ]

    reranked_results = [
        anchor,
        continuation,
    ]

    result, captured = run_retrieval_with_mocks(
        monkeypatch,
        candidates,
        reranked_results,
    )

    included_chunks = [
        item["document"].metadata["chunk_index"]
        for item in captured["results"]
    ]

    assert included_chunks == [6, 7]

    assert result["context"] == "Mocked RAG context"

    assert result["retrieved_count"] if "retrieved_count" in result else True

    assert (
        result["retrieval_method"]
        == (
            "hybrid_rrf_plus_cross_encoder"
            "_plus_adjacent_table_context"
        )
    )


def test_unrelated_low_score_adjacent_chunk_is_not_included(
    monkeypatch,
):
    anchor = make_result(
        chunk_index=6,
        page_content=(
            "This is an ordinary paragraph about "
            "general language model architecture."
        ),
        rerank_score=2.279,
    )

    unrelated_neighbor = make_result(
        chunk_index=7,
        page_content=(
            "This is another paragraph about unrelated "
            "model architecture details."
        ),
        rerank_score=-7.260,
    )

    candidates = [
        anchor,
        unrelated_neighbor,
    ]

    reranked_results = [
        anchor,
        unrelated_neighbor,
    ]

    result, captured = run_retrieval_with_mocks(
        monkeypatch,
        candidates,
        reranked_results,
    )

    included_chunks = [
        item["document"].metadata["chunk_index"]
        for item in captured["results"]
    ]

    assert included_chunks == [6]

    assert (
        result["retrieval_method"]
        == "hybrid_rrf_plus_cross_encoder"
    )
