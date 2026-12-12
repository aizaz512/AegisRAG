
from __future__ import annotations

from types import SimpleNamespace

import app.graph.workflow as workflow


def configure_supported_retrieval(monkeypatch):
    """Configure deterministic retrieval for graph tests."""

    document = SimpleNamespace(
        page_content="The documented answer is available in this passage.",
        metadata={
            "source": "test_document.txt",
            "page": 1,
            "chunk_index": 0,
            "document_id": "test-document",
        },
    )

    monkeypatch.setattr(
        workflow,
        "hybrid_search",
        lambda **kwargs: [{"candidate": 1}],
    )

    monkeypatch.setattr(
        workflow,
        "rerank_hybrid_results",
        lambda **kwargs: [
            {
                "document": document,
                "rerank_score": 1.25,
                "rerank_rank": 1,
            }
        ],
    )

    monkeypatch.setattr(
        workflow,
        "plan_question_requirements",
        lambda question, context, sources=None: {
            "verified": True,
            "reason": "test_plan",
            "requirements": [{
                "coverage_id": 1,
                "requirement": "State the documented answer.",
                "question_quote": question,
                "evidence_quotes": [{
                    "source_id": "S1",
                    "quote": "The documented answer is available in this passage.",
                }],
            }],
        },
    )


def verified_result():
    return {
        "verified": True,
        "question_coverage_verified": True,
        "method": "gemini_claim_entailment",
        "claim_count": 1,
        "supported_claim_count": 1,
        "failed_claims": [],
        "reason": "all_claims_supported",
        "error_type": None,
    }


def unsupported_result():
    return {
        "verified": False,
        "method": "gemini_claim_entailment",
        "claim_count": 1,
        "supported_claim_count": 0,
        "failed_claims": [
            {
                "claim_id": 1,
                "claim": "The answer contains an unsupported claim.",
                "source_ids": ["S1"],
                "verdict": "unsupported",
                "reason": "The passage does not support this claim.",
            }
        ],
        "reason": "one_or_more_claims_not_supported",
        "error_type": None,
    }


def run_test_graph():
    return workflow.build_rag_graph()


def test_graph_returns_valid_answer_without_retry(monkeypatch):

    configure_supported_retrieval(monkeypatch)

    calls = []

    def fake_generate(question, context):
        calls.append(question)
        return "The documented answer is 42 [S1]."

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        lambda **kwargs: verified_result(),
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == (
        "The documented answer is 42 [S1]."
    )

    assert response["generation_used"] is True
    assert response["retrieved_count"] == 1

    assert response["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder"
    )

    assert len(calls) == 1


def test_graph_retries_invalid_citation_once_then_succeeds(
    monkeypatch,
):

    configure_supported_retrieval(monkeypatch)

    calls = []

    responses = iter(
        [
            "The documented answer is 42.",
            "The documented answer is 42 [S1].",
        ]
    )

    def fake_generate(question, context):
        calls.append(question)
        return next(responses)

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        lambda **kwargs: verified_result(),
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == (
        "The documented answer is 42 [S1]."
    )

    assert response["generation_used"] is True
    assert len(calls) == 2

    assert "REGENERATE YOUR ANSWER" in calls[1]


def test_graph_retries_unsupported_claim_once_then_succeeds(
    monkeypatch,
):

    configure_supported_retrieval(monkeypatch)

    generation_calls = []
    verification_calls = []

    responses = iter(
        [
            "The answer is exactly 100 [S1].",
            "The documented answer is 42 [S1].",
        ]
    )

    def fake_generate(question, context):
        generation_calls.append(question)
        return next(responses)

    verification_results = iter(
        [
            unsupported_result(),
            verified_result(),
        ]
    )

    def fake_verify(answer, context, question=None, planned_requirements=None):
        verification_calls.append(answer)
        return next(verification_results)

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        fake_verify,
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == (
        "The documented answer is 42 [S1]."
    )

    assert len(generation_calls) == 2
    assert len(verification_calls) == 2

    assert "claim verification" in generation_calls[1].casefold()


def test_graph_abstains_when_claim_verification_fails_twice(
    monkeypatch,
):

    configure_supported_retrieval(monkeypatch)

    generation_calls = []

    def fake_generate(question, context):
        generation_calls.append(question)
        return "The answer is exactly 100 [S1]."

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        lambda **kwargs: unsupported_result(),
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == workflow.ABSTENTION_MESSAGE

    assert len(response["sources"]) == 1
    assert response["sources"][0]["source_id"] == "S1"
    assert response["retrieved_count"] == 1

    assert response["generation_used"] is True

    assert response["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder_claim_verification"
    )

    assert len(generation_calls) == 2


def test_graph_abstains_after_retry_is_exhausted(monkeypatch):

    configure_supported_retrieval(monkeypatch)

    calls = []

    def fake_generate(question, context):
        calls.append(question)
        return "This answer has no citation."

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        lambda **kwargs: verified_result(),
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == workflow.ABSTENTION_MESSAGE
    assert len(response["sources"]) == 1
    assert response["sources"][0]["source_id"] == "S1"
    assert response["retrieved_count"] == 1
    assert response["generation_used"] is True

    assert response["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder_citation_validation"
    )

    assert len(calls) == 2


def test_graph_abstains_when_retrieval_is_empty(monkeypatch):

    calls = []

    monkeypatch.setattr(
        workflow,
        "hybrid_search",
        lambda **kwargs: [],
    )

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        lambda **kwargs: calls.append(kwargs),
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        lambda **kwargs: calls.append(kwargs),
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == workflow.ABSTENTION_MESSAGE
    assert response["generation_used"] is False
    assert response["candidate_count"] == 0
    assert response["retrieved_count"] == 0

    assert response["retrieval_method"] == "hybrid_rrf"

    assert calls == []


def test_graph_abstains_when_all_passages_are_weak(monkeypatch):

    document = SimpleNamespace(
        page_content="Irrelevant test passage.",
        metadata={
            "source": "test_document.txt",
            "page": 1,
            "chunk_index": 0,
            "document_id": "test-document",
        },
    )

    monkeypatch.setattr(
        workflow,
        "hybrid_search",
        lambda **kwargs: [{"candidate": 1}],
    )

    monkeypatch.setattr(
        workflow,
        "rerank_hybrid_results",
        lambda **kwargs: [
            {
                "document": document,
                "rerank_score": -10.0,
                "rerank_rank": 1,
            }
        ],
    )

    def should_not_run(**kwargs):
        raise AssertionError(
            "Generation or verification must not run after weak retrieval."
        )

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        should_not_run,
    )

    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        should_not_run,
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == workflow.ABSTENTION_MESSAGE
    assert response["generation_used"] is False

    assert response["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder_relevance_filter"
    )


def test_graph_abstains_without_regenerating_when_verification_is_unavailable(
    monkeypatch,
):
    configure_supported_retrieval(monkeypatch)

    generation_calls = []
    verification_calls = []

    def fake_generate(question, context):
        generation_calls.append(question)
        return "The documented answer is 42 [S1]."

    def fake_verify(**kwargs):
        verification_calls.append(kwargs)
        return {
            "verified": False,
            "reason": "verification_unavailable",
            "question_coverage_verified": False,
            "failed_claims": [
                {"reason": "verification_service_error"}
            ],
            "error_type": "ServerError",
            "error_message": "Simulated temporary Gemini outage",
        }

    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        fake_generate,
    )
    monkeypatch.setattr(
        workflow,
        "verify_answer_claims",
        fake_verify,
    )

    result = run_test_graph().invoke(
        {"query": "What is the documented answer?"}
    )

    response = result["final_response"]

    assert response["answer"] == workflow.ABSTENTION_MESSAGE
    assert response["generation_used"] is True
    assert len(response["sources"]) == 1
    assert response["sources"][0]["source_id"] == "S1"
    assert response["retrieved_count"] == 1
    assert response["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder_verification_unavailable"
    )

    # The verifier outage must not trigger a second, unnecessary generation.
    assert len(generation_calls) == 1
    assert len(verification_calls) == 1
