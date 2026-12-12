from __future__ import annotations

from types import SimpleNamespace

import app.graph.workflow as workflow


def test_graph_passes_original_question_to_question_coverage_verifier(monkeypatch):
    document = SimpleNamespace(
        page_content="The documented answer is available in this passage.",
        metadata={
            "source": "test_document.txt",
            "page": 1,
            "chunk_index": 0,
            "document_id": "test-document",
        },
    )
    monkeypatch.setattr(workflow, "hybrid_search", lambda **kwargs: [{"candidate": 1}])
    monkeypatch.setattr(
        workflow,
        "rerank_hybrid_results",
        lambda **kwargs: [{"document": document, "rerank_score": 1.25, "rerank_rank": 1}],
    )
    monkeypatch.setattr(
        workflow,
        "plan_question_requirements",
        lambda question, context, sources=None: {
            "verified": True,
            "requirements": [{
                "coverage_id": 1,
                "requirement": "State the documented answer.",
                "question_quote": question,
                "evidence_quotes": [{"source_id": "S1", "quote": "The documented answer is available in this passage."}],
            }],
        },
    )
    monkeypatch.setattr(
        workflow,
        "generate_grounded_answer",
        lambda question, context: "The documented answer is 42 [S1].",
    )
    captured_questions = []

    def fake_verify(answer, context, question=None, planned_requirements=None):
        captured_questions.append(question)
        assert planned_requirements[0]["requirement"] == "State the documented answer."
        return {"verified": True, "failed_claims": [], "question_coverage_verified": True}

    monkeypatch.setattr(workflow, "verify_answer_claims", fake_verify)
    original_question = "What is the documented answer?"
    workflow.build_rag_graph().invoke({"query": original_question})
    assert captured_questions == [original_question]


def test_abstention_identifies_question_coverage_failure():
    state = {
        "query": "List all requested details.",
        "answer": "A partial answer [S1].",
        "sources": [],
        "candidate_count": 1,
        "retrieval_method": "hybrid_rrf_plus_cross_encoder",
        "generation_used": True,
        "citation_diagnostics": {"valid": True},
        "claim_verification": {
            "verified": False,
            "question_coverage_verified": False,
            "failed_coverage": [{
                "coverage_id": 2,
                "requirement": "Include the final requested detail.",
                "validation_reason": "question_requirement_not_covered",
            }],
        },
    }
    result = workflow.finalize_abstention_node(state)
    assert result["final_response"]["retrieval_method"] == (
        "hybrid_rrf_plus_cross_encoder_question_coverage"
    )


def test_adjacent_overlapping_chunk_is_added_as_list_continuation():
    def item(text, index, score):
        document = SimpleNamespace(
            page_content=text,
            metadata={"source": "notes.pdf", "page": 10, "chunk_index": index, "document_id": "doc-1"},
        )
        return {"document": document, "rerank_score": score, "rerank_rank": index}

    first = item(
        "Common failure modes\nHallucination Invents a citation.\nArithmetic mistake Adds invoice totals.\nPrompt sensitivity Changes answer when wording changes.\nOutdated knowledge Uses an old version or price.",
        25, 5.8,
    )
    continuation = item(
        "Prompt sensitivity Changes answer when wording changes.\nOutdated knowledge Uses an old version or price.\nInconsistency Similar prompts produce different outputs.",
        26, -8.6,
    )
    unrelated = item("A different section about model hosting and deployment.", 27, -9.0)

    expanded, did_expand = workflow._expand_overlapping_adjacent_context(
        base_results=[first],
        reranked_results=[first, continuation, unrelated],
    )
    assert did_expand is True
    assert expanded == [first, continuation]


def test_requirement_planning_failure_uses_verified_coverage_fallback():
    state = {
        "coverage_plan": {"verified": False, "reason": "requirement_planning_unavailable"},
        "planned_requirements": [],
        "context": "[S1]\nSource: test\nPage: 1\nContent:\nEvidence.",
        "sources": [{"source_id": "S1"}],
    }
    assert workflow.route_after_requirement_planning(state) == "generate"
