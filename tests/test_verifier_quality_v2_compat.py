from __future__ import annotations

from types import SimpleNamespace

import app.citation_verifier as verifier


def test_v2_compat_preserves_parsed_verification_model_identity(monkeypatch):
    expected = verifier.ClaimVerificationOutput(judgments=[
        verifier.ClaimJudgment(
            claim_id=1,
            verdict="supported",
            reason="Supported.",
            evidence_quotes=[],
        )
    ])
    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        verifier.types,
        "GenerateContentConfig",
        lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(
        verifier,
        "generate_content_with_retry",
        lambda *args, **kwargs: SimpleNamespace(parsed=expected),
    )
    assert verifier._request_structured_verification("test") is expected


def test_v2_compat_restores_structural_plan_method_identifier():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 10\nContent:\n"
        "5. Safeguards\n"
        "• Ground answers in trusted documents or data when appropriate.\n"
        "• Validate structure, types, ranges, and required fields; run arithmetic with code when possible.\n"
        "• Build a test set with known answers and measure error rates.\n"
        "• Use human review for uncertain or high-impact cases."
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc-1", "page": 10, "chunk_index": 27}]
    plan = verifier._build_structural_requirement_plan(
        "What safeguards does the guide recommend to reduce LLM errors?",
        evidence,
        sources,
    )
    assert plan is not None
    assert plan["plan_method"] == "source_heading_bullets_tables_and_atomic_clauses"


def test_v2_compat_failure_mode_table_is_recovered_across_chunks():
    evidence = {
        "S1": (
            "2. Common failure modes\n"
            "Failure                                                     Example\n"
            "Hallucination                                               Invents a citation or unsupported detail.\n"
            "Arithmetic mistake                                          Adds invoice totals incorrectly.\n"
            "Reasoning error                                             Misses a condition in a multi-step task.\n"
            "Instruction failure                                        Returns prose instead of required JSON.\n"
            "Prompt sensitivity                                          Changes answer when wording changes.\n"
            "Outdated knowledge                                          Uses an old version or price."
        ),
        "S2": (
            "Outdated knowledge                                          Uses an old version or price.\n"
            "Inconsistency                                               Similar prompts produce different outputs.\n"
            "3. Why models can make things up\nMore content follows."
        ),
    }
    sources = [
        {"source_id": "S1", "document_id": "doc-1", "page": 10, "chunk_index": 25},
        {"source_id": "S2", "document_id": "doc-1", "page": 10, "chunk_index": 26},
    ]
    plan = verifier._build_structural_requirement_plan(
        "List the common LLM failure modes and the examples given for them.",
        evidence,
        sources,
    )
    assert plan is not None
    requirements = [item["requirement"] for item in plan["requirements"]]
    assert len(requirements) == 7
    assert any("Hallucination" in item and "Invents a citation" in item for item in requirements)
    assert any("Inconsistency" in item and "different outputs" in item for item in requirements)
    assert all("Failure: Example" not in item for item in requirements)


def test_v2_compat_anchor_diagnostics_keep_original_plural_wording():
    planned = {
        "coverage_id": 1,
        "requirement": "Reasoning models may have different controls",
        "question_quote": "reasoning computation",
        "evidence_quotes": [{
            "source_id": "S1",
            "quote": "Reasoning models may have different controls",
        }],
    }
    missing = verifier._missing_source_requirement_anchors(
        planned,
        "More reasoning improves hard-task performance.",
    )
    assert "controls" in missing
