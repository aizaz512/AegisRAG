from __future__ import annotations

import app.citation_verifier as verifier


def test_q014_plans_only_the_eight_token_budget_rows(monkeypatch):
    rows = [
        "Item Example token budget",
        "Instructions 1,000",
        "Conversation history 2,000",
        "Documents 4,000",
        "Question 500",
        "Expected output 1,000",
        "Total 8,500",
        "Limit in example 10,000",
        "Remaining in simple budget 1,500",
    ]
    evidence = {"S1": "\n".join(rows)}
    monkeypatch.setattr(verifier, "_aegis_v2_page_lines", lambda _e, _s: [[("S1", x) for x in rows]])
    question = "List the example token allocations for instructions, conversation history, documents, question, expected output, total, limit, and remaining budget."

    plan = verifier._build_structural_requirement_plan(question, evidence, [])

    assert plan is not None and plan["verified"] is True
    assert len(plan["requirements"]) == 8
    joined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    assert "instructions: 1,000" in joined
    assert "remaining in simple budget: 1,500" in joined
    assert "calculate input and output costs" not in joined


def test_q025_plans_temperature_paragraph_not_neighboring_task_table():
    paragraph = (
        "Temperature influences how varied or predictable token selection is. "
        "Lower values usually make choices more focused; higher values often allow more variation. "
        "It does not make a model’s answer automatically true or creative, and some models do not support this setting."
    )
    evidence = {"S1": "Temperature\n" + paragraph + "\nTask Starting approach\nExtract invoice fields Low variation\nBrainstorm ideas Allow more variation"}
    question = "How does temperature influence token selection, and what limitations does the guide mention?"

    plan = verifier._build_structural_requirement_plan(question, evidence, [])

    assert plan is not None and plan["verified"] is True
    assert len(plan["requirements"]) == 3
    joined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    assert "lower values" in joined and "higher values" in joined
    assert "some models do not support this setting" in joined
    assert "invoice" not in joined and "brainstorm" not in joined


def test_q036_plans_the_six_model_selection_steps_not_neighboring_comparison_table(monkeypatch):
    lines = [
        ("S1", "Choose with evidence, not popularity"),
        ("S1", "Use this repeatable process for every AI feature you build."),
        ("S1", "1 Define the task"),
        ("S1", "Be specific: extract invoice number and total into JSON, not just read invoices."),
        ("S1", "2 Set requirements"),
        ("S1", "Decide acceptable error rate, latency, budget, privacy rules, context needs, and required modalities."),
        ("S1", "3 Shortlist candidates"),
        ("S1", "Use provider docs and relevant benchmarks to choose a few realistic candidates."),
        ("S1", "4 Test on your examples"),
        ("S1", "Use the same prompt and test set for each candidate; record outputs and known correct answers."),
        ("S1", "5 Compare results"),
        ("S1", "Measure accuracy or task success, latency, per-request cost, and failure types."),
        ("S1", "6 Choose and monitor"),
        ("S2", "Select the model that meets requirements; monitor it and re-test after changes."),
    ]
    evidence = {
        "S1": "\n".join(line for sid, line in lines if sid == "S1"),
        "S2": "Select the model that meets requirements; monitor it and re-test after changes.",
    }
    monkeypatch.setattr(verifier, "_aegis_v2_page_lines", lambda _e, _s: [lines])
    question = "Describe the six-step process for comparing and choosing AI model candidates."

    plan = verifier._build_structural_requirement_plan(question, evidence, [])

    assert plan is not None and plan["verified"] is True
    assert len(plan["requirements"]) == 6
    joined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    for phrase in ("define the task", "set requirements", "shortlist candidates", "test on your examples", "compare results", "choose and monitor"):
        assert phrase in joined
    assert "provider-hosted proprietary model" not in joined


def test_q026_output_limit_question_keeps_existing_planner_path(monkeypatch):
    question = "What do maximum output tokens and stop sequences do, and what support limitation applies to stop sequences?"
    base_plan = {"verified": True, "plan_method": "existing_plan", "requirements": []}
    monkeypatch.setattr(verifier, "_AEGIS_V3_BASE_STRUCTURAL_PLAN", lambda *_args: base_plan)

    plan = verifier._build_structural_requirement_plan(question, {}, [])

    assert plan is base_plan


def test_source_anchor_matching_accepts_evaluation_and_verification_forms():
    evaluation_plan = {
        "requirement": "evaluate on examples",
        "evidence_quotes": [{"source_id": "S1", "quote": "evaluate on examples"}],
    }
    verification_plan = {
        "requirement": "verify facts",
        "evidence_quotes": [{"source_id": "S1", "quote": "verify facts"}],
    }

    assert verifier._missing_source_requirement_anchors(evaluation_plan, "evaluation on examples") == []
    assert verifier._missing_source_requirement_anchors(verification_plan, "verification of facts") == []
