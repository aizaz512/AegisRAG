from __future__ import annotations

import app.citation_verifier as verifier


def make_context() -> str:
    return (
        "[S1]\n"
        "Source: coverage_test.txt\n"
        "Page: 1\n"
        "Content:\n"
        "The required first item is Alpha. "
        "The required second item is Beta.\n"
    )


def make_claim_judgments() -> list[verifier.ClaimJudgment]:
    return [
        verifier.ClaimJudgment(
            claim_id=1,
            verdict="supported",
            reason="The source directly supports the first item.",
            evidence_quotes=[verifier.EvidenceQuote(
                source_id="S1", quote="The required first item is Alpha."
            )],
        ),
        verifier.ClaimJudgment(
            claim_id=2,
            verdict="supported",
            reason="The source directly supports the second item.",
            evidence_quotes=[verifier.EvidenceQuote(
                source_id="S1", quote="The required second item is Beta."
            )],
        ),
    ]


def make_complete_output() -> verifier.ClaimVerificationOutput:
    return verifier.ClaimVerificationOutput(
        judgments=make_claim_judgments(),
        coverage_judgments=[
            verifier.QuestionCoverageJudgment(
                coverage_id=1,
                requirement="Identify the first required item.",
                question_quote="first required item",
                covered=True,
                answer_quote="first item is Alpha",
                reason="The answer explicitly identifies Alpha.",
            ),
            verifier.QuestionCoverageJudgment(
                coverage_id=2,
                requirement="Identify the second required item.",
                question_quote="second required item",
                covered=True,
                answer_quote="second item is Beta",
                reason="The answer explicitly identifies Beta.",
            ),
        ],
    )


def test_question_coverage_accepts_complete_answer(monkeypatch):
    monkeypatch.setattr(
        verifier, "_request_structured_verification",
        lambda prompt: make_complete_output(),
    )
    answer = (
        "The required first item is Alpha [S1]. "
        "The required second item is Beta [S1]."
    )
    result = verifier.verify_answer_claims(
        answer=answer,
        context=make_context(),
        question="What are the first required item and second required item?",
    )
    assert result["verified"] is True
    assert result["question_coverage_verified"] is True
    assert result["coverage_count"] == 2
    assert result["covered_requirement_count"] == 2
    assert result["failed_coverage"] == []


def test_question_coverage_fails_when_requested_requirement_is_missing(monkeypatch):
    output = verifier.ClaimVerificationOutput(
        judgments=[make_claim_judgments()[0]],
        coverage_judgments=[
            verifier.QuestionCoverageJudgment(
                coverage_id=1,
                requirement="Identify the first required item.",
                question_quote="first required item",
                covered=True,
                answer_quote="first item is Alpha",
                reason="The first item is present.",
            ),
            verifier.QuestionCoverageJudgment(
                coverage_id=2,
                requirement="Identify the second required item.",
                question_quote="second required item",
                covered=False,
                answer_quote=None,
                reason="The answer omits the second item.",
            ),
        ],
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="The required first item is Alpha [S1].",
        context=make_context(),
        question="What are the first required item and second required item?",
    )
    assert result["verified"] is False
    assert result["question_coverage_verified"] is False
    assert len(result["failed_coverage"]) == 1
    assert result["failed_coverage"][0]["requirement"].startswith("Identify the second")
    assert result["failed_coverage"][0]["validation_reason"] == "question_requirement_not_covered"


def test_question_coverage_rejects_question_quote_not_in_original_question(monkeypatch):
    output = make_complete_output()
    output.coverage_judgments[0].question_quote = "not in the question"
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer=(
            "The required first item is Alpha [S1]. "
            "The required second item is Beta [S1]."
        ),
        context=make_context(),
        question="What are the first required item and second required item?",
    )
    assert result["verified"] is False
    assert result["failed_coverage"][0]["validation_reason"] == (
        "question_quote_not_found_in_original_question"
    )


def test_question_coverage_rejects_answer_quote_not_in_answer(monkeypatch):
    output = make_complete_output()
    output.coverage_judgments[0].answer_quote = "The answer says something else"
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer=(
            "The required first item is Alpha [S1]. "
            "The required second item is Beta [S1]."
        ),
        context=make_context(),
        question="What are the first required item and second required item?",
    )
    assert result["verified"] is False
    assert result["failed_coverage"][0]["validation_reason"] == (
        "covered_requirement_missing_exact_answer_quote"
    )


def test_claim_only_call_remains_backward_compatible(monkeypatch):
    output = verifier.ClaimVerificationOutput(judgments=[make_claim_judgments()[0]])
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="The required first item is Alpha [S1].",
        context=make_context(),
    )
    assert result["verified"] is True
    assert result["question_coverage_verified"] is None
    assert result["coverage_count"] == 0


def make_planned_requirements():
    return [{
        "coverage_id": 1,
        "requirement": "Identify the first required item as Alpha.",
        "question_quote": "first required item",
        "evidence_quotes": [{"source_id": "S1", "quote": "The required first item is Alpha."}],
    }, {
        "coverage_id": 2,
        "requirement": "Identify the second required item as Beta.",
        "question_quote": "second required item",
        "evidence_quotes": [{"source_id": "S1", "quote": "The required second item is Beta."}],
    }]


def test_requirement_planner_validates_exact_question_and_evidence_quotes(monkeypatch):
    plan = verifier.QuestionRequirementPlan(requirements=[
        verifier.PlannedQuestionRequirement(
            coverage_id=1,
            requirement="Identify the first required item as Alpha.",
            question_quote="first required item",
            evidence_quotes=[verifier.EvidenceQuote(source_id="S1", quote="The required first item is Alpha.")],
        ),
        verifier.PlannedQuestionRequirement(
            coverage_id=2,
            requirement="Identify the second required item as Beta.",
            question_quote="second required item",
            evidence_quotes=[verifier.EvidenceQuote(source_id="S1", quote="The required second item is Beta.")],
        ),
    ])
    monkeypatch.setattr(verifier, "_request_question_requirement_plan", lambda prompt: plan)
    result = verifier.plan_question_requirements(
        "What are the first required item and second required item?", make_context()
    )
    assert result["verified"] is True
    assert len(result["requirements"]) == 2


def test_requirement_planner_rejects_unverifiable_source_quote(monkeypatch):
    plan = verifier.QuestionRequirementPlan(requirements=[
        verifier.PlannedQuestionRequirement(
            coverage_id=1,
            requirement="Identify the first required item.",
            question_quote="first required item",
            evidence_quotes=[verifier.EvidenceQuote(source_id="S1", quote="This phrase is not in source.")],
        ),
    ])
    monkeypatch.setattr(verifier, "_request_question_requirement_plan", lambda prompt: plan)
    result = verifier.plan_question_requirements(
        "What is the first required item?", make_context()
    )
    assert result["verified"] is False
    assert result["reason"] == "plan_evidence_quote_not_found"


def test_fixed_coverage_plan_rejects_omitted_or_modified_judgments(monkeypatch):
    planned = make_planned_requirements()
    output = verifier.ClaimVerificationOutput(
        judgments=make_claim_judgments(),
        coverage_judgments=[
            verifier.QuestionCoverageJudgment(
                coverage_id=1, requirement=planned[0]["requirement"],
                question_quote=planned[0]["question_quote"], covered=True,
                answer_quote="first item is Alpha", reason="Present."
            ),
        ],
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="The required first item is Alpha [S1]. The required second item is Beta [S1].",
        context=make_context(),
        question="What are the first required item and second required item?",
        planned_requirements=planned,
    )
    assert result["verified"] is False
    assert result["question_coverage_verified"] is False
    assert result["failed_coverage"][0]["reason"] == "coverage_id_mismatch"


def test_fixed_coverage_plan_rejects_a_model_rewriting_requirement(monkeypatch):
    planned = make_planned_requirements()
    output = verifier.ClaimVerificationOutput(
        judgments=make_claim_judgments(),
        coverage_judgments=[
            verifier.QuestionCoverageJudgment(
                coverage_id=1, requirement="Identify something vaguely related.",
                question_quote=planned[0]["question_quote"], covered=True,
                answer_quote="first item is Alpha", reason="Present."
            ),
            verifier.QuestionCoverageJudgment(
                coverage_id=2, requirement=planned[1]["requirement"],
                question_quote=planned[1]["question_quote"], covered=True,
                answer_quote="second item is Beta", reason="Present."
            ),
        ],
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="The required first item is Alpha [S1]. The required second item is Beta [S1].",
        context=make_context(),
        question="What are the first required item and second required item?",
        planned_requirements=planned,
    )
    assert result["verified"] is False
    assert result["failed_coverage"][0]["validation_reason"] == "fixed_requirement_plan_was_modified"
