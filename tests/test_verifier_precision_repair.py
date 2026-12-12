from __future__ import annotations

import app.citation_verifier as verifier


def _context() -> str:
    return (
        "[S1]\n"
        "Source: guide.pdf\n"
        "Page: 1\n"
        "Content:\n"
        "Large language models (LLMs) predict the next token using patterns "
        "learned during training.\n"
        "The result: 42 tokens are available in this example.\n"
        "[S2]\n"
        "Source: guide.pdf\n"
        "Page: 2\n"
        "Content:\n"
        "Persistent memory stores information separately for later sessions.\n"
    )


def _supported_judgment(source_id: str = "S1", quote: str | None = None):
    return verifier.ClaimJudgment(
        claim_id=1,
        verdict="supported",
        reason="The cited source directly supports the claim.",
        evidence_quotes=[verifier.EvidenceQuote(
            source_id=source_id,
            quote=quote or "Large language models (LLMs) predict the next token using patterns learned during training.",
        )],
    )


def _fixed_plan():
    return [{
        "coverage_id": 1,
        "requirement": (
            "Identify topic 1 covered in the AI Engineering study guide as "
            "LLM fundamentals or what an LLM does."
        ),
        "question_quote": "what LLMs do",
        "evidence_quotes": [{
            "source_id": "S1",
            "quote": (
                "Large language models (LLMs) predict the next token using "
                "patterns learned during training."
            ),
        }],
    }]


def _coverage_output(answer_quote: str = "LLMs predict the next token using learned language patterns"):
    plan = _fixed_plan()[0]
    return verifier.ClaimVerificationOutput(
        judgments=[_supported_judgment()],
        coverage_judgments=[verifier.QuestionCoverageJudgment(
            coverage_id=1,
            requirement=plan["requirement"],
            question_quote=plan["question_quote"],
            covered=True,
            answer_quote=answer_quote,
            reason="The answer directly addresses the planned topic.",
        )],
    )


def test_verbatim_quote_match_ignores_punctuation_and_whitespace_only():
    source = "The result: 42 tokens are available."
    assert verifier._find_verbatim_quote_span(source, "The result 42, tokens are available") == "The result: 42 tokens are available"


def test_verbatim_quote_match_rejects_reordered_or_omitted_words():
    source = "The result: 42 tokens are available."
    assert verifier._find_verbatim_quote_span(source, "tokens result 42 are available") is None
    assert verifier._find_verbatim_quote_span(source, "The result tokens are available") is None


def test_requirement_plan_normalizes_quote_to_exact_source_span():
    plan = verifier.QuestionRequirementPlan(requirements=[
        verifier.PlannedQuestionRequirement(
            coverage_id=1,
            requirement="State the result.",
            question_quote="what is the result",
            evidence_quotes=[verifier.EvidenceQuote(
                source_id="S1",
                quote="The result 42, tokens are available",
            )],
        )
    ])
    result = verifier._validate_requirement_plan(
        question="what is the result?",
        evidence={"S1": "The result: 42 tokens are available."},
        plan=plan,
    )
    assert result["verified"] is True
    assert result["requirements"][0]["evidence_quotes"][0]["quote"] == (
        "The result: 42 tokens are available"
    )


def test_question_coverage_uses_source_quote_not_verbose_planner_boilerplate(monkeypatch):
    output = _coverage_output()
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    answer = "LLMs predict the next token using learned language patterns [S1]."
    result = verifier.verify_answer_claims(
        answer=answer,
        context=_context(),
        question="Explain what LLMs do",
        planned_requirements=_fixed_plan(),
    )
    assert result["verified"] is True
    assert result["question_coverage_verified"] is True
    assert result["failed_coverage"] == []


def test_question_coverage_still_rejects_uncovered_fixed_requirement(monkeypatch):
    output = _coverage_output()
    output.coverage_judgments[0].covered = False
    output.coverage_judgments[0].answer_quote = None
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="LLMs predict the next token using learned language patterns [S1].",
        context=_context(),
        question="Explain what LLMs do",
        planned_requirements=_fixed_plan(),
    )
    assert result["verified"] is False
    assert result["question_coverage_verified"] is False
    assert result["failed_coverage"][0]["validation_reason"] == "question_requirement_not_covered"


def test_question_coverage_still_requires_exact_answer_quote(monkeypatch):
    output = _coverage_output(answer_quote="This phrase is not in the answer")
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="LLMs predict the next token using learned language patterns [S1].",
        context=_context(),
        question="Explain what LLMs do",
        planned_requirements=_fixed_plan(),
    )
    assert result["verified"] is False
    assert result["failed_coverage"][0]["validation_reason"] == (
        "covered_requirement_missing_exact_answer_quote"
    )


def test_claim_quote_can_be_reassigned_only_to_another_cited_source():
    context = _context()
    evidence = verifier.extract_source_evidence(context)
    claim = {"claim_id": 1, "text": "Persistent memory stores information separately.", "source_ids": ["S1", "S2"]}
    judgment = verifier.ClaimJudgment(
        claim_id=1,
        verdict="supported",
        reason="Supported by the second cited source.",
        evidence_quotes=[verifier.EvidenceQuote(
            source_id="S1",
            quote="Persistent memory stores information separately for later sessions",
        )],
    )
    valid, reason, quotes = verifier._validate_supporting_quotes(claim, judgment, evidence)
    assert valid is True
    assert reason is None
    assert quotes[0]["source_id"] == "S2"


def test_claim_quote_from_uncited_source_is_rejected():
    evidence = verifier.extract_source_evidence(_context())
    claim = {"claim_id": 1, "text": "A claim.", "source_ids": ["S1"]}
    judgment = verifier.ClaimJudgment(
        claim_id=1,
        verdict="supported",
        reason="The quote is from an uncited source.",
        evidence_quotes=[verifier.EvidenceQuote(
            source_id="S2",
            quote="Persistent memory stores information separately",
        )],
    )
    valid, reason, _ = verifier._validate_supporting_quotes(claim, judgment, evidence)
    assert valid is False
    assert reason == "quote_source_not_cited_by_claim"


def test_numeric_claim_still_requires_exact_numeric_evidence():
    evidence = {"S1": "The result: 42 tokens are available."}
    claim = {"claim_id": 1, "text": "The result is 43 tokens.", "source_ids": ["S1"]}
    judgment = verifier.ClaimJudgment(
        claim_id=1,
        verdict="supported",
        reason="The quote omits the claimed number.",
        evidence_quotes=[verifier.EvidenceQuote(
            source_id="S1",
            quote="The result 42 tokens are available",
        )],
    )
    valid, reason, _ = verifier._validate_supporting_quotes(claim, judgment, evidence)
    assert valid is False
    assert reason == "claim_numbers_missing_from_supporting_quotes:43"
