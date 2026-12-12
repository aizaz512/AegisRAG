from __future__ import annotations

import app.citation_verifier as verifier

from app.citation_verifier import (
    ClaimJudgment,
    ClaimVerificationOutput,
    EvidenceQuote,
)


TEST_CONTEXT = """
[S1]
Source: guide.pdf
Page: 1
Content:
A context window holds the information available to a model
during a request. Its capacity is commonly measured in tokens.
The core mental model
Prompt + relevant context -> model processing -> generated output.
The answer can be useful, but it is not automatically verified as true.
A context window stores the active information used during one request.

[S2]
Source: guide.pdf
Page: 2
Content:
Persistent memory stores information separately so it can
be retrieved during later sessions.
""".strip()


def test_extract_source_evidence():
    evidence = verifier.extract_source_evidence(TEST_CONTEXT)
    assert set(evidence) == {"S1", "S2"}
    assert "context window" in evidence["S1"]
    assert "Persistent memory" in evidence["S2"]


def test_extract_multiple_claims_and_citations():
    answer = (
        "A context window holds active information [S1]. "
        "Its capacity is commonly measured in tokens [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 2
    assert claims[0]["source_ids"] == ["S1"]
    assert claims[1]["source_ids"] == ["S1"]


def test_extract_claims_from_numbered_list():
    answer = (
        "The two concepts differ [S1, S2]:\n"
        "1. Context windows hold active information [S1].\n"
        "2. Persistent memory stores information separately [S2]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 3
    assert claims[0]["source_ids"] == ["S1", "S2"]
    assert claims[1]["source_ids"] == ["S1"]
    assert claims[2]["source_ids"] == ["S2"]


def test_structural_list_introduction_is_ignored():
    answer = (
        "The core mental model and its associated warning are as follows:\n\n"
        "* Prompt + relevant context -> model processing -> generated output [S1].\n"
        "* The answer is useful but is not automatically verified as true [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 2
    assert all("as follows" not in claim["text"] for claim in claims)
    assert all(claim["source_ids"] == ["S1"] for claim in claims)


def test_structural_intro_on_same_paragraph_as_list_is_ignored():
    answer = (
        "The core mental model and its associated warning are as follows:\n"
        "* Prompt plus context produces generated output [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 1
    assert "Prompt plus context" in claims[0]["text"]


def test_numeric_intro_is_not_ignored():
    answer = (
        "The 5 stages are as follows:\n\n"
        "1. Prompt plus context produces generated output [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 2
    assert claims[0]["text"] == "The 5 stages are as follows:"
    assert claims[0]["source_ids"] == []


def test_factual_intro_is_not_ignored():
    answer = (
        "A context window always contains exactly 100000 tokens:\n\n"
        "* The guide describes a context window [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 2
    assert claims[0]["text"].startswith("A context window always")
    assert claims[0]["source_ids"] == []


def test_structural_phrase_without_following_list_is_not_ignored():
    answer = "The topics are as follows: [S1]"
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 1



def test_following_steps_intro_is_ignored_before_numbered_list():
    answer = (
        "The next-token prediction process works through the following steps:\n"
        "1. The model scores possible next tokens [S1].\n"
        "2. The model selects a token using its decoding method [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 2
    assert all("following steps" not in claim["text"] for claim in claims)
    assert claims[0]["source_ids"] == ["S1"]
    assert claims[1]["source_ids"] == ["S1"]


def test_same_line_factual_sentence_is_preserved_before_following_steps_intro():
    answer = (
        "An LLM is trained to learn language patterns [S1]. "
        "During generation, it predicts the next token through the following steps:\n"
        "1. The model scores possible next tokens [S1].\n"
        "2. The model selects one token [S1]."
    )
    claims = verifier.extract_answer_claims(answer)
    assert len(claims) == 3
    assert claims[0]["text"] == "An LLM is trained to learn language patterns."
    assert "following steps" not in claims[1]["text"]
    assert "scores possible next tokens" in claims[1]["text"]
    assert "selects one token" in claims[2]["text"]


def test_all_supported_claims_are_accepted(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The passage directly supports this claim.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote=(
                            "A context window holds the information "
                            "available to a model during a request."
                        ),
                    )
                ],
            ),
            ClaimJudgment(
                claim_id=2,
                verdict="supported",
                reason="The passage describes token measurement.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote="Its capacity is commonly measured in tokens.",
                    )
                ],
            ),
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    answer = (
        "A context window holds active information [S1]. "
        "Its capacity is commonly measured in tokens [S1]."
    )
    result = verifier.verify_answer_claims(answer=answer, context=TEST_CONTEXT)
    assert result["verified"] is True
    assert result["claim_count"] == 2
    assert result["supported_claim_count"] == 2
    assert result["failed_claims"] == []
    assert all(item["local_validation"] == "passed" for item in result["judgments"])


def test_structural_intro_does_not_reach_gemini_precheck(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The quote supports the flow.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote="Prompt + relevant context -> model processing -> generated output.",
                    )
                ],
            ),
            ClaimJudgment(
                claim_id=2,
                verdict="supported",
                reason="The quote supports the warning.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote="The answer can be useful, but it is not automatically verified as true.",
                    )
                ],
            ),
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    answer = (
        "The core mental model and its associated warning are as follows:\n\n"
        "* Prompt + relevant context -> model processing -> generated output [S1].\n"
        "* The answer can be useful, but it is not automatically verified as true [S1]."
    )
    result = verifier.verify_answer_claims(answer=answer, context=TEST_CONTEXT)
    assert result["verified"] is True
    assert result["claim_count"] == 2


def test_unsupported_claim_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="unsupported",
                reason="The cited passage does not provide this number.",
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    answer = "A context window always contains exactly 100000 tokens [S1]."
    result = verifier.verify_answer_claims(answer=answer, context=TEST_CONTEXT)
    assert result["verified"] is False
    assert result["failed_claims"][0]["verdict"] == "unsupported"


def test_uncertain_claim_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="uncertain",
                reason="The supplied passage is incomplete.",
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="A context window has a fixed capacity [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["failed_claims"][0]["verdict"] == "uncertain"


def test_supported_claim_without_quote_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The claim appears to be supported.",
                evidence_quotes=[],
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["failed_claims"][0]["reason"] == "supported_judgment_missing_evidence_quotes"
    assert result["failed_claims"][0]["local_validation"] == "failed"


def test_invented_quote_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The passage supports this claim.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote="Every context window contains 100000 tokens.",
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["failed_claims"][0]["reason"] == "supporting_quote_not_found_in_source"


def test_quote_from_non_cited_source_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The passage supports this claim.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S2",
                        quote=(
                            "Persistent memory stores information separately so it can "
                            "be retrieved during later sessions."
                        ),
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["failed_claims"][0]["reason"] == "quote_source_not_cited_by_claim"


def test_numeric_claim_without_numeric_quote_is_rejected(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The claim appears to be supported.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote=(
                            "A context window holds the information available to a model "
                            "during a request."
                        ),
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    answer = "A context window always contains exactly 100000 tokens [S1]."
    result = verifier.verify_answer_claims(answer=answer, context=TEST_CONTEXT)
    assert result["verified"] is False
    assert result["failed_claims"][0]["reason"] == (
        "claim_numbers_missing_from_supporting_quotes:100000"
    )


def test_numeric_comma_formatting_is_normalized(monkeypatch):
    numeric_context = """
[S1]
Source: budget.pdf
Page: 1
Content:
The example budget assigns 1,000 tokens to instructions.
""".strip()
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=1,
                verdict="supported",
                reason="The quotation contains the stated budget.",
                evidence_quotes=[
                    EvidenceQuote(
                        source_id="S1",
                        quote="The example budget assigns 1,000 tokens to instructions.",
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="The instruction budget is 1000 tokens [S1].",
        context=numeric_context,
    )
    assert result["verified"] is True
    assert result["supported_claim_count"] == 1


def test_claim_without_citation_is_rejected_before_gemini(monkeypatch):
    def should_not_run(prompt):
        raise AssertionError("Gemini must not run when a claim has no citation.")

    monkeypatch.setattr(verifier, "_request_structured_verification", should_not_run)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information.",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["reason"] == "claim_evidence_precheck_failed"


def test_missing_cited_evidence_is_rejected(monkeypatch):
    def should_not_run(prompt):
        raise AssertionError("Gemini must not run when cited evidence is missing.")

    monkeypatch.setattr(verifier, "_request_structured_verification", should_not_run)
    result = verifier.verify_answer_claims(
        answer="The answer is supported [S99].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["failed_claims"][0]["missing_source_ids"] == ["S99"]


def test_invalid_verifier_claim_ids_fail_closed(monkeypatch):
    output = ClaimVerificationOutput(
        judgments=[
            ClaimJudgment(
                claim_id=99,
                verdict="supported",
                reason="Unexpected claim identifier.",
            )
        ]
    )
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["reason"] == "invalid_verifier_output"


def test_verifier_exception_fails_closed(monkeypatch):
    def raise_error(prompt):
        raise RuntimeError("Simulated verifier failure")

    monkeypatch.setattr(verifier, "_request_structured_verification", raise_error)
    result = verifier.verify_answer_claims(
        answer="A context window holds active information [S1].",
        context=TEST_CONTEXT,
    )
    assert result["verified"] is False
    assert result["reason"] == "verification_unavailable"
    assert result["error_type"] == "RuntimeError"
    assert result["error_message"] == "Simulated verifier failure"
