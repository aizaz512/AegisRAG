from __future__ import annotations

from types import SimpleNamespace

import app.citation_verifier as verifier


def test_answer_quote_match_accepts_punctuation_and_whitespace_formatting():
    context = "[S1]\nSource: test.txt\nPage: 1\nContent:\nUse a specific model version when available.\n"
    planned = [{
        "coverage_id": 1,
        "requirement": "Use a specific model version.",
        "question_quote": "What should be selected?",
        "evidence_quotes": [{"source_id": "S1", "quote": "Use a specific model version when available."}],
    }]
    judgment = verifier.QuestionCoverageJudgment(
        coverage_id=1,
        requirement="Use a specific model version.",
        question_quote="What should be selected?",
        covered=True,
        answer_quote="Use a specific model version",
        reason="The answer states the point.",
    )
    result = verifier._validate_question_coverage(
        question="What should be selected?",
        answer="Use a specific model\nversion [S1].",
        coverage_judgments=[judgment],
        planned_requirements=planned,
    )
    assert result["verified"] is True


def test_requirement_anchor_check_uses_requirement_specific_overlap():
    planned = {
        "requirement": "The guide lists counting similar objects as an image-related weakness for vision models.",
        "evidence_quotes": [{
            "source_id": "S1",
            "quote": "Common weaknesses: counting similar objects, reading small/dense text, and exact chart/table values.",
        }],
    }
    assert verifier._missing_source_requirement_anchors(planned, "Counting similar objects") == []


def test_requirement_anchor_check_does_not_fallback_to_planner_boilerplate():
    planned = {
        "requirement": "Identify the core mental model for an AI application.",
        "evidence_quotes": [{
            "source_id": "S1",
            "quote": "Prompt plus relevant context leads to model processing and generated output.",
        }],
    }
    assert verifier._missing_source_requirement_anchors(
        planned,
        "Prompt plus relevant context leads to model processing and generated output",
    ) == []


def test_requirement_anchor_check_does_not_require_sibling_bullet_terms():
    planned = {
        "requirement": "The guide lists reading small/dense text as an image-related weakness for vision models.",
        "evidence_quotes": [{
            "source_id": "S1",
            "quote": "Common weaknesses: counting similar objects, reading small/dense text, and exact chart/table values.",
        }],
    }
    assert verifier._missing_source_requirement_anchors(planned, "Reading small/dense text") == []


def test_compound_question_terms_match_heading_terms():
    terms = verifier._aegis_v2_terms("image-related weaknesses in small/dense text and open-weight models")
    assert "image" in terms
    assert "weakness" in terms
    assert "small" in terms
    assert "dense" in terms
    assert "open" in terms
    assert "weight" in terms


def test_table_headers_are_not_answer_requirements():
    headers = [
        "Task Good starting point",
        "Use case Initial choice Reason",
        "Criterion Question to ask",
        "Input task Possible mistake Useful safeguard",
    ]
    assert all(verifier._aegis_v2_is_table_header(value) for value in headers)


def test_source_section_selection_prefers_more_context_subsection_for_q016():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 6\nContent:\n"
        "1. Context window\n"
        "A context window is the amount of information a model can process for a request.\n"
        "2. Persistent memory\n"
        "Persistent memory stores information for later sessions.\n"
        "3. More context is not always better\n"
        "A bigger context window allows more information to fit, but irrelevant or repetitive text can make it harder to focus on important details.\n"
        "For document question-answering, retrieving a few relevant passages can be better than sending an entire library of documents.\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 6, "chunk_index": 0}]
    candidates = verifier._source_section_candidates(
        "Why does the guide say that a bigger context window is not always better for document question-answering?",
        evidence,
        sources,
    )
    assert candidates
    joined = " ".join(text for _, text in candidates).casefold()
    assert "irrelevant or repetitive" in joined
    assert "persistent memory" not in joined


def test_image_weakness_section_excludes_unrequested_image_capabilities():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 7\nContent:\n"
        "1. Multimodal AI\n"
        "Multimodal AI can work with combinations of text, images, audio, and sometimes video or other data.\n"
        "2. Images\n"
        "Vision-capable models may describe a scene, read visible text, interpret simple charts, or extract fields from forms.\n"
        "Images can use processing capacity or image-related tokens. Resolution, crops, and model-specific image handling affect cost.\n"
        "Crop or resize only when it preserves the information needed. Tiny text can become unreadable if the image is shrunk too much.\n"
        "Common weaknesses: counting similar objects, reading small/dense text, and exact chart/table values.\n"
        "3. PDFs\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 7, "chunk_index": 0}]
    candidates = verifier._source_section_candidates(
        "What image-related weaknesses does the guide list for vision models?",
        evidence,
        sources,
    )
    assert candidates is not None
    assert len(candidates) == 1
    assert "Common weaknesses" in candidates[0][1]


def test_context_window_definition_plan_omits_unrequested_budget_rows():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 6\nContent:\n"
        "1. Context window\n"
        "A context window is the amount of information a model can process for a request, usually measured in tokens.\n"
        "Depending on the model and API, it may include instructions, current question, conversation history, retrieved documents, tool results, and output tokens.\n"
        "Item                           Example token budget\n"
        "Instructions                   1,000\n"
        "Conversation history           2,000\n"
        "Documents                      4,000\n"
        "Question                       500\n"
        "Expected output                1,000\n"
        "Total                          8,500\n"
        "Limit in example               10,000\n"
        "Remaining in simple budget     1,500\n"
        "2. Persistent memory\n"
        "3. More context is not always better\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 6, "chunk_index": 0}]
    candidates = verifier._source_section_candidates(
        "What is a context window, and what information may it include for a request?",
        evidence,
        sources,
    )
    assert candidates
    combined = " ".join(text for _, text in candidates).casefold()
    assert "amount of information" in combined
    assert "retrieved documents" in combined
    assert "instructions" not in combined or "may include instructions" in combined
    assert "1,000" not in combined
    assert "remaining in simple budget" not in combined


def test_safeguard_table_plan_selects_useful_safeguard_column():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 8\nContent:\n"
        "Common failure modes\n"
        "Input / task              Possible mistake                         Useful safeguard\n"
        "Image counting            Counts 16 objects when there are 17.     Use a detector/counting method and verify.\n"
        "Small text                Misses or confuses characters.            Crop carefully, use OCR, or improve image quality.\n"
        "Chart reading             Misreads axis labels or values.            Provide the underlying data when available.\n"
        "PDF table                 Associates a value with the wrong row.    Extract and validate rows/columns.\n"
        "Scanned page              Returns no text.                           Run OCR or use vision processing.\n"
        "Audio                     Transcript misses a name or number.       Review key fields and timestamps.\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 8, "chunk_index": 0}]
    plan = verifier._aegis_v2_build_table_requirement_plan(
        "What safeguards does the guide recommend for image counting, small text, chart reading, PDF tables, scanned pages, and audio transcription?",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 6
    combined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    assert "detector/counting method" in combined
    assert "underlying data" in combined
    assert "misses or confuses" not in combined


def test_task_starting_point_table_has_six_data_rows_and_no_header():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 7\nContent:\n"
        "5. Which input should you use?\n"
        "Task                         Good starting point\n"
        "Summarize a clean report    Extracted text\n"
        "Read handwriting            Image / OCR\n"
        "Analyze a chart pattern     Image or structured chart data\n"
        "Calculate exact table values    Extracted table / structured data\n"
        "Transcribe a lecture        Audio transcription\n"
        "Analyze spoken tone         Audio-capable model, if supported\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 7, "chunk_index": 0}]
    plan = verifier._aegis_v2_build_table_requirement_plan(
        "Which input format does the guide suggest for summarizing a clean report, reading handwriting, analyzing a chart pattern, calculating exact table values, transcribing a lecture, and analyzing spoken tone?",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 6
    assert all("good starting point" not in item["requirement"].casefold() for item in plan["requirements"])


def test_verifier_uses_larger_output_budget_for_structured_response(monkeypatch):
    captured = {}
    expected = verifier.ClaimVerificationOutput(judgments=[
        verifier.ClaimJudgment(claim_id=1, verdict="supported", reason="Supported.", evidence_quotes=[])
    ])
    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        verifier.types,
        "GenerateContentConfig",
        lambda **kwargs: captured.update(kwargs) or kwargs,
    )
    monkeypatch.setattr(
        verifier,
        "generate_content_with_retry",
        lambda *args, **kwargs: SimpleNamespace(parsed=expected),
    )
    result = verifier._request_structured_verification("test prompt")
    assert result is expected
    assert captured["max_output_tokens"] == 8192


def test_use_case_table_keeps_fast_and_reasoning_model_rows():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 9\nContent:\n"
        "3. Fast models and reasoning models\n"
        "Use case                    Initial choice                   Reason\n"
        "Simple extraction / rewrite Fast model                       Often enough; minimize latency and cost.\n"
        "Straightforward classification Fast model                    Test whether more compute improves accuracy.\n"
        "Hard coding/debugging      Reasoning model may help          Several interacting steps need analysis.\n"
        "Complex planning or math   Reasoning model may help          More computation may improve hard problem-solving.\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 9, "chunk_index": 0}]
    plan = verifier._aegis_v2_build_table_requirement_plan(
        "When does the guide suggest starting with a fast model, and when might a reasoning model help?",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 4
    combined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    assert "fast model" in combined
    assert "reasoning model" in combined
    assert "initial choice" not in combined


def test_criterion_table_returns_five_rows_not_column_header():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 11\nContent:\n"
        "5. Five comparison criteria\n"
        "Criterion                    Question to ask\n"
        "Quality                      How often is it correct on my examples?\n"
        "Speed                        How quickly does it start and finish?\n"
        "Cost                         What is the expected cost per request and at scale?\n"
        "Context / features           Can it handle needed inputs, output formats, tools, and context size?\n"
        "Privacy / rules              Does its handling, region, retention, and license fit my data rules?\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 11, "chunk_index": 0}]
    plan = verifier._aegis_v2_build_table_requirement_plan(
        "What five criteria does the guide recommend comparing when choosing a model?",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 5
    assert all("question to ask" not in item["requirement"].casefold() for item in plan["requirements"])


def test_model_type_comparison_table_returns_two_grounded_rows():
    context = (
        "[S1]\nSource: guide.pdf\nPage: 11\nContent:\n"
        "1. Closed / proprietary and open-weight models\n"
        "Type                         Advantages                                Trade-offs\n"
        "Provider-hosted proprietary model    Easy API access; provider manages infrastructure; often strong capabilities.    Provider pricing, policy, features, and version availability control the experience.\n"
        "Open-weight model you can host    More deployment control and customization; may support local/private processing.    Needs setup, hardware or hosting, maintenance, and license review.\n"
    )
    evidence = verifier.extract_source_evidence(context)
    sources = [{"source_id": "S1", "document_id": "doc", "page": 11, "chunk_index": 0}]
    plan = verifier._aegis_v2_build_table_requirement_plan(
        "Compare provider-hosted proprietary models with open-weight models, including their advantages and trade-offs.",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 2
    combined = " ".join(item["requirement"] for item in plan["requirements"]).casefold()
    assert "provider-hosted proprietary" in combined
    assert "open-weight" in combined


def test_image_weakness_broad_bullet_is_split_into_three_requirements(monkeypatch):
    full_quote = "Common weaknesses: counting similar objects, reading small/dense text, and exact chart/table values."
    original_plan = {
        "verified": True,
        "reason": "test",
        "requirements": [{
            "coverage_id": 1,
            "requirement": full_quote,
            "question_quote": "What image-related weaknesses does the guide list for vision models?",
            "evidence_quotes": [{"source_id": "S1", "quote": full_quote}],
        }],
    }
    monkeypatch.setattr(verifier, "_AEGISRAG_V2_ORIGINAL_BUILD_STRUCTURAL_PLAN", lambda *args: original_plan)
    plan = verifier._build_structural_requirement_plan(
        "What image-related weaknesses does the guide list for vision models?",
        {"S1": full_quote},
        None,
    )
    assert plan is not None
    assert [item["requirement"] for item in plan["requirements"]] == [
        "counting similar objects",
        "reading small/dense text",
        "exact chart/table values",
    ]


def test_verifier_detects_max_tokens_truncation_before_json_parse(monkeypatch):
    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        verifier,
        "generate_content_with_retry",
        lambda *args, **kwargs: SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            parsed=None,
            text='{"judgments": [',
        ),
    )
    import pytest
    with pytest.raises(ValueError, match="finish_reason=MAX_TOKENS"):
        verifier._request_structured_verification("test prompt")


def test_legacy_claim_only_call_still_skips_question_coverage(monkeypatch):
    context = "[S1]\nSource: test.txt\nPage: 1\nContent:\nThe item is Alpha.\n"
    output = verifier.ClaimVerificationOutput(judgments=[
        verifier.ClaimJudgment(
            claim_id=1,
            verdict="supported",
            reason="The source supports Alpha.",
            evidence_quotes=[verifier.EvidenceQuote(source_id="S1", quote="The item is Alpha.")],
        )
    ])
    monkeypatch.setattr(verifier, "_request_structured_verification", lambda prompt: output)
    result = verifier.verify_answer_claims("The item is Alpha [S1].", context)
    assert result["verified"] is True
    assert result["question_coverage_verified"] is None
