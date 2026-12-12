from __future__ import annotations

from app.citation_verifier import (
    QuestionCoverageJudgment,
    _build_structural_requirement_plan,
    _missing_requirement_anchors,
    _validate_question_coverage,
)


def _sources_and_context(page_chunks):
    context_parts = []
    sources = []
    for index, (source_id, page, chunk_index, content) in enumerate(page_chunks):
        context_parts.append(
            f"[{source_id}]\nSource: notes.pdf\nPage: {page}\nContent:\n{content}\n"
        )
        sources.append({
            "source_id": source_id,
            "source": "notes.pdf",
            "page": page,
            "chunk_index": chunk_index,
            "document_id": "doc1",
        })
    return "".join(context_parts), sources


def test_tradeoff_section_extractor_includes_controls_caveat():
    context, sources = _sources_and_context([
        ("S1", 9, 24,
         "4. The trade-off\n"
         " More reasoning can improve hard-task performance, but may add cost and latency.\n"
         " Reasoning models may have different controls; do not assume temperature or other settings work the same way across models.")
    ])
    plan = _build_structural_requirement_plan(
        "What trade-off does the guide describe for using more reasoning computation?",
        {"S1": context.split("Content:\n", 1)[1].strip()},
        sources,
    )
    assert plan is not None
    requirements = [item["requirement"].casefold() for item in plan["requirements"]]
    assert any("hard-task performance" in item for item in requirements)
    assert any("cost and latency" in item for item in requirements)
    assert any("controls" in item for item in requirements)


def test_failure_mode_table_extractor_includes_all_rows_across_chunks():
    context, sources = _sources_and_context([
        ("S1", 10, 25,
         "2. Common failure modes\n"
         "Failure                                                     Example\n"
         "Hallucination                                               Invents a citation or unsupported detail.\n"
         "Arithmetic mistake                                          Adds invoice totals incorrectly.\n"
         "Reasoning error                                             Misses a condition in a multi-step task.\n"
         "Instruction failure                                        Returns prose instead of required JSON.\n"
         "Prompt sensitivity                                          Changes answer when wording changes.\n"
         "Outdated knowledge                                          Uses an old version or price."),
        ("S2", 10, 26,
         "Outdated knowledge                                          Uses an old version or price.\n"
         "Inconsistency                                               Similar prompts produce different outputs.\n"
         "3. Why models can make things up\nMore content follows."),
    ])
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
    plan = _build_structural_requirement_plan(
        "List the common LLM failure modes and the examples given for them.",
        evidence,
        sources,
    )
    assert plan is not None
    assert len(plan["requirements"]) == 7
    assert any("inconsistency" in item["requirement"].casefold() for item in plan["requirements"])


def test_safeguards_extractor_splits_validation_and_arithmetic():
    content = (
        "5. Safeguards\n"
        " Ground answers in trusted documents or data when appropriate (for example, retrieval-augmented generation, or RAG).\n"
        " Validate structure, types, ranges, and required fields; run arithmetic with code when possible.\n"
        " Build a test set with known answers and measure error rates.\n"
        " Use human review for uncertain or high-impact cases.\n"
        "Day 5 takeaway"
    )
    context, sources = _sources_and_context([("S1", 10, 26, content)])
    evidence = {"S1": content}
    plan = _build_structural_requirement_plan(
        "What safeguards does the guide recommend to reduce LLM errors?",
        evidence,
        sources,
    )
    assert plan is not None
    requirements = [item["requirement"].casefold() for item in plan["requirements"]]
    assert any("validate structure" in item for item in requirements)
    assert any("run arithmetic with code" in item for item in requirements)
    assert any("known answers" in item for item in requirements)
    assert any("human review" in item for item in requirements)


def test_version_pinning_extractor_keeps_evaluation_prompts_and_retest():
    content = (
        "3. Pin the version and re-test\n"
        "A familiar model name may refer to different versions over time, and providers may retire models.\n"
        "Use a specific version when available, keep a set of evaluation prompts, and re-test when changing model or version.\n"
        "Pinning improves reproducibility but does not make every generated answer identical.\n"
        "4. Leaderboards"
    )
    context, sources = _sources_and_context([("S1", 11, 30, content)])
    plan = _build_structural_requirement_plan(
        "Why should model versions be pinned and re-tested, and what does pinning not guarantee?",
        {"S1": content},
        sources,
    )
    assert plan is not None
    requirements = [item["requirement"].casefold() for item in plan["requirements"]]
    assert any("specific version" in item for item in requirements)
    assert any("evaluation prompts" in item for item in requirements)
    assert any("re-test" in item for item in requirements)
    assert any("reproducibility" in item for item in requirements)
    assert any("identical" in item for item in requirements)


def test_coverage_anchor_check_rejects_vague_answer_for_fixed_requirement():
    requirement = "Reasoning models may have different controls"
    planned = [{
        "coverage_id": 1,
        "requirement": requirement,
        "question_quote": "reasoning computation",
        "evidence_quotes": [{"source_id": "S1", "quote": requirement}],
    }]
    judgment = QuestionCoverageJudgment(
        coverage_id=1,
        requirement=requirement,
        question_quote="reasoning computation",
        covered=True,
        answer_quote="More reasoning improves hard-task performance.",
        reason="Broadly related.",
    )
    result = _validate_question_coverage(
        "What trade-off does reasoning computation involve?",
        "More reasoning improves hard-task performance.",
        [judgment],
        planned,
    )
    assert result["verified"] is False
    assert "controls" in result["failed_coverage"][0]["validation_reason"]


def test_coverage_anchor_check_accepts_common_paraphrases():
    assert _missing_requirement_anchors(
        "Reasoning models may have different controls",
        "Settings vary across reasoning models.",
    ) == []
    assert _missing_requirement_anchors(
        "Run arithmetic with code",
        "Calculate the totals with Python.",
    ) == []


def test_unstructured_retrieval_still_returns_none_for_gemini_fallback():
    context, sources = _sources_and_context([
        ("S1", 2, 1, "General notes about model behavior without a numbered heading.")
    ])
    plan = _build_structural_requirement_plan(
        "What does the document say about model behavior?",
        {"S1": "General notes about model behavior without a numbered heading."},
        sources,
    )
    assert plan is None
