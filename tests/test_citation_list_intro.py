
from app.llm_service import (
    SYSTEM_INSTRUCTION,
    analyze_answer_citations,
    build_grounded_prompt,
)


def test_structural_list_introduction_is_allowed():
    answer = (
        "According to the uploaded document, the example "
        "token budget allocations are as follows:\n\n"
        "1. Instructions: 1,000 tokens [S1].\n"
        "2. Conversation history: 2,000 tokens [S1].\n"
        "3. Documents: 4,000 tokens [S1].\n"
        "4. Question: 500 tokens [S1].\n"
        "5. Expected output: 1,000 tokens [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is True
    assert result["uncited_paragraphs"] == []
    assert result["unique_citation_ids"] == ["S1"]


def test_numeric_uncited_introduction_is_not_ignored():
    answer = (
        "The document allocates exactly 900 tokens as follows:\n\n"
        "1. Instructions: 1,000 tokens [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is False
    assert result["uncited_paragraphs"] == [1]


def test_colon_introduction_without_following_list_is_rejected():
    answer = (
        "The document allocations are as follows:\n\n"
        "The source discusses context windows [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is False
    assert result["uncited_paragraphs"] == [1]


def test_ordinary_uncited_paragraph_before_list_is_rejected():
    answer = (
        "The document contains useful information.\n\n"
        "1. Instructions: 1,000 tokens [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is False
    assert result["uncited_paragraphs"] == [1]


def test_uncited_following_reasons_introduction_is_rejected():
    answer = (
        "A bigger context window is not always better "
        "for the following reasons:\n\n"
        "* Irrelevant text can distract the model [S1].\n"
        "* Relevant passages can be more useful [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is False
    assert result["uncited_paragraphs"] == [1]


def test_temperature_intro_with_uncited_lead_in_is_rejected():
    answer = (
        "Temperature influences token selection in the "
        "following ways and has specific limitations:\n\n"
        "1. Lower temperature usually makes choices "
        "more focused [S1].\n"
        "2. Higher temperature allows more variation [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is False
    assert result["uncited_paragraphs"] == [1]


def test_grounded_prompt_requires_lists_to_start_directly():
    prompt = build_grounded_prompt(
        question="What are the differences?",
        context="[S1]\nContent: Example evidence.",
    )

    assert (
        "Begin immediately with the first list item."
        in prompt
    )

    assert (
        "Do not add an introductory sentence or paragraph "
        "before the list."
        in prompt
    )

    assert (
        "A short structural introduction ending with a colon "
        "is acceptable."
        not in prompt
    )


def test_system_instruction_forbids_introductory_paragraphs():
    assert (
        "Do not write an introductory factual sentence or paragraph"
        in SYSTEM_INSTRUCTION
    )

    assert (
        "A short list introduction ending with a colon is acceptable"
        not in SYSTEM_INSTRUCTION
    )


def test_cited_factual_introduction_remains_valid():
    answer = (
        "A bigger context window can include irrelevant text "
        "that distracts from important information [S1].\n\n"
        "* Focus retrieval on relevant passages [S1]."
    )

    result = analyze_answer_citations(
        answer=answer,
        allowed_source_ids={"S1"},
    )

    assert result["valid"] is True
    assert result["uncited_paragraphs"] == []
