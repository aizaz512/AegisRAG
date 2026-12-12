from app.llm_service import build_grounded_prompt


def test_grounded_prompt_requires_complete_enumerations_and_table_examples():
    prompt = build_grounded_prompt(
        question="List the failure modes and examples.",
        context="[S1]\nSource: notes.pdf\nPage: 10\nContent:\nFailure Example\nHallucination Invents a citation.\nInconsistency Similar prompts differ.",
    )
    assert "every relevant distinct item/row" in prompt
    assert "retain both the name and its example" in prompt
    assert "never omit new continuation" in prompt


def test_system_instruction_contains_complete_enumeration_rule():
    import app.llm_service as service
    assert "COMPLETENESS IS REQUIRED" in service.SYSTEM_INSTRUCTION
    assert "Do not silently drop later rows" in service.SYSTEM_INSTRUCTION
