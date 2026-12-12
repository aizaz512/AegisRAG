from __future__ import annotations

import app.citation_verifier as verifier


def test_followup_safeguards_split_semicolon_actions_into_five_requirements():
    evidence = {
        "S1": (
            "5. Safeguards\n"
            "Ground answers in trusted documents or data when appropriate.\n"
            "Validate structure, types, ranges, and required fields; run arithmetic with code when possible.\n"
            "Build a test set with known answers and measure error rates.\n"
            "Use human review for uncertain or high-impact cases."
        )
    }
    sources = [{"source_id": "S1", "document_id": "doc-1", "page": 10, "chunk_index": 27}]
    plan = verifier._build_structural_requirement_plan(
        "What safeguards does the guide recommend to reduce LLM errors?",
        evidence,
        sources,
    )
    assert plan is not None
    assert plan["plan_method"] == "source_heading_bullets_tables_and_atomic_clauses"
    requirements = [item["requirement"] for item in plan["requirements"]]
    assert len(requirements) == 5
    assert any("Validate structure" in item for item in requirements)
    assert any("run arithmetic with code" in item for item in requirements)


def test_followup_failure_mode_table_is_recovered_across_chunks_without_type_error():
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
    assert not any(item.casefold() == "failure: example" for item in requirements)


def test_followup_table_header_token_sets_are_flattened_safely():
    cells = ["Failure", "Example"]
    flattened = set()
    for cell in cells:
        flattened.update(verifier._aegis_v2_terms(cell))
    assert {"failure", "example"}.issubset(flattened)
