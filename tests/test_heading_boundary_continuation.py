from __future__ import annotations

from types import SimpleNamespace

from app.graph.workflow import _expand_overlapping_adjacent_context
from app.citation_verifier import _build_structural_requirement_plan


def _result(chunk_index: int, text: str, score: float = -8.0):
    document = SimpleNamespace(
        page_content=text,
        metadata={
            "document_id": "doc-1",
            "page": 10,
            "chunk_index": chunk_index,
        },
    )
    return {"document": document, "rerank_score": score, "rerank_rank": chunk_index}


def test_repeated_safeguards_heading_adds_adjacent_bullet_continuation():
    anchor = _result(
        26,
        "Prompt sensitivity Changes answer when wording changes.\n"
        "Outdated knowledge Uses an old version or price.\n"
        "Inconsistency Similar prompts produce different outputs.\n"
        "5. Safeguards",
        5.0,
    )
    continuation = _result(
        27,
        "detected before use.\n"
        "5. Safeguards\n"
        " Ground answers in trusted documents or data when appropriate.\n"
        " Validate structure, types, ranges, and required fields; run arithmetic with code when possible.\n"
        " Build a test set with known answers and measure error rates.\n"
        " Use human review for uncertain or high-impact cases.",
        -10.0,
    )

    expanded, did_expand = _expand_overlapping_adjacent_context(
        [anchor], [anchor, continuation]
    )

    assert [item["document"].metadata["chunk_index"] for item in expanded] == [26, 27]
    assert did_expand is True


def test_adjacent_chunk_without_repeated_heading_or_overlap_is_not_added():
    anchor = _result(26, "This passage ends with an ordinary sentence.", 5.0)
    unrelated = _result(27, "An unrelated section starts with different content.", -10.0)

    expanded, did_expand = _expand_overlapping_adjacent_context(
        [anchor], [anchor, unrelated]
    )

    assert [item["document"].metadata["chunk_index"] for item in expanded] == [26]
    assert did_expand is False


def test_already_selected_heading_continuation_is_not_counted_as_new_expansion():
    anchor = _result(26, "5. Safeguards", 5.0)
    continuation = _result(27, "5. Safeguards\n Use human review for uncertain cases.", -10.0)

    expanded, did_expand = _expand_overlapping_adjacent_context(
        [anchor, continuation], [anchor, continuation]
    )

    assert [item["document"].metadata["chunk_index"] for item in expanded] == [26, 27]
    assert did_expand is False


def test_structural_planner_extracts_all_five_safeguard_actions_across_chunks():
    question = "What safeguards does the guide recommend to reduce LLM errors?"
    evidence = {
        "S1": "5. Safeguards",
        "S2": (
            "5. Safeguards\n"
            " Ground answers in trusted documents or data when appropriate.\n"
            " Validate structure, types, ranges, and required fields; run arithmetic with code when possible.\n"
            " Build a test set with known answers and measure error rates.\n"
            " Use human review for uncertain or high-impact cases."
        ),
    }
    sources = [
        {"source_id": "S1", "document_id": "doc-1", "page": 10, "chunk_index": 26},
        {"source_id": "S2", "document_id": "doc-1", "page": 10, "chunk_index": 27},
    ]

    plan = _build_structural_requirement_plan(question, evidence, sources)

    assert plan is not None
    assert plan["verified"] is True
    assert plan["plan_method"] == "source_heading_bullets_tables_and_atomic_clauses"
    requirements = [item["requirement"] for item in plan["requirements"]]
    assert len(requirements) == 5
    combined = " ".join(requirements).casefold()
    assert "trusted documents" in combined
    assert "validate structure" in combined
    assert "run arithmetic with code" in combined
    assert "known answers" in combined
    assert "human review" in combined
