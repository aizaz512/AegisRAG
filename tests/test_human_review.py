
from evaluation.human_review import (
    calculate_summary,
    get_review_questions,
)


def make_row(
    query_id,
    *,
    expected_answerable=True,
    request_status="ok",
    observed_answered=True,
):
    return {
        "query_id": query_id,
        "query": f"Question {query_id}",
        "request_status": request_status,
        "expected_answerable": expected_answerable,
        "observed_answered": observed_answered,
        "answer": f"Generated answer for {query_id}",
        "sources": [],
    }


def test_only_successful_answerable_responses_are_selected():

    report = {
        "query_results": [
            make_row("Q001"),
            make_row(
                "Q002",
                expected_answerable=False,
            ),
            make_row(
                "Q003",
                observed_answered=False,
            ),
            make_row(
                "Q004",
                request_status="error",
            ),
            make_row(
                "Q005",
                observed_answered=True,
            ),
        ]
    }

    selected = get_review_questions(report)

    assert [
        row["query_id"]
        for row in selected
    ] == ["Q001", "Q005"]


def test_review_selection_rejects_missing_or_empty_answers():

    report = {
        "query_results": [
            make_row("Q001"),
            {
                **make_row("Q002"),
                "answer": "",
            },
            {
                **make_row("Q003"),
                "answer": None,
            },
        ]
    }

    selected = get_review_questions(report)

    assert [
        row["query_id"]
        for row in selected
    ] == ["Q001"]


def test_calculate_summary_with_complete_reviews():

    reviews = {
        "Q001": {
            "human_factual_correctness_0_to_2": 2,
            "human_completeness_0_to_2": 2,
            "human_citation_entailment_0_to_2": 2,
        },
        "Q002": {
            "human_factual_correctness_0_to_2": 1,
            "human_completeness_0_to_2": 2,
            "human_citation_entailment_0_to_2": 1,
        },
    }

    summary = calculate_summary(
        reviews,
        total_questions=4,
    )

    assert summary["reviewed_questions"] == 2
    assert summary["pending_questions"] == 2
    assert summary["review_completion_percentage"] == 50.0

    factual = summary["metrics"][
        "human_factual_correctness_0_to_2"
    ]

    assert factual["average_score"] == 1.5
    assert factual["average_percentage"] == 75.0
    assert factual["score_0_count"] == 0
    assert factual["score_1_count"] == 1
    assert factual["score_2_count"] == 1


def test_calculate_summary_with_no_reviews():

    summary = calculate_summary(
        reviews={},
        total_questions=38,
    )

    assert summary["reviewed_questions"] == 0
    assert summary["pending_questions"] == 38
    assert summary["review_completion_percentage"] == 0.0

    for metric in summary["metrics"].values():
        assert metric["average_score"] is None
        assert metric["reviewed_count"] == 0


def test_calculate_summary_with_all_questions_reviewed():

    reviews = {
        f"Q{i:03d}": {
            "human_factual_correctness_0_to_2": 2,
            "human_completeness_0_to_2": 2,
            "human_citation_entailment_0_to_2": 2,
        }
        for i in range(1, 39)
    }

    summary = calculate_summary(
        reviews,
        total_questions=38,
    )

    assert summary["review_completion_percentage"] == 100.0
    assert summary["pending_questions"] == 0

    for metric in summary["metrics"].values():
        assert metric["average_score"] == 2.0
        assert metric["average_percentage"] == 100.0
