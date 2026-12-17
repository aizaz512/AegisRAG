from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import human_review


def make_report(run_id: str = "run-1") -> dict:
    return {
        "run_id": run_id,
        "dataset_name": "AegisRAG standard benchmark",
        "query_results": [
            {
                "query_id": "Q001",
                "query": "Question one?",
                "request_status": "ok",
                "expected_answerable": True,
                "observed_answered": True,
                "answer": "Answer [S1].",
                "sources": [{"source_id": "S1", "page": 1}],
            },
            {
                "query_id": "U001",
                "query": "Unsupported?",
                "request_status": "ok",
                "expected_answerable": False,
                "observed_answered": False,
                "answer": "I do not know.",
                "sources": [],
            },
            {
                "query_id": "Q002",
                "query": "Question two?",
                "request_status": "error",
                "expected_answerable": True,
                "observed_answered": None,
                "answer": None,
            },
        ],
    }


def test_get_review_questions_selects_only_successful_answered_supported_rows():
    rows = human_review.get_review_questions(make_report())
    assert [row["query_id"] for row in rows] == ["Q001"]


def test_expected_facts_are_joined_by_query_id():
    facts = {"Q001": ["fact one", "fact two"]}
    rows = human_review.get_review_questions(make_report(), facts)
    assert rows[0]["expected_facts"] == ["fact one", "fact two"]


def test_existing_report_expected_facts_take_precedence():
    report = make_report()
    report["query_results"][0]["expected_facts"] = ["from report"]
    rows = human_review.get_review_questions(
        report,
        {"Q001": ["from dataset"]},
    )
    assert rows[0]["expected_facts"] == ["from report"]


def test_standard_and_graph_review_outputs_are_separate(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(human_review, "EVALUATION_DIR", tmp_path)
    monkeypatch.setattr(human_review, "DEFAULT_INPUT", tmp_path / "graph_rag_report.json")
    monkeypatch.setattr(human_review, "GRAPH_PROGRESS_FILE", tmp_path / "graph_rag_human_review_progress.json")
    monkeypatch.setattr(human_review, "GRAPH_FINAL_REPORT_FILE", tmp_path / "graph_rag_human_review_report.json")

    graph_progress, graph_report = human_review.default_output_paths(
        tmp_path / "graph_rag_report.json"
    )
    rag_progress, rag_report = human_review.default_output_paths(
        tmp_path / "rag_report.json"
    )

    assert graph_progress.name == "graph_rag_human_review_progress.json"
    assert graph_report.name == "graph_rag_human_review_report.json"
    assert rag_progress.name == "rag_human_review_progress.json"
    assert rag_report.name == "rag_human_review_report.json"
    assert rag_progress != graph_progress
    assert rag_report != graph_report


def test_progress_resumes_for_same_report(tmp_path: Path):
    report = make_report()
    progress_path = tmp_path / "progress.json"
    progress = human_review.load_or_create_progress(
        report,
        "rag_report.json",
        progress_path,
    )
    human_review.save_json(progress_path, progress)

    resumed = human_review.load_or_create_progress(
        report,
        "rag_report.json",
        progress_path,
    )
    assert resumed["benchmark_fingerprint"] == human_review.report_fingerprint(report)


def test_progress_refuses_a_different_report(tmp_path: Path):
    progress_path = tmp_path / "progress.json"
    first_report = make_report("run-1")
    progress = human_review.create_progress(first_report, "rag_report.json")
    human_review.save_json(progress_path, progress)

    with pytest.raises(RuntimeError, match="different benchmark report"):
        human_review.load_or_create_progress(
            make_report("run-2"),
            "rag_report.json",
            progress_path,
        )


def test_summary_calculates_scores_and_pending_count():
    reviews = {
        "Q001": {
            "human_factual_correctness_0_to_2": 2,
            "human_completeness_0_to_2": 1,
            "human_citation_entailment_0_to_2": 2,
        },
        "Q002": {
            "human_factual_correctness_0_to_2": 1,
            "human_completeness_0_to_2": 1,
            "human_citation_entailment_0_to_2": 0,
        },
    }
    summary = human_review.calculate_summary(reviews, total_questions=4)

    assert summary["reviewed_questions"] == 2
    assert summary["pending_questions"] == 2
    assert summary["review_completion_percentage"] == 50.0
    assert summary["metrics"]["human_factual_correctness_0_to_2"]["average_score"] == 1.5


def test_save_outputs_records_the_actual_source_report(tmp_path: Path):
    report = make_report()
    questions = human_review.get_review_questions(report)
    progress = human_review.create_progress(report, "rag_report.json")
    progress["reviews"]["Q001"] = {
        "query_id": "Q001",
        "human_factual_correctness_0_to_2": 2,
        "human_completeness_0_to_2": 2,
        "human_citation_entailment_0_to_2": 2,
    }

    progress_path = tmp_path / "rag_progress.json"
    output_path = tmp_path / "rag_review.json"
    human_review.save_review_outputs(
        report,
        progress,
        questions,
        "rag_report.json",
        progress_path,
        output_path,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["source_benchmark_report"] == "rag_report.json"
    assert saved["summary"]["reviewed_questions"] == 1
    assert saved["pending_question_ids"] == []
