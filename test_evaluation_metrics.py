from __future__ import annotations

from evaluation.evaluate_retrieval import calculate_metrics
from evaluation.evaluate_graph_rag import (
    calculate_answerability_metrics,
    calculate_page_metrics,
    citation_metrics,
)


def test_retrieval_metrics_deduplicate_pages_and_score_ideal_order():
    results = [
        {"page": 6},
        {"page": 6},  # duplicate chunk from the same page
        {"page": 5},
        {"page": 12},
        {"page": 13},
    ]

    metrics = calculate_metrics(
        results=results,
        relevant_pages=[5, 6],
        top_k=5,
    )

    assert metrics["ranked_unique_pages"] == [6, 5, 12, 13]
    assert metrics["recall_at_k"] == 1.0
    assert metrics["precision_at_k"] == 0.4
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_k"] == 1.0


def test_retrieval_ndcg_penalizes_relevant_pages_ranked_later():
    results = [
        {"page": 3},
        {"page": 6},
        {"page": 5},
        {"page": 12},
        {"page": 13},
    ]

    metrics = calculate_metrics(
        results=results,
        relevant_pages=[5, 6],
        top_k=5,
    )

    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 0.5
    assert 0.0 < metrics["ndcg_at_k"] < 1.0


def test_graph_page_metrics_deduplicate_same_page_sources():
    sources = [
        {"source_id": "S1", "page": 6},
        {"source_id": "S2", "page": 6},
        {"source_id": "S3", "page": 5},
    ]

    metrics = calculate_page_metrics(
        sources=sources,
        relevant_pages=[5, 6],
        top_k=5,
    )

    assert metrics["retrieved_unique_pages"] == [6, 5]
    assert metrics["retrieval_page_precision_at_k"] == 0.4
    assert metrics["retrieval_page_recall_at_k"] == 1.0
    assert metrics["retrieval_page_mrr"] == 1.0
    assert metrics["retrieval_page_ndcg_at_k"] == 1.0


def test_graph_citation_metrics_use_production_citation_validator():
    result = citation_metrics(
        answer="The context-window example is on this page [S1].",
        sources=[
            {"source_id": "S1", "page": 6},
            {"source_id": "S2", "page": 5},
        ],
        relevant_pages=[6],
        expected_answerable=True,
    )

    assert result["citation_ids_valid"] is True
    assert result["citation_structure_valid"] is True
    assert result["citation_page_precision"] == 1.0
    assert result["citation_page_recall"] == 1.0


def test_answerability_confusion_metrics():
    rows = [
        {"request_status": "ok", "expected_answerable": True, "observed_answered": True},
        {"request_status": "ok", "expected_answerable": True, "observed_answered": False},
        {"request_status": "ok", "expected_answerable": False, "observed_answered": False},
        {"request_status": "ok", "expected_answerable": False, "observed_answered": True},
    ]

    metrics = calculate_answerability_metrics(rows)

    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["answerability_accuracy"] == 0.5
    assert metrics["answerability_precision"] == 0.5
    assert metrics["answerability_recall"] == 0.5
    assert metrics["unsupported_question_abstention_rate"] == 0.5
    assert metrics["answerability_f1"] == 0.5
