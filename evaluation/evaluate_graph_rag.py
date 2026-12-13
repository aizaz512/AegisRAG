from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_DIR / "evaluation" / "rag_eval.json"
REPORT_JSON = PROJECT_DIR / "evaluation" / "graph_rag_report.json"
REPORT_CSV = PROJECT_DIR / "evaluation" / "graph_rag_report.csv"

API_BASE_URL = "http://127.0.0.1:8000"
ASK_ENDPOINT = "/api/v1/graph-ask"
TIMEOUT_SECONDS = 600

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.llm_service import (  # noqa: E402
    ABSTENTION_MESSAGE,
    analyze_answer_citations,
    is_abstention_answer,
)
from app.security import get_api_auth_headers  # noqa: E402


# ============================================================
# DATASET VALIDATION
# ============================================================

def _require_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def load_dataset() -> dict[str, Any]:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("The Graph RAG dataset must be a JSON object.")

    for field in ("dataset_name", "version", "source_document"):
        if not isinstance(dataset.get(field), str) or not dataset[field].strip():
            raise ValueError(f"Dataset field '{field}' must be a non-empty string.")

    top_k = _require_int(dataset.get("top_k"), "top_k")
    candidate_k = _require_int(dataset.get("candidate_k"), "candidate_k")
    rank_constant = _require_int(dataset.get("rank_constant"), "rank_constant")
    batch_size = _require_int(dataset.get("batch_size"), "batch_size")
    max_context_chars = _require_int(dataset.get("max_context_chars"), "max_context_chars", 500)

    if candidate_k < top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k.")

    queries = dataset.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("The dataset must contain a non-empty queries list.")

    seen_ids: set[str] = set()
    for item in queries:
        if not isinstance(item, dict):
            raise ValueError("Every query entry must be a JSON object.")

        query_id = item.get("id")
        query = item.get("query")
        expected_answerable = item.get("expected_answerable")
        relevant_pages = item.get("relevant_pages")
        expected_facts = item.get("expected_facts", [])

        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("Every query must have a non-empty string id.")
        if query_id in seen_ids:
            raise ValueError(f"Duplicate query id: {query_id}")
        seen_ids.add(query_id)

        if not isinstance(query, str) or len(query.strip()) < 3:
            raise ValueError(f"Invalid query text for {query_id}.")
        if not isinstance(expected_answerable, bool):
            raise ValueError(f"{query_id} needs a boolean expected_answerable value.")
        if not isinstance(relevant_pages, list):
            raise ValueError(f"{query_id} needs a relevant_pages list.")
        if not isinstance(expected_facts, list) or any(not isinstance(x, str) for x in expected_facts):
            raise ValueError(f"{query_id}.expected_facts must be a list of strings.")

        normalized_pages: set[int] = set()
        for page in relevant_pages:
            normalized_pages.add(_require_int(page, f"{query_id}.relevant_pages[]"))
        if len(normalized_pages) != len(relevant_pages):
            raise ValueError(f"{query_id} contains duplicate relevant page labels.")

        if expected_answerable and not relevant_pages:
            raise ValueError(f"{query_id} is answerable but has no relevant pages.")
        if not expected_answerable and relevant_pages:
            raise ValueError(f"{query_id} is unsupported but has relevant pages.")
        if expected_answerable and not expected_facts:
            raise ValueError(f"{query_id} is answerable but has no expected_facts for human review.")
        if not expected_answerable and expected_facts:
            raise ValueError(f"{query_id} is unanswerable but has expected_facts.")

    dataset.update({
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rank_constant": rank_constant,
        "batch_size": batch_size,
        "max_context_chars": max_context_chars,
    })
    return dataset


# ============================================================
# HTTP REQUEST
# ============================================================

def post_json(endpoint: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    request = Request(
        url=API_BASE_URL + endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            **get_api_auth_headers(),
        },
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read()
            elapsed_ms = (time.perf_counter() - started) * 1000
            result = json.loads(body.decode("utf-8"))
            if not isinstance(result, dict):
                raise RuntimeError("API returned an unexpected response object.")
            return result, elapsed_ms
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to AegisRAG API. Is the server running? Details: {exc}"
        ) from exc


def build_payload(query: str, dataset: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": query,
        "top_k": dataset["top_k"],
        "candidate_k": dataset["candidate_k"],
        "rank_constant": dataset["rank_constant"],
        "batch_size": dataset["batch_size"],
        "max_context_chars": dataset["max_context_chars"],
    }


# ============================================================
# PAGE-LEVEL RETRIEVAL METRICS
# ============================================================

def normalize_page(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def calculate_page_metrics(
    sources: list[dict[str, Any]],
    relevant_pages: list[int],
    top_k: int,
) -> dict[str, Any]:
    relevant = set(relevant_pages)
    ranked_pages: list[int] = []
    seen: set[int] = set()

    for source in sources[:top_k]:
        page = normalize_page(source.get("page"))
        if page is not None and page not in seen:
            seen.add(page)
            ranked_pages.append(page)

    found = set(ranked_pages) & relevant
    precision = len(found) / top_k if top_k else 0.0
    recall = len(found) / len(relevant) if relevant else 0.0

    reciprocal_rank = 0.0
    for rank, page in enumerate(ranked_pages, start=1):
        if page in relevant:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, page in enumerate(ranked_pages, start=1)
        if page in relevant
    )
    ideal_count = min(len(relevant), top_k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    return {
        "retrieved_unique_pages": ranked_pages,
        "retrieval_page_precision_at_k": round(precision, 4),
        "retrieval_page_recall_at_k": round(recall, 4),
        "retrieval_page_mrr": round(reciprocal_rank, 4),
        "retrieval_page_ndcg_at_k": round(dcg / idcg if idcg else 0.0, 4),
    }


# ============================================================
# CITATION METRICS
# ============================================================

def citation_metrics(
    answer: str,
    sources: list[dict[str, Any]],
    relevant_pages: list[int],
    expected_answerable: bool,
) -> dict[str, Any]:
    allowed_ids = {
        str(source.get("source_id")).strip().upper()
        for source in sources
        if source.get("source_id")
    }

    diagnostics = analyze_answer_citations(
        answer=answer,
        allowed_source_ids=allowed_ids,
    )

    citations_present = bool(diagnostics.get("citation_ids"))
    citation_ids_valid = (
        citations_present
        and not diagnostics.get("unknown_source_ids")
    )

    content_count = int(diagnostics.get("content_paragraph_count", 0))
    uncited_count = len(diagnostics.get("uncited_paragraphs", []))
    paragraph_coverage = (
        (content_count - uncited_count) / content_count
        if content_count
        else (1.0 if diagnostics.get("is_abstention") else 0.0)
    )

    citation_set = set(diagnostics.get("unique_citation_ids", []))
    source_map = {
        str(source.get("source_id")).strip().upper(): normalize_page(source.get("page"))
        for source in sources
        if source.get("source_id")
    }
    cited_pages = sorted({
        source_map[source_id]
        for source_id in citation_set
        if source_id in source_map and source_map[source_id] is not None
    })

    page_precision = None
    page_recall = None
    if expected_answerable:
        relevant = set(relevant_pages)
        cited = set(cited_pages)
        page_precision = len(cited & relevant) / len(cited) if cited else 0.0
        page_recall = len(cited & relevant) / len(relevant) if relevant else 0.0

    return {
        "citation_ids": diagnostics.get("citation_ids", []),
        "allowed_source_ids": sorted(allowed_ids),
        "citation_ids_valid": citation_ids_valid,
        "citation_structure_valid": bool(diagnostics.get("valid")),
        "citation_reason_codes": diagnostics.get("reason_codes", []),
        "citation_paragraph_coverage": round(paragraph_coverage, 4),
        "uncited_paragraphs": diagnostics.get("uncited_paragraphs", []),
        "unknown_source_ids": diagnostics.get("unknown_source_ids", []),
        "cited_pages": cited_pages,
        "citation_page_precision": round(page_precision, 4) if page_precision is not None else None,
        "citation_page_recall": round(page_recall, 4) if page_recall is not None else None,
    }


# ============================================================
# ONE QUERY
# ============================================================

def evaluate_query(query_item: dict[str, Any], dataset: dict[str, Any]) -> dict[str, Any]:
    query_id = query_item["id"]
    query = query_item["query"]
    expected_answerable = query_item["expected_answerable"]
    relevant_pages = query_item["relevant_pages"]
    expected_facts = query_item.get("expected_facts", [])

    started = time.perf_counter()
    try:
        response, latency_ms = post_json(ASK_ENDPOINT, build_payload(query, dataset))
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "query_id": query_id,
            "query": query,
            "request_status": "error",
            "evaluation_status": "request_error",
            "provider_unavailable_reason": None,
            "error": str(exc),
            "expected_answerable": expected_answerable,
            "relevant_pages": relevant_pages,
            "expected_facts": expected_facts,
            "observed_answered": None,
            "observed_abstained": None,
            "answer": None,
            "sources": [],
            "generation_used": None,
            "retrieval_method": None,
            "candidate_count": None,
            "retrieved_count": None,
            "latency_ms": round(elapsed, 2),
            "human_review_required": False,
            "human_factual_correctness_0_to_2": None,
            "human_completeness_0_to_2": None,
            "human_citation_entailment_0_to_2": None,
            "human_review_notes": "",
        }

    answer = response.get("answer")
    sources = response.get("sources")
    generation_used = response.get("generation_used")

    if not isinstance(answer, str):
        raise RuntimeError(f"{query_id}: API returned an invalid answer field.")
    if not isinstance(sources, list) or any(not isinstance(x, dict) for x in sources):
        raise RuntimeError(f"{query_id}: API returned an invalid sources field.")
    if not isinstance(generation_used, bool):
        raise RuntimeError(f"{query_id}: API returned an invalid generation_used field.")

    retrieval_method = response.get("retrieval_method")
    # HTTP success and evaluation eligibility are separate. A verification
    # outage leaves retrieval measurable but makes answerability unknown.
    provider_unavailable = (
        isinstance(retrieval_method, str)
        and "verification_unavailable" in retrieval_method.casefold()
    )
    evaluation_status = "provider_unavailable" if provider_unavailable else "completed"

    # A normal non-abstention answer remains an answer even if its citations
    # are invalid; citation integrity is measured separately. An outage is
    # neither a successful answer nor a RAG false negative.
    observed_abstained = is_abstention_answer(answer) or not generation_used
    observed_answered = not observed_abstained
    if provider_unavailable:
        observed_abstained = None
        observed_answered = None

    citations = citation_metrics(
        answer=answer,
        sources=sources,
        relevant_pages=relevant_pages,
        expected_answerable=expected_answerable,
    )
    page_metrics = (
        calculate_page_metrics(sources, relevant_pages, dataset["top_k"])
        if expected_answerable
        else {
            "retrieved_unique_pages": sorted({
                normalize_page(source.get("page")) for source in sources
                if normalize_page(source.get("page")) is not None
            }),
            "retrieval_page_precision_at_k": None,
            "retrieval_page_recall_at_k": None,
            "retrieval_page_mrr": None,
            "retrieval_page_ndcg_at_k": None,
        }
    )

    return {
        "query_id": query_id,
        "query": query,
        "request_status": "ok",
        "evaluation_status": evaluation_status,
        "provider_unavailable_reason": (
            "verification_unavailable" if provider_unavailable else None
        ),
        "error": None,
        "expected_answerable": expected_answerable,
        "relevant_pages": relevant_pages,
        "expected_facts": expected_facts,
        "unsupported_reason": query_item.get("unsupported_reason"),
        "observed_answered": observed_answered,
        "observed_abstained": observed_abstained,
        "answer": answer,
        "sources": sources,
        "generation_used": generation_used,
        "retrieval_method": retrieval_method,
        "candidate_count": response.get("candidate_count"),
        "retrieved_count": response.get("retrieved_count"),
        "latency_ms": round(latency_ms, 2),
        **page_metrics,
        **citations,
        # Semantic correctness is not inferred from answerability or IDs.
        "human_review_required": True,
        "human_factual_correctness_0_to_2": None,
        "human_completeness_0_to_2": None,
        "human_citation_entailment_0_to_2": None,
        "human_review_notes": "",
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def calculate_answerability_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # request_status describes the HTTP/API request. evaluation_status describes
    # whether the result can be used to judge answerability.
    successful_requests = [row for row in rows if row["request_status"] == "ok"]
    provider_unavailable = [
        row for row in successful_requests
        if row.get("evaluation_status", "completed") == "provider_unavailable"
    ]
    valid = [
        row for row in successful_requests
        if row.get("evaluation_status", "completed") != "provider_unavailable"
    ]
    tp = fp = tn = fn = 0
    for row in valid:
        expected = row["expected_answerable"]
        answered = row["observed_answered"]
        if expected and answered:
            tp += 1
        elif expected and not answered:
            fn += 1
        elif not expected and not answered:
            tn += 1
        else:
            fp += 1

    total = len(valid)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "successful_requests": len(successful_requests),
        "failed_requests": len(rows) - len(successful_requests),
        "answerability_evaluated_requests": total,
        "provider_unavailable_requests": len(provider_unavailable),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "answerability_accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "answerability_precision": round(precision, 4),
        "answerability_recall": round(recall, 4),
        "unsupported_question_abstention_rate": round(specificity, 4),
        "answerability_f1": round(f1, 4),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return round(statistics.mean(values), 4) if values else None


def calculate_quality_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [
        row for row in rows
        if row["request_status"] == "ok"
        and row.get("evaluation_status", "completed") != "provider_unavailable"
        and row.get("observed_answered") is True
    ]
    answerable = [row for row in answered if row["expected_answerable"]]

    # Retrieval quality is independent of answer generation and verification.
    # Include answerable provider-outage rows when retrieval metrics exist.
    retrieval_evaluable = [
        row for row in rows
        if row["request_status"] == "ok"
        and row["expected_answerable"] is True
        and row.get("retrieval_page_recall_at_k") is not None
    ]
    provider_unavailable_answerable = [
        row for row in retrieval_evaluable
        if row.get("evaluation_status", "completed") == "provider_unavailable"
    ]
    return {
        "answered_responses": len(answered),
        "answerable_responses_reviewed_by_human": 0,
        "retrieval_evaluable_answerable_requests": len(retrieval_evaluable),
        "provider_unavailable_answerable_requests": len(provider_unavailable_answerable),
        "citation_identifier_validity_rate": _mean(answered, "citation_ids_valid"),
        "citation_structure_validity_rate": _mean(answered, "citation_structure_valid"),
        "average_citation_paragraph_coverage": _mean(answered, "citation_paragraph_coverage"),
        "average_cited_page_precision": _mean(answerable, "citation_page_precision"),
        "average_cited_page_recall": _mean(answerable, "citation_page_recall"),
        "average_retrieved_page_precision_at_k": _mean(retrieval_evaluable, "retrieval_page_precision_at_k"),
        "average_retrieved_page_recall_at_k": _mean(retrieval_evaluable, "retrieval_page_recall_at_k"),
        "average_retrieved_page_mrr": _mean(retrieval_evaluable, "retrieval_page_mrr"),
        "average_retrieved_page_ndcg_at_k": _mean(retrieval_evaluable, "retrieval_page_ndcg_at_k"),
        "semantic_answer_correctness": None,
        "semantic_answer_completeness": None,
        "semantic_citation_entailment": None,
    }


def calculate_latency_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = sorted(
        row["latency_ms"] for row in rows
        if row["request_status"] == "ok" and isinstance(row.get("latency_ms"), (int, float))
    )
    if not values:
        return {"average_latency_ms": None, "median_latency_ms": None, "p95_latency_ms": None}
    p95 = values[max(0, math.ceil(0.95 * len(values)) - 1)]
    return {
        "average_latency_ms": round(statistics.mean(values), 2),
        "median_latency_ms": round(statistics.median(values), 2),
        "p95_latency_ms": round(p95, 2),
    }


# ============================================================
# RUN BENCHMARK
# ============================================================

def run_evaluation(dataset: dict[str, Any], limit: int = 0) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_queries = dataset["queries"]
    queries = all_queries[:limit] if limit > 0 else all_queries
    if not queries:
        raise ValueError("No Graph RAG queries selected for evaluation.")

    print("\n" + "=" * 75)
    print("RUNNING AEGISRAG GRAPH RAG QUALITY EVALUATION")
    print("=" * 75)
    print("Each query makes a live Graph RAG request and may incur model/API usage.")

    for index, query_item in enumerate(queries, start=1):
        print(f"\n[{index}/{len(queries)}] {query_item['id']}: {query_item['query']}")
        row = evaluate_query(query_item, dataset)
        rows.append(row)

        if row["request_status"] == "error":
            print(f"REQUEST ERROR: {row['error']}")
        elif row.get("evaluation_status") == "provider_unavailable":
            print(
                "PROVIDER UNAVAILABLE: excluded from answerability metrics | "
                f"Retrieved={row['retrieved_count']} | "
                f"Latency={row['latency_ms']:.1f} ms"
            )
        else:
            print(
                f"Expected answerable={row['expected_answerable']} | "
                f"Answered={row['observed_answered']} | "
                f"Citation structure={row['citation_structure_valid']} | "
                f"Retrieved={row['retrieved_count']} | "
                f"Latency={row['latency_ms']:.1f} ms"
            )

    successful = sum(row["request_status"] == "ok" for row in rows)
    if successful == 0:
        raise RuntimeError("Evaluation aborted: zero API requests succeeded; no report generated.")

    return {
        "run_id": datetime.now(timezone.utc).isoformat(),
        "run_status": "complete" if successful == len(queries) else "partial",
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "source_document": dataset["source_document"],
        "configuration": {
            "top_k": dataset["top_k"],
            "candidate_k": dataset["candidate_k"],
            "rank_constant": dataset["rank_constant"],
            "batch_size": dataset["batch_size"],
            "max_context_chars": dataset["max_context_chars"],
        },
        "query_count": len(queries),
        "dataset_query_count": len(all_queries),
        "evaluation_scope": "limited_subset" if limit > 0 else "full_dataset",
        "successful_requests": successful,
        "failed_requests": len(queries) - successful,
        "answerability_metrics": calculate_answerability_metrics(rows),
        "quality_metrics": calculate_quality_summary(rows),
        "latency_metrics": calculate_latency_summary(rows),
        "interpretation_notes": [
            "Answerability metrics measure answering versus abstaining; they do not measure factual correctness.",
            "Page-level retrieval labels are a coarse proxy because the benchmark labels pages, not individual chunks.",
            "Citation identifier validity and citation structure validity are different checks.",
            "Cited-page precision/recall measure page overlap, not whether each cited passage entails each claim.",
            "Exact quotation checks are performed inside the production claim verifier, but its internal judgments are not currently returned by the public API.",
            "expected_facts are supplied for manual review. Semantic correctness, completeness, and citation entailment remain unscored until a reviewer fills the review fields.",
            "The benchmark uses one 14-page guide and does not establish generalization to other documents or domains.",
            "A partial run must not be compared directly with a complete run without accounting for failed requests."
        ],
        "query_results": rows,
    }


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports(report: dict[str, Any]) -> None:
    with REPORT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    fields = [
        "query_id", "query", "request_status", "evaluation_status",
        "provider_unavailable_reason", "expected_answerable",
        "observed_answered", "observed_abstained", "answer", "expected_facts",
        "retrieval_method", "candidate_count", "retrieved_count", "retrieved_unique_pages",
        "relevant_pages", "retrieval_page_precision_at_k", "retrieval_page_recall_at_k",
        "retrieval_page_mrr", "retrieval_page_ndcg_at_k", "citation_ids",
        "allowed_source_ids", "citation_ids_valid", "citation_structure_valid",
        "citation_reason_codes", "citation_paragraph_coverage", "uncited_paragraphs",
        "unknown_source_ids", "cited_pages", "citation_page_precision",
        "citation_page_recall", "latency_ms", "human_review_required",
        "human_factual_correctness_0_to_2", "human_completeness_0_to_2",
        "human_citation_entailment_0_to_2", "human_review_notes", "error",
    ]

    with REPORT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in report["query_results"]:
            csv_row = dict(row)
            for key in (
                "expected_facts", "retrieved_unique_pages", "relevant_pages",
                "citation_ids", "allowed_source_ids", "citation_reason_codes",
                "uncited_paragraphs", "unknown_source_ids", "cited_pages",
            ):
                csv_row[key] = json.dumps(csv_row.get(key), ensure_ascii=False)
            writer.writerow({field: csv_row.get(field) for field in fields})


def display_summary(report: dict[str, Any]) -> None:
    answerability = report["answerability_metrics"]
    quality = report["quality_metrics"]
    latency = report["latency_metrics"]

    print("\n" + "=" * 75)
    print("AEGISRAG GRAPH RAG EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Status: {report['run_status'].upper()}")
    print(f"Queries: {report['query_count']} | Successful: {report['successful_requests']} | Failed: {report['failed_requests']}")
    print("\nANSWERABILITY")
    for key, value in answerability.items():
        print(f"{key}: {value}")
    print("\nCITATION / RETRIEVAL QUALITY")
    for key, value in quality.items():
        print(f"{key}: {value}")
    print("\nLATENCY")
    for key, value in latency.items():
        print(f"{key}: {value}")
    print("\nSemantic answer correctness/completeness/entailment require manual review.")
    print("=" * 75)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AegisRAG Graph RAG answer quality.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N dataset questions; 0 runs the full dataset.")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")

    print("AEGISRAG GRAPH RAG EVALUATOR v2")
    dataset = load_dataset()
    selected = dataset["queries"][:args.limit] if args.limit else dataset["queries"]
    answerable = sum(item["expected_answerable"] for item in selected)
    unanswerable = len(selected) - answerable
    print(f"Dataset: {dataset['dataset_name']} v{dataset['version']}")
    print(f"Questions selected: {len(selected)} / {len(dataset['queries'])} | Answerable: {answerable} | Unanswerable: {unanswerable}")

    report = run_evaluation(dataset, limit=args.limit)
    display_summary(report)
    save_reports(report)
    print(f"\nJSON report: {REPORT_JSON}")
    print(f"CSV report:  {REPORT_CSV}")
    print("Graph RAG evaluation completed.")


if __name__ == "__main__":
    main()
