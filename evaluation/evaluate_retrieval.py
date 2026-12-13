from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
import sys

from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_DIR / "evaluation" / "retrieval_eval.json"
REPORT_JSON = PROJECT_DIR / "evaluation" / "retrieval_report.json"
REPORT_CSV = PROJECT_DIR / "evaluation" / "retrieval_report.csv"

API_BASE_URL = "http://127.0.0.1:8000"
TIMEOUT_SECONDS = 300

ENDPOINTS = {
    "dense": "/api/v1/search",
    "hybrid": "/api/v1/hybrid-search",
    "reranked": "/api/v1/reranked-search",
}

METHODS = ("dense", "hybrid", "reranked")

# Make the project root importable when this script is run directly.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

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
        raise ValueError("The retrieval dataset must be a JSON object.")

    for field in ("dataset_name", "version", "source_document"):
        if not isinstance(dataset.get(field), str) or not dataset[field].strip():
            raise ValueError(f"Dataset field '{field}' must be a non-empty string.")

    top_k = _require_int(dataset.get("top_k"), "top_k")
    candidate_k = _require_int(dataset.get("candidate_k"), "candidate_k")
    rank_constant = _require_int(dataset.get("rank_constant"), "rank_constant")
    batch_size = _require_int(dataset.get("batch_size"), "batch_size")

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
        relevant_pages = item.get("relevant_pages")

        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("Every query must have a non-empty string id.")
        if query_id in seen_ids:
            raise ValueError(f"Duplicate query id: {query_id}")
        seen_ids.add(query_id)

        if not isinstance(query, str) or len(query.strip()) < 3:
            raise ValueError(f"Invalid query text for {query_id}.")
        if not isinstance(relevant_pages, list) or not relevant_pages:
            raise ValueError(f"{query_id} must have at least one relevant page.")

        normalized_pages: set[int] = set()
        for page in relevant_pages:
            normalized_pages.add(_require_int(page, f"{query_id}.relevant_pages[]"))
        if len(normalized_pages) != len(relevant_pages):
            raise ValueError(f"{query_id} contains duplicate relevant page labels.")

    # Normalize validated values to make downstream payloads predictable.
    dataset["top_k"] = top_k
    dataset["candidate_k"] = candidate_k
    dataset["rank_constant"] = rank_constant
    dataset["batch_size"] = batch_size
    return dataset


# ============================================================
# HTTP CLIENT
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
                raise RuntimeError(f"{endpoint} returned a non-object JSON response.")
            return result, elapsed_ms
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to AegisRAG API. Is the server running? Details: {exc}"
        ) from exc


# ============================================================
# REQUEST PAYLOADS AND PAGE NORMALIZATION
# ============================================================

def build_payload(method: str, query: str, config: dict[str, Any]) -> dict[str, Any]:
    common = {"query": query, "top_k": config["top_k"]}
    if method == "dense":
        return common

    hybrid = {
        **common,
        "candidate_k": config["candidate_k"],
        "rank_constant": config["rank_constant"],
    }
    if method == "hybrid":
        return hybrid
    if method == "reranked":
        return {**hybrid, "batch_size": config["batch_size"]}
    raise ValueError(f"Unknown retrieval method: {method}")


def normalize_page(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ============================================================
# PAGE-LEVEL RANKING METRICS
# ============================================================

def unique_ranked_pages(results: list[dict[str, Any]], top_k: int) -> list[int | None]:
    """Keep the first occurrence of each page in the top-k result rows."""
    pages: list[int | None] = []
    seen: set[int] = set()

    for item in results[:top_k]:
        page = normalize_page(item.get("page"))
        if page is None or page in seen:
            continue
        seen.add(page)
        pages.append(page)
    return pages


def calculate_metrics(
    results: list[dict[str, Any]],
    relevant_pages: list[int],
    top_k: int,
) -> dict[str, Any]:
    """Calculate metrics against page-level labels.

    Duplicate chunks from the same page count once for page ranking metrics.
    Precision@K is divided by configured K, so missing/duplicate pages do not
    artificially improve precision. Recall@K is based on unique relevant pages.
    """
    relevant = set(relevant_pages)
    ranked_pages = unique_ranked_pages(results, top_k)
    found = {page for page in ranked_pages if page in relevant}

    recall = len(found) / len(relevant) if relevant else 0.0
    precision = len(found) / top_k if top_k else 0.0
    hit = 1.0 if found else 0.0

    reciprocal_rank = 0.0
    for rank, page in enumerate(ranked_pages, start=1):
        if page in relevant:
            reciprocal_rank = 1.0 / rank
            break

    # Binary page relevance; DCG discounts lower-ranked unique pages.
    dcg = 0.0
    for rank, page in enumerate(ranked_pages[:top_k], start=1):
        relevance = 1 if page in relevant else 0
        dcg += ((2**relevance) - 1) / math.log2(rank + 1)

    ideal_relevant_count = min(len(relevant), top_k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )
    ndcg = dcg / idcg if idcg else 0.0

    return {
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "mrr": round(reciprocal_rank, 4),
        "hit_rate": round(hit, 4),
        "ndcg_at_k": round(ndcg, 4),
        "ranked_unique_pages": ranked_pages,
        "retrieved_result_pages": [normalize_page(x.get("page")) for x in results],
        "relevant_pages": sorted(relevant),
    }


# ============================================================
# WARM-UP AND QUERY EVALUATION
# ============================================================

def warm_up(methods: tuple[str, ...], first_query: str, config: dict[str, Any]) -> dict[str, float]:
    print("\n" + "=" * 75)
    print("WARMING UP RETRIEVAL ENDPOINTS (WARM-UP RESULTS ARE NOT SCORED)")
    print("=" * 75)

    warmup_times: dict[str, float] = {}
    for method in methods:
        _, elapsed = post_json(
            ENDPOINTS[method],
            build_payload(method, first_query, config),
        )
        warmup_times[method] = round(elapsed, 2)
        print(f"{method}: {elapsed:.2f} ms")
    return warmup_times


def evaluate_query(
    method: str,
    query_item: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    response, latency_ms = post_json(
        ENDPOINTS[method],
        build_payload(method, query_item["query"], config),
    )

    results = response.get("results")
    if not isinstance(results, list):
        raise RuntimeError(f"{method} returned an invalid results field for {query_item['id']}.")
    if len(results) > config["top_k"]:
        raise RuntimeError(f"{method} returned more results than top_k for {query_item['id']}.")
    if any(not isinstance(item, dict) for item in results):
        raise RuntimeError(f"{method} returned a malformed result row for {query_item['id']}.")

    metrics = calculate_metrics(
        results=results,
        relevant_pages=query_item["relevant_pages"],
        top_k=config["top_k"],
    )

    return {
        "method": method,
        "query_id": query_item["id"],
        "query": query_item["query"],
        **metrics,
        "latency_ms": round(latency_ms, 2),
        "result_count": len(results),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 2)


def run_evaluation(dataset: dict[str, Any], limit: int = 0) -> dict[str, Any]:
    config = {
        "top_k": dataset["top_k"],
        "candidate_k": dataset["candidate_k"],
        "rank_constant": dataset["rank_constant"],
        "batch_size": dataset["batch_size"],
    }

    all_queries = dataset["queries"]
    queries = all_queries[:limit] if limit > 0 else all_queries
    if not queries:
        raise ValueError("No retrieval queries selected for evaluation.")
    warmup_times = warm_up(METHODS, queries[0]["query"], config)

    rows: list[dict[str, Any]] = []
    print("\n" + "=" * 75)
    print("RUNNING PAGE-LABELLED RETRIEVAL BENCHMARK")
    print("=" * 75)

    for method in METHODS:
        print(f"\nMETHOD: {method.upper()}")
        for index, item in enumerate(queries, start=1):
            row = evaluate_query(method, item, config)
            rows.append(row)
            print(
                f"[{index}/{len(queries)}] {row['query_id']} | "
                f"Recall@{config['top_k']}={row['recall_at_k']:.3f} | "
                f"MRR={row['mrr']:.3f} | nDCG={row['ndcg_at_k']:.3f} | "
                f"Latency={row['latency_ms']:.1f} ms"
            )

    summary: dict[str, Any] = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        latencies = [row["latency_ms"] for row in method_rows]
        summary[method] = {
            "query_count": len(method_rows),
            "mean_recall_at_k": round(statistics.mean(r["recall_at_k"] for r in method_rows), 4),
            "mean_precision_at_k": round(statistics.mean(r["precision_at_k"] for r in method_rows), 4),
            "mean_mrr": round(statistics.mean(r["mrr"] for r in method_rows), 4),
            "mean_hit_rate": round(statistics.mean(r["hit_rate"] for r in method_rows), 4),
            "mean_ndcg_at_k": round(statistics.mean(r["ndcg_at_k"] for r in method_rows), 4),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "median_latency_ms": round(statistics.median(latencies), 2),
            "p95_latency_ms": _percentile(latencies, 0.95),
        }

    return {
        "run_status": "complete",
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "source_document": dataset["source_document"],
        "label_granularity": "page-level; chunks from the same page are deduplicated for ranking metrics",
        "configuration": config,
        "query_count": len(queries),
        "dataset_query_count": len(all_queries),
        "evaluation_scope": "limited_subset" if limit > 0 else "full_dataset",
        "methods": list(METHODS),
        "warmup_latency_ms_excluded_from_summary": warmup_times,
        "summary": summary,
        "query_results": rows,
        "interpretation_notes": [
            "Relevance labels are page-level, not chunk-level or claim-level.",
            "Duplicate chunks from the same page count once in Recall@K, Precision@K, MRR, Hit Rate, and nDCG@K.",
            "Precision@K is divided by configured K; returning fewer than K unique pages is penalized.",
            "Binary relevance is used for nDCG@K; all labelled relevant pages have equal gain.",
            "This benchmark contains answerable questions only. Use the Graph RAG benchmark for unanswerable questions and abstention behavior.",
            "Latency is end-to-end HTTP latency. One warm-up request per endpoint is excluded from the reported method averages.",
            "The dataset is one 14-page study guide, so the results do not establish general performance across unrelated document collections."
        ],
    }


# ============================================================
# REPORT OUTPUT
# ============================================================

def save_reports(report: dict[str, Any]) -> None:
    with REPORT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    fields = [
        "method", "query_id", "query", "recall_at_k", "precision_at_k",
        "mrr", "hit_rate", "ndcg_at_k", "ranked_unique_pages",
        "retrieved_result_pages", "relevant_pages", "latency_ms", "result_count",
    ]
    with REPORT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in report["query_results"]:
            csv_row = dict(row)
            for key in ("ranked_unique_pages", "retrieved_result_pages", "relevant_pages"):
                csv_row[key] = json.dumps(csv_row[key], ensure_ascii=False)
            writer.writerow({field: csv_row.get(field) for field in fields})


def display_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("AEGISRAG RETRIEVAL EVALUATION SUMMARY")
    print("=" * 100)
    print(f"Dataset: {report['dataset_name']} v{report['dataset_version']}")
    print(f"Queries: {report['query_count']} | K={report['configuration']['top_k']}")
    print("\nMethod       Recall@K   Precision@K       MRR   Hit Rate    nDCG@K   Mean ms   Median ms      P95 ms")
    print("-" * 100)
    for method, metrics in report["summary"].items():
        print(
            f"{method:<12} {metrics['mean_recall_at_k']:>8.3f} "
            f"{metrics['mean_precision_at_k']:>12.3f} "
            f"{metrics['mean_mrr']:>9.3f} {metrics['mean_hit_rate']:>10.3f} "
            f"{metrics['mean_ndcg_at_k']:>9.3f} {metrics['mean_latency_ms']:>9.1f} "
            f"{metrics['median_latency_ms']:>11.1f} {metrics['p95_latency_ms']:>11.1f}"
        )
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AegisRAG retrieval quality.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N dataset questions; 0 runs the full dataset.")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")

    print("AEGISRAG RETRIEVAL EVALUATOR v2")
    dataset = load_dataset()
    selected_count = min(args.limit, len(dataset["queries"])) if args.limit else len(dataset["queries"])
    print(f"Dataset: {dataset['dataset_name']} v{dataset['version']}")
    print(f"Questions selected: {selected_count} / {len(dataset['queries'])}")

    report = run_evaluation(dataset, limit=args.limit)
    display_summary(report)
    save_reports(report)
    print(f"\nJSON report: {REPORT_JSON}")
    print(f"CSV report:  {REPORT_CSV}")
    print("Retrieval evaluation completed.")


if __name__ == "__main__":
    main()
