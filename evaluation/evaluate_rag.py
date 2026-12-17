
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time

from pathlib import Path
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================
# PROJECT PATHS AND INTERNAL IMPORTS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Ensure the project root is available when this file is
# executed directly with: python evaluation/evaluate_rag.py
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.llm_service import (  # noqa: E402
    ABSTENTION_MESSAGE,
    extract_citation_ids,
)
from app.security import get_api_auth_headers  # noqa: E402


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILE = PROJECT_DIR / "evaluation" / "rag_eval.json"

REPORT_JSON = PROJECT_DIR / "evaluation" / "rag_report.json"
REPORT_CSV = PROJECT_DIR / "evaluation" / "rag_report.csv"

# Limited and partial runs use separate paths by default.
# This prevents an incomplete evaluation from replacing the
# official full-dataset benchmark results.
SMOKE_REPORT_JSON = (
    PROJECT_DIR / "evaluation" / "rag_smoke_report.json"
)
SMOKE_REPORT_CSV = (
    PROJECT_DIR / "evaluation" / "rag_smoke_report.csv"
)

API_BASE_URL = "http://127.0.0.1:8000"
ASK_ENDPOINT = "/api/v1/ask"
TIMEOUT_SECONDS = 600


# ============================================================
# COMMAND-LINE ARGUMENTS AND QUERY SELECTION
# ============================================================

def positive_integer(value: str) -> int:
    """Argparse type that accepts positive integers only."""

    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        ) from exc

    if parsed < 1:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        )

    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the evaluator command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate AegisRAG standard RAG answerability, citations, "
            "and latency. Use --limit for a small smoke test or "
            "--query-id to evaluate specific dataset questions."
        )
    )

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument(
        "--limit",
        type=positive_integer,
        metavar="N",
        help=(
            "Evaluate only the first N questions in dataset order. "
            "For example: --limit 1"
        ),
    )

    selection.add_argument(
        "--query-id",
        action="append",
        dest="query_ids",
        metavar="ID",
        help=(
            "Evaluate a specific query ID. Repeat the option to select "
            "multiple IDs. For example: --query-id Q006"
        ),
    )

    parser.add_argument(
        "--output-prefix",
        metavar="PATH",
        help=(
            "Optional report filename prefix, relative to the project "
            "root unless an absolute path is supplied. The evaluator "
            "adds .json and .csv. Example: evaluation/q006_check"
        ),
    )

    return parser


def select_queries(
    dataset_queries: list[dict[str, Any]],
    limit: int | None = None,
    query_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Select dataset questions without changing their original order."""

    if limit is not None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError(
                "limit must be a positive integer."
            )

        return dataset_queries[:limit]

    if query_ids:
        requested_ids = [
            str(query_id).strip()
            for query_id in query_ids
        ]

        if any(not query_id for query_id in requested_ids):
            raise ValueError(
                "Query IDs cannot be empty."
            )

        if len(set(requested_ids)) != len(requested_ids):
            raise ValueError(
                "Duplicate query IDs were supplied."
            )

        available = {
            item["id"]
            for item in dataset_queries
        }

        unknown = [
            query_id
            for query_id in requested_ids
            if query_id not in available
        ]

        if unknown:
            raise ValueError(
                "Unknown query ID(s): " + ", ".join(unknown)
            )

        requested_set = set(requested_ids)

        # Preserve dataset order, even if the user lists IDs in a
        # different order on the command line.
        return [
            item
            for item in dataset_queries
            if item["id"] in requested_set
        ]

    return list(dataset_queries)


def resolve_report_paths(
    is_full_dataset: bool,
    run_status: str,
    output_prefix: str | Path | None = None,
) -> tuple[Path, Path]:
    """
    Resolve JSON and CSV paths based on evaluation scope and status.

    Only a complete full-dataset run may use the official benchmark
    report paths by default.

    Subset runs and partial full-dataset runs use smoke-test paths.
    """

    if run_status not in {"complete", "partial"}:
        raise ValueError(
            "run_status must be 'complete' or 'partial'."
        )

    if output_prefix is None:

        # Only a fully successful full-dataset run may replace
        # the official benchmark reports.
        if (
            is_full_dataset
            and run_status == "complete"
        ):
            return REPORT_JSON, REPORT_CSV

        return SMOKE_REPORT_JSON, SMOKE_REPORT_CSV

    prefix = Path(output_prefix).expanduser()

    if not prefix.is_absolute():
        prefix = PROJECT_DIR / prefix

    # Treat a supplied .json or .csv path as a prefix, not as a
    # request to write only one report format.
    if prefix.suffix.lower() in {".json", ".csv"}:
        prefix = prefix.with_suffix("")

    return (
        prefix.with_suffix(".json"),
        prefix.with_suffix(".csv"),
    )


# ============================================================
# API REQUEST
# ============================================================

def post_json(
    endpoint: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    """Send a JSON POST request to the AegisRAG API."""

    url = API_BASE_URL + endpoint

    request = Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            **get_api_auth_headers(),
        },
        method="POST",
    )

    start = time.perf_counter()

    try:
        with urlopen(
            request,
            timeout=TIMEOUT_SECONDS,
        ) as response:
            body = response.read()
            elapsed = (time.perf_counter() - start) * 1000
            result = json.loads(body.decode("utf-8"))

            if not isinstance(result, dict):
                raise RuntimeError(
                    "API returned an unexpected response."
                )

            return result, elapsed

    except HTTPError as exc:
        error_body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"HTTP {exc.code} from {endpoint}: {error_body}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            "Cannot connect to AegisRAG API. "
            f"Is the server running? Details: {exc}"
        ) from exc


# ============================================================
# DATASET VALIDATION
# ============================================================

def load_dataset() -> dict[str, Any]:
    """Load and validate the RAG benchmark dataset."""

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    with DATASET_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError(
            "The evaluation dataset must be a JSON object."
        )

    queries = dataset.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "The dataset must contain at least one query."
        )

    top_k = dataset.get("top_k")
    candidate_k = dataset.get("candidate_k")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not isinstance(candidate_k, int)
        or isinstance(candidate_k, bool)
    ):
        raise ValueError(
            "top_k and candidate_k must be integers."
        )

    if top_k < 1 or candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k, "
            "and top_k must be positive."
        )

    seen_ids: set[str] = set()

    for item in queries:

        if not isinstance(item, dict):
            raise ValueError(
                "Every query entry must be a JSON object."
            )

        query_id = item.get("id")
        query = item.get("query")
        expected_answerable = item.get("expected_answerable")
        relevant_pages = item.get("relevant_pages")

        if (
            not isinstance(query_id, str)
            or not query_id.strip()
        ):
            raise ValueError(
                "Every query must have a valid ID."
            )

        if query_id in seen_ids:
            raise ValueError(
                f"Duplicate query ID: {query_id}"
            )

        seen_ids.add(query_id)

        if (
            not isinstance(query, str)
            or len(query.strip()) < 3
        ):
            raise ValueError(
                f"Invalid query text for {query_id}."
            )

        if not isinstance(expected_answerable, bool):
            raise ValueError(
                f"{query_id} needs a boolean expected_answerable value."
            )

        if not isinstance(relevant_pages, list):
            raise ValueError(
                f"{query_id} needs a relevant_pages list."
            )

        if any(
            not isinstance(page, int)
            or isinstance(page, bool)
            or page < 1
            for page in relevant_pages
        ):
            raise ValueError(
                f"{query_id} contains invalid page numbers."
            )

        if expected_answerable and not relevant_pages:
            raise ValueError(
                f"{query_id} is answerable but has no relevant pages."
            )

        if not expected_answerable and relevant_pages:
            raise ValueError(
                f"{query_id} is unsupported but has relevant pages."
            )

    # Validate every field needed to build the request before starting
    # any live API calls.
    for key in (
        "rank_constant",
        "batch_size",
        "max_context_chars",
        "dataset_name",
        "version",
        "source_document",
    ):
        if key not in dataset:
            raise ValueError(
                f"The evaluation dataset is missing required field: {key}"
            )

    for key in (
        "rank_constant",
        "batch_size",
        "max_context_chars",
    ):
        value = dataset[key]

        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 1
        ):
            raise ValueError(
                f"Dataset setting {key} must be a positive integer."
            )

    return dataset


# ============================================================
# REQUEST PAYLOAD
# ============================================================

def build_payload(
    query: str,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    """Build the request expected by POST /api/v1/ask."""

    return {
        "query": query,
        "top_k": dataset["top_k"],
        "candidate_k": dataset["candidate_k"],
        "rank_constant": dataset["rank_constant"],
        "batch_size": dataset["batch_size"],
        "max_context_chars": dataset["max_context_chars"],
    }


# ============================================================
# ANSWER NORMALIZATION
# ============================================================

def normalize_text(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def is_abstention_answer(answer: str) -> bool:
    return (
        normalize_text(answer)
        == normalize_text(ABSTENTION_MESSAGE)
    )


def normalize_page(value: Any) -> int | None:

    if value is None:
        return None

    try:
        return int(value)

    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# CITATION METRICS
# ============================================================

def evaluate_citations(
    answer: str,
    sources: list[dict[str, Any]],
    relevant_pages: list[int],
    expected_answerable: bool,
    observed_answered: bool,
) -> dict[str, Any]:
    """
    Evaluate citation identifiers and cited-page relevance.

    Uses the same citation parser as the production RAG pipeline.

    Supports grouped citations such as:
        [S1]
        [S1, S2]
        [S1, S2, S3]

    Page precision and recall use manually labelled relevant pages.
    These metrics do not establish semantic entailment.
    """

    if not observed_answered:
        return {
            "citation_ids": [],
            "allowed_source_ids": [],
            "citation_ids_valid": None,
            "citation_paragraph_coverage": None,
            "cited_pages": [],
            "citation_page_precision": None,
            "citation_page_recall": None,
        }

    citation_ids = extract_citation_ids(answer)

    allowed_source_ids = {
        str(item.get("source_id")).upper()
        for item in sources
        if item.get("source_id")
    }

    citation_set = set(citation_ids)

    # A normal answer requires at least one valid source identifier.
    citation_ids_valid = (
        bool(citation_ids)
        and citation_set.issubset(allowed_source_ids)
    )

    paragraphs = re.split(
        r"\n\s*\n",
        answer,
    )

    content_paragraphs = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        lines = [
            line.strip()
            for line in paragraph.splitlines()
            if line.strip()
        ]

        # Standalone Markdown headings are not factual paragraphs.
        if lines and all(
            re.match(r"^#{1,6}\s+", line)
            for line in lines
        ):
            continue

        content_paragraphs.append(paragraph)

    cited_paragraphs = sum(
        1
        for paragraph in content_paragraphs
        if extract_citation_ids(paragraph)
    )

    paragraph_coverage = (
        cited_paragraphs / len(content_paragraphs)
        if content_paragraphs
        else 0.0
    )

    source_map = {
        str(item.get("source_id")).upper(): normalize_page(
            item.get("page")
        )
        for item in sources
        if item.get("source_id")
    }

    cited_pages = sorted(
        {
            source_map[source_id]
            for source_id in citation_set
            if source_id in source_map
            and source_map[source_id] is not None
        }
    )

    precision = None
    recall = None

    if expected_answerable:

        relevant_set = set(relevant_pages)
        cited_page_set = set(cited_pages)

        precision = (
            len(cited_page_set & relevant_set)
            / len(cited_page_set)
            if cited_page_set
            else 0.0
        )

        recall = (
            len(cited_page_set & relevant_set)
            / len(relevant_set)
            if relevant_set
            else 0.0
        )

    return {
        "citation_ids": citation_ids,
        "allowed_source_ids": sorted(allowed_source_ids),
        "citation_ids_valid": citation_ids_valid,
        "citation_paragraph_coverage": round(
            paragraph_coverage,
            4,
        ),
        "cited_pages": cited_pages,
        "citation_page_precision": (
            round(precision, 4)
            if precision is not None
            else None
        ),
        "citation_page_recall": (
            round(recall, 4)
            if recall is not None
            else None
        ),
    }


# ============================================================
# EVALUATE ONE QUERY
# ============================================================

def evaluate_query(
    query_item: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    """Run one RAG benchmark query and calculate its metrics."""

    query_id = query_item["id"]
    query = query_item["query"]

    expected_answerable = query_item["expected_answerable"]
    relevant_pages = query_item["relevant_pages"]

    payload = build_payload(
        query=query,
        dataset=dataset,
    )

    start = time.perf_counter()

    try:
        response, latency_ms = post_json(
            ASK_ENDPOINT,
            payload,
        )

    except Exception as exc:

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return {
            "query_id": query_id,
            "query": query,
            "request_status": "error",
            "error": str(exc),
            "expected_answerable": expected_answerable,
            "observed_answered": None,
            "observed_abstained": None,
            "answer": None,
            "sources": [],
            "generation_used": None,
            "retrieval_method": None,
            "citation_ids": [],
            "allowed_source_ids": [],
            "citation_ids_valid": None,
            "citation_paragraph_coverage": None,
            "cited_pages": [],
            "relevant_pages": relevant_pages,
            "citation_page_precision": None,
            "citation_page_recall": None,
            "latency_ms": round(elapsed, 2),
            "candidate_count": None,
            "retrieved_count": None,
            "human_review_required": False,
        }

    # Validate response structure.
    answer = response.get("answer")
    sources = response.get("sources")
    generation_used = response.get("generation_used")

    if not isinstance(answer, str):
        raise RuntimeError(
            f"{query_id}: API returned an invalid answer."
        )

    if not isinstance(sources, list):
        raise RuntimeError(
            f"{query_id}: API returned invalid sources."
        )

    if not isinstance(generation_used, bool):
        raise RuntimeError(
            f"{query_id}: API returned invalid generation_used."
        )

    # An answer is considered unsupported when the system:
    # - returns the prescribed abstention;
    # - provides no sources; or
    # - did not invoke Gemini.
    observed_abstained = (
        is_abstention_answer(answer)
        or not sources
        or not generation_used
    )

    observed_answered = not observed_abstained

    citation_metrics = evaluate_citations(
        answer=answer,
        sources=sources,
        relevant_pages=relevant_pages,
        expected_answerable=expected_answerable,
        observed_answered=observed_answered,
    )

    return {
        "query_id": query_id,
        "query": query,
        "request_status": "ok",
        "error": None,
        "expected_answerable": expected_answerable,
        "observed_answered": observed_answered,
        "observed_abstained": observed_abstained,
        "answer": answer,
        "sources": sources,
        "generation_used": generation_used,
        "retrieval_method": response.get("retrieval_method"),
        **citation_metrics,
        "relevant_pages": relevant_pages,
        "latency_ms": round(latency_ms, 2),
        "candidate_count": response.get("candidate_count"),
        "retrieved_count": response.get("retrieved_count"),

        # Semantic correctness still needs human review.
        "human_review_required": (
            expected_answerable and observed_answered
        ),
    }


# ============================================================
# ANSWERABILITY METRICS
# ============================================================

def calculate_answerability_metrics(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Calculate answerability classification metrics.

    TP: Answerable question correctly answered.
    FN: Answerable question incorrectly rejected.
    TN: Unsupported question correctly rejected.
    FP: Unsupported question incorrectly answered.
    """

    valid_rows = [
        row
        for row in rows
        if row["request_status"] == "ok"
    ]

    true_positive = 0
    false_negative = 0
    true_negative = 0
    false_positive = 0

    for row in valid_rows:

        expected = row["expected_answerable"]
        answered = row["observed_answered"]

        if expected and answered:
            true_positive += 1

        elif expected and not answered:
            false_negative += 1

        elif not expected and not answered:
            true_negative += 1

        elif not expected and answered:
            false_positive += 1

    total = len(valid_rows)

    accuracy = (
        (true_positive + true_negative) / total
        if total
        else 0.0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )

    specificity = (
        true_negative / (true_negative + false_positive)
        if (true_negative + false_positive)
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "successful_requests": total,
        "failed_requests": len(rows) - total,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "answerability_accuracy": round(accuracy, 4),
        "answerability_precision": round(precision, 4),
        "answerability_recall": round(recall, 4),
        "unsupported_question_abstention_rate": round(
            specificity,
            4,
        ),
        "answerability_f1": round(f1, 4),
    }


# ============================================================
# AGGREGATE CITATION METRICS
# ============================================================

def calculate_citation_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate citation metrics from successful responses."""

    answered_rows = [
        row
        for row in rows
        if row["request_status"] == "ok"
        and row["observed_answered"]
    ]

    citation_checks = [
        row["citation_ids_valid"]
        for row in answered_rows
        if row["citation_ids_valid"] is not None
    ]

    paragraph_coverages = [
        row["citation_paragraph_coverage"]
        for row in answered_rows
        if row["citation_paragraph_coverage"] is not None
    ]

    page_precision = [
        row["citation_page_precision"]
        for row in answered_rows
        if row["citation_page_precision"] is not None
    ]

    page_recall = [
        row["citation_page_recall"]
        for row in answered_rows
        if row["citation_page_recall"] is not None
    ]

    return {
        "answered_queries": len(answered_rows),

        "citation_identifier_validity_rate": (
            round(
                sum(citation_checks) / len(citation_checks),
                4,
            )
            if citation_checks
            else None
        ),

        "average_citation_paragraph_coverage": (
            round(
                statistics.mean(paragraph_coverages),
                4,
            )
            if paragraph_coverages
            else None
        ),

        "average_cited_page_precision": (
            round(
                statistics.mean(page_precision),
                4,
            )
            if page_precision
            else None
        ),

        "average_cited_page_recall": (
            round(
                statistics.mean(page_recall),
                4,
            )
            if page_recall
            else None
        ),
    }


# ============================================================
# LATENCY METRICS
# ============================================================

def calculate_latency_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:

    successful_latencies = [
        row["latency_ms"]
        for row in rows
        if row["request_status"] == "ok"
        and row["latency_ms"] is not None
    ]

    return {
        "average_latency_ms": (
            round(
                statistics.mean(successful_latencies),
                2,
            )
            if successful_latencies
            else None
        ),

        "median_latency_ms": (
            round(
                statistics.median(successful_latencies),
                2,
            )
            if successful_latencies
            else None
        ),

        "first_request_latency_ms": (
            round(successful_latencies[0], 2)
            if successful_latencies
            else None
        ),
    }


# ============================================================
# RUN BENCHMARK
# ============================================================

def run_evaluation(
    dataset: dict[str, Any],
    queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the selected questions and produce an evaluation report."""

    query_results: list[dict[str, Any]] = []

    selected_queries = list(
        dataset["queries"] if queries is None else queries
    )

    if not selected_queries:
        raise ValueError(
            "No questions were selected for evaluation."
        )

    all_dataset_ids = [
        item["id"]
        for item in dataset["queries"]
    ]

    selected_ids = [
        item["id"]
        for item in selected_queries
    ]

    is_full_dataset = selected_ids == all_dataset_ids

    print("\n" + "=" * 75)
    print("RUNNING AEGISRAG RAG QUALITY EVALUATION")
    print("=" * 75)

    print(
        "\nNo extra Gemini warm-up request will be made. "
        "The first measured request may include initialization overhead."
    )

    for index, query_item in enumerate(
        selected_queries,
        start=1,
    ):

        print(
            f"\n[{index}/{len(selected_queries)}] "
            f"{query_item['id']}: {query_item['query']}"
        )

        result = evaluate_query(
            query_item=query_item,
            dataset=dataset,
        )

        query_results.append(result)

        if result["request_status"] == "error":
            print(f"REQUEST ERROR: {result['error']}")
            continue

        print(
            f"Expected answerable: {result['expected_answerable']}"
        )

        print(
            f"System answered: {result['observed_answered']}"
        )

        print(
            f"Citation IDs valid: {result['citation_ids_valid']}"
        )

        print(
            f"Retrieval method: {result['retrieval_method']}"
        )

        print(
            f"Latency: {result['latency_ms']:.2f} ms"
        )

    successful_count = sum(
        1
        for row in query_results
        if row["request_status"] == "ok"
    )

    failed_count = len(query_results) - successful_count

    if successful_count == 0:
        raise RuntimeError(
            "RAG evaluation aborted: zero API requests succeeded. "
            "No benchmark report was generated. Check that the "
            "AegisRAG server is running and accessible."
        )

    run_status = (
        "complete"
        if successful_count == len(selected_queries)
        else "partial"
    )

    answerability = calculate_answerability_metrics(
        query_results
    )

    citation_summary = calculate_citation_summary(
        query_results
    )

    latency_summary = calculate_latency_summary(
        query_results
    )

    return {
        "run_status": run_status,

        "evaluation_scope": (
            "full_dataset" if is_full_dataset else "selected_subset"
        ),

        "is_full_dataset": is_full_dataset,

        "dataset_query_count": len(dataset["queries"]),

        "selected_query_ids": selected_ids,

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

        "query_count": len(selected_queries),

        "successful_requests": successful_count,

        "failed_requests": failed_count,

        "answerability_metrics": answerability,

        "citation_metrics": citation_summary,

        "latency_metrics": latency_summary,

        "interpretation_notes": [
            (
                "A partial run contains failed API requests. Its "
                "metrics describe successful requests only and should "
                "not be treated as a complete run."
            ),
            (
                "A selected-subset run is a smoke test or targeted "
                "diagnostic, not a full-dataset benchmark, even when "
                "every selected request succeeds."
            ),
            (
                "Answerability metrics measure whether the system "
                "answered or abstained as expected; they do not measure "
                "factual answer correctness."
            ),
            (
                "Citation ID validity checks whether cited identifiers "
                "exist in the returned source list."
            ),
            (
                "Grouped citations such as [S1, S2, S3] are parsed using "
                "the same citation parser as the production RAG pipeline."
            ),
            (
                "Cited-page precision and recall use provisional "
                "page-level labels from the benchmark dataset."
            ),
            (
                "Page-level metrics do not establish that a cited "
                "passage semantically supports the associated claim."
            ),
            (
                "Manually review generated answers for factual "
                "correctness and citation entailment."
            ),
            (
                "Latency is end-to-end HTTP response time and may "
                "include model initialization overhead on the first request."
            ),
            (
                "The current benchmark has a small number of questions "
                "and is not sufficient by itself to establish "
                "production-level reliability."
            ),
        ],

        "query_results": query_results,
    }


# ============================================================
# SAVE JSON REPORT
# ============================================================

def save_json_report(
    report: dict[str, Any],
    output_path: Path = REPORT_JSON,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# SAVE CSV REPORT
# ============================================================

def save_csv_report(
    report: dict[str, Any],
    output_path: Path = REPORT_CSV,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "query_id",
        "query",
        "request_status",
        "expected_answerable",
        "observed_answered",
        "observed_abstained",
        "generation_used",
        "retrieval_method",
        "answer",
        "citation_ids",
        "allowed_source_ids",
        "citation_ids_valid",
        "citation_paragraph_coverage",
        "cited_pages",
        "relevant_pages",
        "citation_page_precision",
        "citation_page_recall",
        "latency_ms",
        "candidate_count",
        "retrieved_count",
        "error",
        "human_review_required",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in report["query_results"]:

            csv_row = dict(row)

            for field in (
                "citation_ids",
                "allowed_source_ids",
                "cited_pages",
                "relevant_pages",
            ):

                csv_row[field] = json.dumps(
                    csv_row.get(field),
                    ensure_ascii=False,
                )

            writer.writerow(
                {
                    field: csv_row.get(field)
                    for field in fieldnames
                }
            )


# ============================================================
# DISPLAY SUMMARY
# ============================================================

def display_summary(
    report: dict[str, Any],
) -> None:

    answerability = report["answerability_metrics"]
    citations = report["citation_metrics"]
    latency = report["latency_metrics"]

    print("\n" + "=" * 75)
    print("             AEGISRAG RAG QUALITY REPORT")
    print("=" * 75)

    print(
        f"\nRun status: {report['run_status'].upper()}"
    )

    print(
        f"Evaluation scope: {report['evaluation_scope']}"
    )

    print(
        f"Full dataset: {report['is_full_dataset']}"
    )

    print(
        f"Dataset questions: {report['dataset_query_count']}"
    )

    print(
        f"Selected questions: {report['query_count']}"
    )

    print(
        f"Successful requests: {report['successful_requests']}"
    )

    print(
        f"Failed requests: {report['failed_requests']}"
    )

    if not report["is_full_dataset"]:
        print(
            "\nNOTE: This is a selected-subset run. "
            "Do not compare it as a full-dataset benchmark."
        )

    if report["run_status"] == "partial":
        print(
            "\nWARNING: Some API requests failed. "
            "Metrics describe successful requests only."
        )

    print("\nANSWERABILITY")

    print(
        f"Answerability accuracy: "
        f"{answerability['answerability_accuracy']:.4f}"
    )

    print(
        f"Answerability precision: "
        f"{answerability['answerability_precision']:.4f}"
    )

    print(
        f"Answerability recall: "
        f"{answerability['answerability_recall']:.4f}"
    )

    print(
        f"Unsupported-question abstention rate: "
        f"{answerability['unsupported_question_abstention_rate']:.4f}"
    )

    print(
        f"Answerability F1: "
        f"{answerability['answerability_f1']:.4f}"
    )

    print("\nCITATION QUALITY")

    for key, value in citations.items():

        display_value = (
            f"{value:.4f}"
            if isinstance(value, float)
            else str(value)
        )

        print(f"{key}: {display_value}")

    print("\nLATENCY")

    for key, value in latency.items():

        display_value = (
            "N/A"
            if value is None
            else f"{value:.2f} ms"
        )

        print(f"{key}: {display_value}")

    print("\n" + "=" * 75)


# ============================================================
# MAIN
# ============================================================

def main(
    argv: Sequence[str] | None = None,
) -> None:

    parser = build_argument_parser()
    args = parser.parse_args(argv)

    print("\nAEGISRAG RAG EVALUATOR")
    print("=" * 75)

    dataset = load_dataset()

    print(
        f"Dataset: {dataset['dataset_name']}"
    )

    print(
        f"Questions in dataset: {len(dataset['queries'])}"
    )

    answerable_count = sum(
        item["expected_answerable"]
        for item in dataset["queries"]
    )

    unsupported_count = (
        len(dataset["queries"]) - answerable_count
    )

    print(
        f"Expected answerable: {answerable_count}"
    )

    print(
        f"Expected unsupported: {unsupported_count}"
    )

    try:
        selected_queries = select_queries(
            dataset_queries=dataset["queries"],
            limit=args.limit,
            query_ids=args.query_ids,
        )

    except ValueError as exc:
        parser.error(str(exc))

    if not selected_queries:
        parser.error(
            "No questions were selected for evaluation."
        )

    is_full_dataset = (
        [item["id"] for item in selected_queries]
        == [item["id"] for item in dataset["queries"]]
    )

    print(
        f"Selected questions: {len(selected_queries)}"
    )

    if not is_full_dataset:

        print(
            "Selected IDs: "
            + ", ".join(
                item["id"]
                for item in selected_queries
            )
        )

        print(
            "Evaluation mode: smoke test / targeted diagnostic"
        )

    else:

        print(
            "Evaluation mode: full dataset"
        )

    report = run_evaluation(
        dataset=dataset,
        queries=selected_queries,
    )

    # IMPORTANT:
    # Use the actual run status, not only the selection scope.
    # A full-dataset run with failed requests is partial and must
    # not overwrite the official full-dataset benchmark reports.
    json_path, csv_path = resolve_report_paths(
        is_full_dataset=is_full_dataset,
        run_status=report["run_status"],
        output_prefix=args.output_prefix,
    )

    display_summary(report)

    save_json_report(
        report,
        json_path,
    )

    save_csv_report(
        report,
        csv_path,
    )

    print("\nReports saved:")
    print(json_path)
    print(csv_path)
    print("\nRAG evaluation completed.")


if __name__ == "__main__":
    main()
