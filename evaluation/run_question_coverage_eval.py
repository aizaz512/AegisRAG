r"""Run a focused live Graph RAG evaluation for selected question IDs.

This wrapper reuses evaluation/evaluate_graph_rag.py for dataset validation,
HTTP requests, metrics, and CSV/JSON serialization. It does not modify the
existing evaluator or overwrite the full benchmark reports.

Run from the project root:
    python .\evaluation\run_question_coverage_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# This file must live at D:\AegisRAG\evaluation\run_question_coverage_eval.py.
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_DIR = SCRIPT_PATH.parent.parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"
EVALUATOR_FILE = EVALUATION_DIR / "evaluate_graph_rag.py"
DATASET_FILE = EVALUATION_DIR / "rag_eval.json"
REPORT_JSON = EVALUATION_DIR / "question_coverage_report.json"
REPORT_CSV = EVALUATION_DIR / "question_coverage_report.csv"

TARGET_QUERY_IDS = ("Q028", "Q030", "Q031", "Q034")


def _load_graph_evaluator():
    """Import the evaluator from this project's evaluation directory."""
    if not EVALUATOR_FILE.is_file():
        raise FileNotFoundError(f"Graph RAG evaluator not found: {EVALUATOR_FILE}")
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(f"Graph RAG dataset not found: {DATASET_FILE}")

    # The evaluator imports application modules from the project root.
    for path in (str(PROJECT_DIR), str(EVALUATION_DIR)):
        if path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, str(PROJECT_DIR))
    sys.path.insert(0, str(EVALUATION_DIR))

    import evaluate_graph_rag as graph_evaluator  # noqa: E402

    imported_path = Path(graph_evaluator.__file__).resolve()
    if imported_path != EVALUATOR_FILE.resolve():
        raise RuntimeError(
            "Imported the wrong Graph RAG evaluator. "
            f"Expected {EVALUATOR_FILE}, got {imported_path}"
        )

    # Explicitly override all file paths before load_dataset(). This prevents
    # the D:\evaluation\rag_eval.json path error seen in the earlier run.
    graph_evaluator.PROJECT_DIR = PROJECT_DIR
    graph_evaluator.DATASET_FILE = DATASET_FILE
    graph_evaluator.REPORT_JSON = REPORT_JSON
    graph_evaluator.REPORT_CSV = REPORT_CSV
    return graph_evaluator


def select_queries(dataset: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Return a shallow dataset copy containing only the exact target IDs."""
    all_queries = dataset.get("queries")
    if not isinstance(all_queries, list):
        raise ValueError("Dataset does not contain a valid queries list.")

    query_by_id: dict[str, dict[str, Any]] = {}
    for item in all_queries:
        if not isinstance(item, dict):
            continue
        query_id = item.get("id")
        if isinstance(query_id, str):
            if query_id in query_by_id:
                raise ValueError(f"Duplicate query ID in dataset: {query_id}")
            query_by_id[query_id] = item

    missing = [query_id for query_id in TARGET_QUERY_IDS if query_id not in query_by_id]
    if missing:
        raise ValueError(
            "Required target question IDs were not found in the dataset: "
            + ", ".join(missing)
        )

    selected_dataset = dict(dataset)
    selected_dataset["queries"] = [query_by_id[query_id] for query_id in TARGET_QUERY_IDS]
    return selected_dataset, len(all_queries)


def main() -> int:
    print("AEGISRAG TARGETED QUESTION-COVERAGE EVALUATION")
    print("=" * 72)
    print(f"Project root: {PROJECT_DIR}")
    print(f"Evaluator:    {EVALUATOR_FILE}")
    print(f"Dataset:      {DATASET_FILE}")

    graph_evaluator = _load_graph_evaluator()
    dataset = graph_evaluator.load_dataset()
    selected_dataset, original_query_count = select_queries(dataset)

    print(f"Dataset: {dataset['dataset_name']} v{dataset['version']}")
    print(f"Original dataset questions: {original_query_count}")
    print("Selected question IDs: " + ", ".join(TARGET_QUERY_IDS))
    print(f"Output JSON: {REPORT_JSON}")
    print(f"Output CSV:  {REPORT_CSV}")
    print("\nThis run makes four live Graph RAG API requests and may incur model/API usage.")

    # The selected dataset contains exactly four questions. limit=0 means run
    # every question in that selected dataset, not the original full dataset.
    report = graph_evaluator.run_evaluation(selected_dataset, limit=0)
    report["evaluation_scope"] = "targeted_query_ids"
    report["dataset_query_count"] = original_query_count
    report["selected_query_ids"] = list(TARGET_QUERY_IDS)
    report["selection_method"] = "Exact query ID match; original dataset order is not used."

    graph_evaluator.display_summary(report)
    graph_evaluator.save_reports(report)

    print("\nTargeted evaluation completed.")
    print(f"JSON report: {REPORT_JSON}")
    print(f"CSV report:  {REPORT_CSV}")
    print("Existing full benchmark reports were not targeted by this runner.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user; no completion is claimed.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nTARGETED EVALUATION FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
