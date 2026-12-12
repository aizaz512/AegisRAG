
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

EVALUATION_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = EVALUATION_DIR / "graph_rag_report.json"

PROGRESS_FILE = (
    EVALUATION_DIR / "graph_rag_human_review_progress.json"
)

FINAL_REPORT_FILE = (
    EVALUATION_DIR / "graph_rag_human_review_report.json"
)

SCORE_FIELDS = {
    "factual_correctness": "human_factual_correctness_0_to_2",
    "completeness": "human_completeness_0_to_2",
    "citation_entailment": "human_citation_entailment_0_to_2",
}


# ============================================================
# TIME AND JSON HELPERS
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {path}"
        )

    return data


def save_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(path)


# ============================================================
# DATASET SELECTION
# ============================================================

def get_review_questions(
    report: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Select successful, generated answers for questions
    that the benchmark expects to be answerable.
    """

    rows = report.get("query_results")

    if not isinstance(rows, list):
        raise ValueError(
            "Benchmark report has no valid query_results list."
        )

    selected = []

    for row in rows:

        if not isinstance(row, dict):
            continue

        if row.get("expected_answerable") is not True:
            continue

        if row.get("request_status") != "ok":
            continue

        if row.get("observed_answered") is not True:
            continue

        answer = row.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            continue

        selected.append(row)

    return selected


# ============================================================
# REVIEW PROGRESS
# ============================================================

def create_progress(
    report: dict[str, Any],
    input_name: str,
) -> dict[str, Any]:

    return {
        "schema_version": 1,
        "benchmark_run_id": report.get("run_id"),
        "dataset_name": report.get("dataset_name"),
        "source_report": input_name,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "reviews": {},
    }


def load_or_create_progress(
    report: dict[str, Any],
    input_name: str,
) -> dict[str, Any]:

    run_id = report.get("run_id")

    if not PROGRESS_FILE.exists():

        return create_progress(
            report,
            input_name,
        )

    progress = load_json(PROGRESS_FILE)

    saved_run_id = progress.get(
        "benchmark_run_id"
    )

    if saved_run_id != run_id:

        raise RuntimeError(
            "The saved human-review progress belongs to a "
            "different benchmark run.\n"
            f"Saved run ID: {saved_run_id}\n"
            f"Current run ID: {run_id}\n"
            "Preserve or rename the old progress file before "
            "reviewing a different benchmark."
        )

    if not isinstance(progress.get("reviews"), dict):
        raise ValueError(
            "The saved review progress has an invalid reviews field."
        )

    return progress


# ============================================================
# SCORING RUBRIC
# ============================================================

def print_scoring_rubric() -> None:

    print(
        """
SCORING RUBRIC
==============

1. FACTUAL CORRECTNESS

   0 = Incorrect, materially misleading, or contains unsupported facts.
   1 = Mostly correct, but contains a minor factual error or ambiguity.
   2 = Factually correct according to the uploaded document.

2. ANSWER COMPLETENESS

   0 = Misses most of the requested information.
   1 = Covers some requested facts but omits important information.
   2 = Covers all material expected facts and answers the question.

3. CITATION ENTAILMENT

   0 = Citations do not support important claims, or are incorrect.
   1 = Most claims are supported, but some citations are weak or incomplete.
   2 = Every material factual claim is adequately supported by its
       cited source passage.

IMPORTANT:
- Open the original PDF and inspect the cited page numbers.
- Do not award a score of 2 merely because [S1] or [S2] exists.
- Check whether the actual cited passage supports the claim.
- Use the expected facts as a checklist, not as a replacement
  for checking the source document.
"""
    )


# ============================================================
# DISPLAY HELPERS
# ============================================================

def display_question(
    index: int,
    total: int,
    row: dict[str, Any],
) -> None:

    print("\n" + "=" * 90)
    print(
        f"QUESTION {index}/{total} — {row.get('query_id')}"
    )
    print("=" * 90)

    print("\nQUESTION:")
    print(row.get("query", ""))

    expected_facts = row.get("expected_facts") or []

    print("\nEXPECTED FACTS:")

    if expected_facts:

        for fact_index, fact in enumerate(
            expected_facts,
            start=1,
        ):
            print(f"  {fact_index}. {fact}")

    else:
        print("  No expected facts supplied in the benchmark.")

    print("\nGENERATED ANSWER:")
    print(row.get("answer", ""))

    print("\nCITED SOURCES:")

    sources = row.get("sources") or []

    if sources:

        for source in sources:

            source_id = source.get(
                "source_id",
                "?",
            )

            source_name = source.get(
                "source",
                "Unknown document",
            )

            page = source.get(
                "page",
                "Unknown",
            )

            chunk_index = source.get(
                "chunk_index",
                "Unknown",
            )

            print(
                f"  [{source_id}] {source_name} | "
                f"Page {page} | Chunk {chunk_index}"
            )

    else:
        print("  No source metadata was recorded.")

    print(
        "\nRETRIEVED PAGES:",
        row.get("retrieved_unique_pages", []),
    )

    print(
        "CITED PAGES:",
        row.get("cited_pages", []),
    )

    print(
        "\nOpen the original PDF and inspect the cited pages "
        "before assigning scores."
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

class StopReview(Exception):
    """Raised when the reviewer requests a safe exit."""


class SkipQuestion(Exception):
    """Raised when the reviewer wants to skip a question."""


def ask_score(
    metric_name: str,
    description: str,
) -> int:

    print(f"\n{metric_name}: {description}")

    while True:

        value = input(
            "Enter 0, 1, 2, or q to save and quit: "
        ).strip().lower()

        if value == "q":
            raise StopReview

        if value in {"0", "1", "2"}:
            return int(value)

        print("Invalid input. Enter 0, 1, 2, or q.")


def ask_notes() -> str:

    while True:

        value = input(
            "\nReview notes (Enter for none, q to quit): "
        ).strip()

        if value.casefold() == "q":
            raise StopReview

        return value


# ============================================================
# COLLECT ONE REVIEW
# ============================================================

def collect_review(
    row: dict[str, Any],
) -> dict[str, Any]:

    print_scoring_rubric()

    factual_score = ask_score(
        "FACTUAL CORRECTNESS",
        "Does the answer accurately reflect the source document?",
    )

    completeness_score = ask_score(
        "ANSWER COMPLETENESS",
        "Does the answer cover all material expected facts?",
    )

    citation_score = ask_score(
        "CITATION ENTAILMENT",
        "Do the cited document passages actually support the claims?",
    )

    notes = ask_notes()

    return {
        "query_id": row["query_id"],
        "query": row["query"],
        "reviewed_at": utc_now(),
        "human_factual_correctness_0_to_2": factual_score,
        "human_completeness_0_to_2": completeness_score,
        "human_citation_entailment_0_to_2": citation_score,
        "human_review_notes": notes,
    }


# ============================================================
# REVIEW SUMMARY
# ============================================================

def calculate_summary(
    reviews: dict[str, Any],
    total_questions: int,
) -> dict[str, Any]:

    metric_results = {}

    field_names = [
        "human_factual_correctness_0_to_2",
        "human_completeness_0_to_2",
        "human_citation_entailment_0_to_2",
    ]

    for field in field_names:

        scores = [
            review.get(field)
            for review in reviews.values()
            if isinstance(review, dict)
            and isinstance(review.get(field), int)
            and review.get(field) in (0, 1, 2)
        ]

        if scores:

            metric_results[field] = {
                "reviewed_count": len(scores),
                "average_score": round(
                    sum(scores) / len(scores),
                    3,
                ),
                "average_percentage": round(
                    sum(scores) / (2 * len(scores)) * 100,
                    2,
                ),
                "score_0_count": scores.count(0),
                "score_1_count": scores.count(1),
                "score_2_count": scores.count(2),
            }

        else:

            metric_results[field] = {
                "reviewed_count": 0,
                "average_score": None,
                "average_percentage": None,
                "score_0_count": 0,
                "score_1_count": 0,
                "score_2_count": 0,
            }

    reviewed_count = len(reviews)

    return {
        "total_questions": total_questions,
        "reviewed_questions": reviewed_count,
        "pending_questions": max(
            0,
            total_questions - reviewed_count,
        ),
        "review_completion_percentage": round(
            reviewed_count / total_questions * 100,
            2,
        ) if total_questions else 0.0,
        "metrics": metric_results,
    }


# ============================================================
# SAVE PROGRESS AND REPORT
# ============================================================

def save_review_outputs(
    report: dict[str, Any],
    progress: dict[str, Any],
    questions: list[dict[str, Any]],
) -> None:

    progress["updated_at"] = utc_now()

    review_ids = set(
        progress["reviews"].keys()
    )

    pending_ids = [
        row["query_id"]
        for row in questions
        if row["query_id"] not in review_ids
    ]

    output_report = {
        "schema_version": 1,
        "benchmark_run_id": report.get("run_id"),
        "dataset_name": report.get("dataset_name"),
        "source_benchmark_report": DEFAULT_INPUT.name,
        "generated_at": utc_now(),
        "summary": calculate_summary(
            reviews=progress["reviews"],
            total_questions=len(questions),
        ),
        "pending_question_ids": pending_ids,
        "reviews": [
            progress["reviews"][row["query_id"]]
            for row in questions
            if row["query_id"] in progress["reviews"]
        ],
    }

    save_json(
        PROGRESS_FILE,
        progress,
    )

    save_json(
        FINAL_REPORT_FILE,
        output_report,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Human evaluation of AegisRAG generated answers."
        )
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_INPUT,
        help="Benchmark JSON report to review.",
    )

    args = parser.parse_args()

    print("=" * 90)
    print("AEGISRAG — HUMAN ANSWER QUALITY EVALUATION")
    print("=" * 90)

    report = load_json(
        args.report
    )

    questions = get_review_questions(
        report
    )

    if not questions:
        raise RuntimeError(
            "No successful answerable responses found in the report."
        )

    progress = load_or_create_progress(
        report=report,
        input_name=args.report.name,
    )

    # Remove saved reviews for IDs not present in this dataset.
    valid_ids = {
        row["query_id"]
        for row in questions
    }

    progress["reviews"] = {
        query_id: review
        for query_id, review in progress["reviews"].items()
        if query_id in valid_ids
    }

    print("\nDataset:", report.get("dataset_name"))
    print("Benchmark run:", report.get("run_id"))
    print("Questions available for human review:", len(questions))
    print("Already reviewed:", len(progress["reviews"]))
    print(
        "Remaining:",
        len(questions) - len(progress["reviews"]),
    )

    print("\nOriginal benchmark remains unchanged.")
    print("Progress file:", PROGRESS_FILE)
    print("Report file:", FINAL_REPORT_FILE)

    save_review_outputs(
        report,
        progress,
        questions,
    )

    try:

        for index, row in enumerate(
            questions,
            start=1,
        ):

            query_id = row["query_id"]

            existing_review = progress["reviews"].get(
                query_id
            )

            if existing_review:

                print("\n" + "-" * 70)
                print(
                    f"{query_id} already has a saved review."
                )

                print(
                    "Scores:",
                    existing_review[
                        "human_factual_correctness_0_to_2"
                    ],
                    existing_review[
                        "human_completeness_0_to_2"
                    ],
                    existing_review[
                        "human_citation_entailment_0_to_2"
                    ],
                )

                action = input(
                    "Keep saved review [k], revise [r], quit [q]? "
                ).strip().lower()

                if action == "q":
                    raise StopReview

                if action != "r":
                    continue

            display_question(
                index,
                len(questions),
                row,
            )

            try:

                review = collect_review(
                    row
                )

                progress["reviews"][query_id] = review

                save_review_outputs(
                    report,
                    progress,
                    questions,
                )

                print(
                    f"\nSaved review for {query_id}."
                )

            except SkipQuestion:
                print("Question skipped.")

    except StopReview:

        print(
            "\nReview stopped safely. All completed reviews were saved."
        )

    except KeyboardInterrupt:

        print(
            "\nKeyboard interrupt received. Saving completed reviews."
        )

    finally:

        save_review_outputs(
            report,
            progress,
            questions,
        )

    summary = calculate_summary(
        progress["reviews"],
        len(questions),
    )

    print("\n" + "=" * 90)
    print("HUMAN EVALUATION PROGRESS")
    print("=" * 90)

    print(
        f"Reviewed: {summary['reviewed_questions']}"
        f" / {summary['total_questions']}"
    )

    print(
        "Completion:",
        f"{summary['review_completion_percentage']}%",
    )

    print(
        "Pending:",
        summary["pending_questions"],
    )

    for field, values in summary["metrics"].items():

        print(f"\n{field}:")

        print(
            "  Average:",
            values["average_score"],
            "/ 2",
        )

        print(
            "  Percentage:",
            values["average_percentage"],
            "%",
        )

        print(
            "  Score distribution:",
            {
                "0": values["score_0_count"],
                "1": values["score_1_count"],
                "2": values["score_2_count"],
            },
        )

    print("\nSaved progress:")
    print(PROGRESS_FILE)

    print("\nHuman evaluation report:")
    print(FINAL_REPORT_FILE)

    print("\nHuman evaluation session completed.")


if __name__ == "__main__":
    main()
