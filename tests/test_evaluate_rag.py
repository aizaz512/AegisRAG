
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from evaluation.evaluate_rag import (
    build_argument_parser,
    positive_integer,
    resolve_report_paths,
    select_queries,
)


@pytest.fixture
def sample_queries() -> list[dict]:
    return [
        {
            "id": "Q001",
            "query": "First question",
        },
        {
            "id": "Q002",
            "query": "Second question",
        },
        {
            "id": "Q006",
            "query": "Sixth question",
        },
    ]


# ============================================================
# QUERY SELECTION TESTS
# ============================================================

def test_limit_selects_only_first_n_questions(
    sample_queries: list[dict],
):
    selected = select_queries(
        sample_queries,
        limit=1,
    )

    assert [item["id"] for item in selected] == ["Q001"]
    assert len(sample_queries) == 3


def test_query_id_selects_requested_question(
    sample_queries: list[dict],
):
    selected = select_queries(
        sample_queries,
        query_ids=["Q006"],
    )

    assert [item["id"] for item in selected] == ["Q006"]


def test_multiple_query_ids_preserve_dataset_order(
    sample_queries: list[dict],
):
    selected = select_queries(
        sample_queries,
        query_ids=["Q006", "Q001"],
    )

    assert [item["id"] for item in selected] == [
        "Q001",
        "Q006",
    ]


def test_unknown_query_id_is_rejected(
    sample_queries: list[dict],
):
    with pytest.raises(
        ValueError,
        match="Unknown query ID",
    ):
        select_queries(
            sample_queries,
            query_ids=["Q999"],
        )


def test_duplicate_query_ids_are_rejected(
    sample_queries: list[dict],
):
    with pytest.raises(
        ValueError,
        match="Duplicate query IDs",
    ):
        select_queries(
            sample_queries,
            query_ids=["Q001", "Q001"],
        )


def test_invalid_limit_is_rejected(
    sample_queries: list[dict],
):
    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        select_queries(
            sample_queries,
            limit=0,
        )


# ============================================================
# CLI TESTS
# ============================================================

def test_cli_parses_limit_and_query_id():

    parser = build_argument_parser()

    limit_args = parser.parse_args(
        ["--limit", "1"]
    )

    assert limit_args.limit == 1
    assert limit_args.query_ids is None

    query_args = parser.parse_args(
        ["--query-id", "Q006"]
    )

    assert query_args.query_ids == ["Q006"]
    assert query_args.limit is None


def test_cli_rejects_zero_limit():

    with pytest.raises(SystemExit):
        build_argument_parser().parse_args(
            ["--limit", "0"]
        )


def test_positive_integer_parser():

    assert positive_integer("3") == 3

    with pytest.raises(
        argparse.ArgumentTypeError
    ):
        positive_integer("0")


# ============================================================
# REPORT PATH TESTS
# ============================================================

def test_subset_reports_use_smoke_filenames():

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=False,
        run_status="complete",
    )

    assert json_path.name == "rag_smoke_report.json"
    assert csv_path.name == "rag_smoke_report.csv"


def test_full_reports_keep_existing_filenames():

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=True,
        run_status="complete",
    )

    assert json_path.name == "rag_report.json"
    assert csv_path.name == "rag_report.csv"


def test_partial_full_dataset_run_uses_smoke_filenames():

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=True,
        run_status="partial",
    )

    assert json_path.name == "rag_smoke_report.json"
    assert csv_path.name == "rag_smoke_report.csv"


def test_partial_subset_run_uses_smoke_filenames():

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=False,
        run_status="partial",
    )

    assert json_path.name == "rag_smoke_report.json"
    assert csv_path.name == "rag_smoke_report.csv"


def test_invalid_run_status_is_rejected():

    with pytest.raises(
        ValueError,
        match="run_status",
    ):
        resolve_report_paths(
            is_full_dataset=True,
            run_status="failed",
        )


def test_custom_output_prefix_resolves_both_formats(
    tmp_path: Path,
):

    prefix = tmp_path / "q006_result.csv"

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=False,
        run_status="complete",
        output_prefix=prefix,
    )

    assert json_path == tmp_path / "q006_result.json"
    assert csv_path == tmp_path / "q006_result.csv"


def test_custom_output_prefix_without_extension(
    tmp_path: Path,
):

    prefix = tmp_path / "custom_report"

    json_path, csv_path = resolve_report_paths(
        is_full_dataset=True,
        run_status="partial",
        output_prefix=prefix,
    )

    assert json_path == tmp_path / "custom_report.json"
    assert csv_path == tmp_path / "custom_report.csv"
