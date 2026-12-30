"""Offline tests for the eval suite (no API key needed)."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import check_gold_queries, format_markdown_row, results_match

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "evals" / "questions.json"


def test_results_match_handles_order_aliases_rounding_and_extra_cols():
    gold = (["city", "revenue"], [["Mumbai", 100.123], ["Pune", 50.0]])
    pred = (["total_rev", "city_name", "rank"], [[50, "Pune", 2], [100.124, "Mumbai", 1]])
    assert results_match(gold, pred)


def test_results_match_rejects_wrong_row_count_or_values():
    gold = (["n"], [[10]])
    assert not results_match(gold, (["n"], [[10], [20]]))
    assert not results_match(gold, (["n"], [[11]]))


def test_all_gold_sql_queries_valid_and_non_empty(db):
    cases = json.loads(QUESTIONS_PATH.read_text())
    assert len(cases) >= 20
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate eval question IDs found"

    failures = check_gold_queries(cases, db)
    assert failures == [], f"Invalid gold SQL queries: {failures}"


def test_format_markdown_row():
    row = format_markdown_row("google_genai:gemini-2.5-flash", [
        {"difficulty": "easy", "correct": True},
        {"difficulty": "medium", "correct": True},
        {"difficulty": "hard", "correct": False},
        {"difficulty": "refusal", "correct": True},
    ])
    assert "`google_genai:gemini-2.5-flash`" in row
    assert "**3/4 (75.0%)**" in row
