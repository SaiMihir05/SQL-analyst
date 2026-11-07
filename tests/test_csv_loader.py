"""Tests for the CSV loader module."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from app.csv_loader import _safe_table_name, csv_to_engine


def _make_csv(data: dict) -> bytes:
    df = pd.DataFrame(data)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def test_safe_table_name_basic():
    assert _safe_table_name("sales data.csv") == "sales_data"


def test_safe_table_name_strips_extension():
    assert _safe_table_name("my-report.csv") == "my_report"


def test_safe_table_name_numeric_prefix():
    name = _safe_table_name("2024_q1.csv")
    assert not name[0].isdigit(), "Table name must not start with a digit"


def test_csv_to_engine_basic():
    csv_bytes = _make_csv({"product": ["A", "B"], "revenue": [100, 200]})
    engine, table_name = csv_to_engine(csv_bytes, "sales.csv")

    assert table_name == "sales"
    from sqlalchemy import inspect, text
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).fetchone()
        assert result[0] == 2


def test_csv_to_engine_cleans_column_names():
    csv_bytes = _make_csv({"Product Name": ["A"], "Total Revenue ($)": [999]})
    engine, table_name = csv_to_engine(csv_bytes, "report.csv")

    from sqlalchemy import inspect
    cols = [c["name"] for c in inspect(engine).get_columns(table_name)]
    # Spaces and special chars should be replaced with underscores, lowercased
    for col in cols:
        assert " " not in col
        assert col == col.lower()


def test_csv_to_engine_queryable():
    csv_bytes = _make_csv({
        "city": ["Mumbai", "Delhi", "Bengaluru"],
        "users": [1000, 800, 600],
    })
    engine, table_name = csv_to_engine(csv_bytes, "cities.csv")

    from sqlalchemy import text
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT city, users FROM {table_name} ORDER BY users DESC LIMIT 1")
        ).fetchall()
    assert rows[0][0] == "Mumbai"
    assert rows[0][1] == 1000
