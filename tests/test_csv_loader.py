"""Tests for the CSV loader module."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from sqlalchemy import inspect, text

from app.csv_loader import _safe_table_name, csv_to_engine, load_csv_database
from app.graph import build_graph, initial_state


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


def test_safe_table_name_empty_or_punctuation():
    assert _safe_table_name(".csv") == "uploaded_data"
    assert _safe_table_name("---.csv") == "uploaded_data"
    assert _safe_table_name("") == "uploaded_data"


def test_csv_to_engine_basic():
    csv_bytes = _make_csv({"product": ["A", "B"], "revenue": [100, 200]})
    engine, table_name = csv_to_engine(csv_bytes, "sales.csv")

    assert table_name == "sales"
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).fetchone()
        assert result[0] == 2


def test_csv_to_engine_cleans_and_deduplicates_column_names():
    csv_bytes = _make_csv({"Product Name": ["A"], "Total Revenue ($)": [999], "product-name": ["B"]})
    engine, table_name = csv_to_engine(csv_bytes, "report.csv")

    cols = [c["name"] for c in inspect(engine).get_columns(table_name)]
    assert cols == ["product_name", "total_revenue", "product_name_2"]


def test_csv_to_engine_queryable_across_multiple_connections():
    csv_bytes = _make_csv({
        "city": ["Mumbai", "Delhi", "Bengaluru"],
        "users": [1000, 800, 600],
    })
    engine, table_name = csv_to_engine(csv_bytes, "cities.csv")

    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT city, users FROM {table_name} ORDER BY users DESC LIMIT 1")
        ).fetchall()
    assert rows[0] == ("Mumbai", 1000)

    # Confirm StaticPool keeps the same in-memory DB alive on subsequent connections
    with engine.connect() as conn:
        count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar_one()
    assert count == 3


def test_csv_handles_utf8_bom():
    raw = "\ufeffcity,sales\nMumbai,42\nPune,18\n".encode("utf-8")
    db, table_name = load_csv_database(raw, "bom_sales.csv")
    assert table_name == "bom_sales"
    cols, rows = db.run("SELECT city, sales FROM bom_sales ORDER BY sales DESC")
    assert cols == ["city", "sales"]
    assert rows[0] == ["Mumbai", 42]


def test_csv_handles_latin1():
    raw = "city,note\nMünchen,café\n".encode("latin-1")
    db, table_name = load_csv_database(raw, "eu.csv")
    _, rows = db.run(f"SELECT city, note FROM {table_name}")
    assert rows == [["München", "café"]]


def test_csv_empty_raises_value_error():
    with pytest.raises(ValueError, match="empty"):
        csv_to_engine(b"", "empty.csv")
    with pytest.raises(ValueError, match="empty"):
        csv_to_engine(b"   \n", "whitespace.csv")


def test_load_csv_database_works_with_graph():
    csv_bytes = _make_csv({"region": ["West", "South"], "revenue": [500, 750]})
    db, table_name = load_csv_database(csv_bytes, "regional_sales.csv")
    assert table_name == "regional_sales"
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT region, revenue FROM regional_sales ORDER BY revenue DESC LIMIT 1\n```",
        "South leads with 750 in revenue.",
    ])
    agent = build_graph(llm, db)
    state = agent.invoke(initial_state("Which region has the highest revenue?"))
    assert state["rows"] == [["South", 750]]
    assert state["attempts"] == 1
