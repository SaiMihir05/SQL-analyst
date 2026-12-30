"""Tests for read-only database access and schema introspection."""

from __future__ import annotations

import datetime as dt
import decimal
import sqlite3

import pytest
from sqlalchemy.exc import OperationalError

from app.db import Database, _json_safe, _readonly_url


def test_readonly_url_for_file_paths():
    assert _readonly_url("sqlite:///data/shop.db") == "sqlite:///file:data/shop.db?mode=ro&uri=true"
    assert _readonly_url("sqlite:///my folder/shop.db") == "sqlite:///file:my%20folder/shop.db?mode=ro&uri=true"
    already = "sqlite:///file:data/shop.db?mode=ro&uri=true"
    assert _readonly_url(already) == already


def test_readonly_url_skips_memory_and_postgres():
    assert _readonly_url("sqlite:///:memory:") == "sqlite:///:memory:"
    pg = "postgresql+psycopg://user:pass@localhost:5432/mydb"
    assert _readonly_url(pg) == pg


def test_json_safe_conversions():
    assert _json_safe(decimal.Decimal("12.34")) == 12.34
    assert _json_safe(dt.date(2026, 1, 15)) == "2026-01-15"
    assert _json_safe(b"\x0a\x0b") == "0a0b"
    assert _json_safe("ok") == "ok"


def test_schema_contains_keys_and_sample_rows(db):
    assert "TABLE customers" in db.schema
    assert "PK" in db.schema
    assert "FK -> customers.customer_id" in db.schema
    assert "-- sample rows:" in db.schema


def test_schema_for_tables_subsets(db):
    subset = db.schema_for_tables(["customers", "products"])
    assert "TABLE customers" in subset
    assert "TABLE products" in subset
    assert "TABLE orders" not in subset


def test_db_run_blocks_writes_on_sqlite_file(db):
    with pytest.raises(OperationalError):
        db.run("DELETE FROM customers")


def test_db_run_blocks_writes_via_query_only_pragma(tmp_path):
    path = tmp_path / "writable.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO items VALUES (1, 'widget')")
    con.commit()
    con.close()

    # Even if an engine were created without mode=ro, PRAGMA query_only blocks writes.
    from sqlalchemy import create_engine

    db = Database.from_engine(create_engine(f"sqlite:///{path}"), url=f"sqlite:///{path}")
    with pytest.raises(OperationalError):
        db.run("DELETE FROM items")
    _, rows = db.run("SELECT COUNT(*) FROM items")
    assert rows == [[1]]
