"""CSV upload: load a user-uploaded CSV into an in-memory SQLite database.

This creates a temporary SQLite engine from the CSV data so the agent
can query any file the user uploads — no schema configuration needed.
The table is always named after the CSV filename (spaces replaced with _).
"""

from __future__ import annotations

import io
import re
import sqlite3

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


def _safe_table_name(filename: str) -> str:
    """Turn a filename into a safe SQL table name."""
    name = filename.rsplit(".", 1)[0]          # strip extension
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if name[0].isdigit():
        name = "t_" + name
    return name.lower()


def csv_to_engine(csv_bytes: bytes, filename: str) -> tuple[Engine, str]:
    """Load CSV bytes into an in-memory SQLite database.

    Returns:
        engine: SQLAlchemy engine pointing at the in-memory DB
        table_name: the SQL table name the data was loaded into

    Example::

        engine, table = csv_to_engine(uploaded_file.getvalue(), uploaded_file.name)
        db = Database.__new__(Database)
        db.url = "sqlite://"
        db.engine = engine
        db.sample_rows = 3
        db.timeout_ms = 5_000
    """
    df = pd.read_csv(io.BytesIO(csv_bytes))

    # Clean column names: lowercase, spaces → underscores
    df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", c).lower().strip("_") for c in df.columns]

    table_name = _safe_table_name(filename)

    # Use an in-memory SQLite database backed by a connection
    # (create_engine("sqlite://") gives each connect() a fresh DB;
    #  we use the creator pattern to share one connection)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql(table_name, conn, index=False, if_exists="replace")

    engine = create_engine("sqlite://", creator=lambda: conn)
    return engine, table_name

