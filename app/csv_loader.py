"""CSV upload: load a user-uploaded CSV into an in-memory SQLite database.

This creates a temporary SQLite engine from the CSV data so the agent
can query any file the user uploads — no schema configuration needed.
The table is always named after the CSV filename (spaces replaced with _).
"""

from __future__ import annotations

import io
import re
import sqlite3
from typing import TYPE_CHECKING

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

if TYPE_CHECKING:
    from app.db import Database


def _safe_identifier(raw: str, fallback: str) -> str:
    """Convert arbitrary text into a safe, lowercase SQL identifier."""
    name = re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_").lower()
    name = re.sub(r"_+", "_", name)
    if not name:
        return fallback
    if name[0].isdigit():
        name = f"t_{name}"
    return name


def _safe_table_name(filename: str) -> str:
    """Turn a filename into a safe SQL table name."""
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    return _safe_identifier(stem, fallback="uploaded_data")


def _clean_columns(columns: list[object]) -> list[str]:
    """Normalize CSV column names and ensure they are non-empty and unique."""
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, col in enumerate(columns, start=1):
        base = _safe_identifier(str(col), fallback=f"col_{idx}")
        count = seen.get(base, 0)
        seen[base] = count + 1
        cleaned.append(base if count == 0 else f"{base}_{count + 1}")
    return cleaned


def _read_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    """Decode and parse CSV bytes, handling UTF-8 BOM and latin-1 fallbacks."""
    if not csv_bytes or not csv_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(csv_bytes), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Could not decode CSV file as UTF-8 or Latin-1.")
    if df.empty and len(df.columns) == 0:
        raise ValueError("Uploaded CSV file contains no columns.")
    return df


def csv_to_engine(csv_bytes: bytes, filename: str) -> tuple[Engine, str]:
    """Load CSV bytes into an in-memory SQLite database.

    Returns:
        engine: SQLAlchemy engine pointing at the shared in-memory DB
        table_name: the SQL table name the data was loaded into
    """
    df = _read_csv_bytes(csv_bytes)
    df.columns = _clean_columns(list(df.columns))

    table_name = _safe_table_name(filename)

    # Use StaticPool so all queries share the single in-memory SQLite connection
    # safely across Streamlit reruns instead of creating/dropping empty DBs.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql(table_name, conn, index=False, if_exists="replace")

    engine = create_engine("sqlite://", creator=lambda: conn, poolclass=StaticPool)
    return engine, table_name


def load_csv_database(
    csv_bytes: bytes,
    filename: str,
    *,
    sample_rows: int = 3,
    timeout_ms: int = 5_000,
) -> tuple[Database, str]:
    """Load CSV bytes into a read-only-queried Database wrapper."""
    from app.db import Database

    engine, table_name = csv_to_engine(csv_bytes, filename)
    return Database.from_engine(engine, url="sqlite:///:memory:", sample_rows=sample_rows, timeout_ms=timeout_ms), (
        table_name
    )

