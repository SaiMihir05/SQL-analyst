"""Read-only database access + schema introspection for the LLM prompt."""

from __future__ import annotations

import datetime as dt
import decimal
from functools import cached_property
from typing import Any
from urllib.parse import quote

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine


def _readonly_url(url: str) -> str:
    """Open SQLite files in read-only mode so the agent can never modify them."""
    if url.startswith("sqlite:///") and "mode=ro" not in url:
        path = url.removeprefix("sqlite:///")
        if path in ("", ":memory:"):
            return url
        safe_path = quote(path.replace("\\", "/"), safe="/:")
        return f"sqlite:///file:{safe_path}?mode=ro&uri=true"
    return url


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _json_safe(value: Any) -> Any:
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (dt.date, dt.datetime, dt.time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    return value


class Database:
    """Thin wrapper around a SQLAlchemy engine with safety defaults."""

    def __init__(self, url: str, sample_rows: int = 3, timeout_ms: int = 15_000):
        self.url = url
        self.sample_rows = sample_rows
        self.timeout_ms = timeout_ms
        self.engine: Engine = create_engine(_readonly_url(url))

    @classmethod
    def from_engine(
        cls,
        engine: Engine,
        *,
        url: str = "sqlite:///:memory:",
        sample_rows: int = 3,
        timeout_ms: int = 5_000,
    ) -> Database:
        """Wrap an existing SQLAlchemy engine (e.g. an in-memory CSV database)."""
        db = cls.__new__(cls)
        db.url = url
        db.engine = engine
        db.sample_rows = sample_rows
        db.timeout_ms = timeout_ms
        return db

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name  # "sqlite", "postgresql", ...

    @cached_property
    def table_names(self) -> list[str]:
        return inspect(self.engine).get_table_names()

    @cached_property
    def table_metadata(self) -> dict[str, dict[str, Any]]:
        """Structured per-table metadata (columns, PKs, FKs, formatted DDL block)."""
        insp = inspect(self.engine)
        meta: dict[str, dict[str, Any]] = {}
        with self.engine.connect() as conn:
            for table in self.table_names:
                cols = insp.get_columns(table)
                pk = set(insp.get_pk_constraint(table).get("constrained_columns") or [])
                fk_rows = insp.get_foreign_keys(table)
                fks = {
                    fk["constrained_columns"][0]: f"{fk['referred_table']}.{fk['referred_columns'][0]}"
                    for fk in fk_rows
                    if fk.get("constrained_columns") and fk.get("referred_columns")
                }
                referred_tables = sorted({fk["referred_table"] for fk in fk_rows if fk.get("referred_table")})

                lines = []
                col_names: list[str] = []
                for c in cols:
                    col_names.append(c["name"])
                    tags = []
                    if c["name"] in pk:
                        tags.append("PK")
                    if c["name"] in fks:
                        tags.append(f"FK -> {fks[c['name']]}")
                    tag = f"  [{', '.join(tags)}]" if tags else ""
                    lines.append(f"  {c['name']} {c['type']}{tag}")

                quoted = _quote_ident(table)
                sample = conn.execute(
                    text(f"SELECT * FROM {quoted} LIMIT {int(self.sample_rows)}")
                ).fetchall()
                sample_vals = [tuple(_json_safe(v) for v in row) for row in sample]
                sample_txt = "\n".join(f"    {row}" for row in sample_vals)
                text_block = f"TABLE {table}\n" + "\n".join(lines) + f"\n  -- sample rows:\n{sample_txt}"

                meta[table] = {
                    "name": table,
                    "columns": col_names,
                    "primary_keys": sorted(pk),
                    "foreign_keys": fks,
                    "referred_tables": referred_tables,
                    "sample_rows": sample_vals,
                    "schema_text": text_block,
                }
        return meta

    def schema_for_tables(self, tables: list[str]) -> str:
        """Render the prompt schema block for a chosen subset of tables."""
        meta = self.table_metadata
        return "\n\n".join(meta[t]["schema_text"] for t in tables if t in meta)

    @cached_property
    def schema(self) -> str:
        """Compact schema description: columns, keys and a few sample rows per table.

        Sample rows matter a lot for accuracy: they show the model real value
        formats (e.g. how dates and statuses are stored).
        """
        return self.schema_for_tables(self.table_names)

    def run(self, sql: str, max_rows: int = 500) -> tuple[list[str], list[list[Any]]]:
        """Execute a (pre-validated) SELECT and return (columns, rows)."""
        with self.engine.connect() as conn:
            if self.dialect == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(self.timeout_ms)}"))
            elif self.dialect == "sqlite":
                conn.execute(text("PRAGMA query_only = ON"))
            try:
                result = conn.execute(text(sql))
                columns = list(result.keys())
                rows = [[_json_safe(v) for v in row] for row in result.fetchmany(max_rows)]
                conn.rollback()
            finally:
                if self.dialect == "sqlite":
                    # Restore so callers sharing an in-memory connection aren't affected.
                    conn.execute(text("PRAGMA query_only = OFF"))
        return columns, rows
