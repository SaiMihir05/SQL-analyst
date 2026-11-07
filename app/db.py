"""Read-only database access + schema introspection for the LLM prompt."""

from __future__ import annotations

import datetime as dt
import decimal
from functools import cached_property
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine


def _readonly_url(url: str) -> str:
    """Open SQLite files in read-only mode so the agent can never modify them."""
    if url.startswith("sqlite:///") and "mode=ro" not in url:
        path = url.removeprefix("sqlite:///")
        return f"sqlite:///file:{path}?mode=ro&uri=true"
    return url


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

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name  # "sqlite", "postgresql", ...

    @cached_property
    def table_names(self) -> list[str]:
        return inspect(self.engine).get_table_names()

    @cached_property
    def schema(self) -> str:
        """Compact schema description: columns, keys and a few sample rows per table.

        Sample rows matter a lot for accuracy: they show the model real value
        formats (e.g. how dates and statuses are stored).
        """
        insp = inspect(self.engine)
        parts: list[str] = []
        with self.engine.connect() as conn:
            for table in self.table_names:
                cols = insp.get_columns(table)
                pk = set(insp.get_pk_constraint(table).get("constrained_columns") or [])
                fks = {
                    fk["constrained_columns"][0]: f'{fk["referred_table"]}.{fk["referred_columns"][0]}'
                    for fk in insp.get_foreign_keys(table)
                    if fk.get("constrained_columns")
                }
                lines = []
                for c in cols:
                    tags = []
                    if c["name"] in pk:
                        tags.append("PK")
                    if c["name"] in fks:
                        tags.append(f"FK -> {fks[c['name']]}")
                    tag = f"  [{', '.join(tags)}]" if tags else ""
                    lines.append(f"  {c['name']} {c['type']}{tag}")

                sample = conn.execute(
                    text(f'SELECT * FROM "{table}" LIMIT {self.sample_rows}')
                ).fetchall()
                sample_txt = "\n".join(f"    {tuple(_json_safe(v) for v in row)}" for row in sample)
                parts.append(f"TABLE {table}\n" + "\n".join(lines) + f"\n  -- sample rows:\n{sample_txt}")
        return "\n\n".join(parts)

    def run(self, sql: str, max_rows: int = 500) -> tuple[list[str], list[list[Any]]]:
        """Execute a (pre-validated) SELECT and return (columns, rows)."""
        with self.engine.connect() as conn:
            if self.dialect == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(self.timeout_ms)}"))
            result = conn.execute(text(sql))
            columns = list(result.keys())
            rows = [[_json_safe(v) for v in row] for row in result.fetchmany(max_rows)]
            conn.rollback()
        return columns, rows
