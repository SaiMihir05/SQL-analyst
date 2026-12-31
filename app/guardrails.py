"""SQL safety checks. The LLM's output is untrusted: parse it, don't regex it."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# SQLAlchemy dialect name -> sqlglot dialect name
_DIALECTS = {"postgresql": "postgres", "sqlite": "sqlite", "mysql": "mysql", "mssql": "tsql"}

_FORBIDDEN = tuple(
    getattr(exp, name)
    for name in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge",
        "TruncateTable", "Command", "Pragma", "Into", "Copy", "Grant", "Use", "Set",
        "Attach", "Detach", "LoadData",
    )
    if hasattr(exp, name)
)

_FORBIDDEN_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer", "readfile", "writefile", "edit"})


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single, read-only query."""


def validate_sql(sql: str, dialect: str = "sqlite", max_rows: int = 500) -> str:
    """Return a safe, normalised version of `sql` or raise UnsafeSQLError.

    Rules:
      * exactly one statement
      * must be a query (SELECT / WITH ... SELECT / UNION ...)
      * no DDL/DML/PRAGMA/ATTACH/SELECT INTO anywhere in the tree (incl. CTEs and subqueries)
      * no dangerous file/extension functions (e.g. load_extension)
      * a LIMIT is added to top-level SELECT/UNION queries that don't have one
    """
    read = _DIALECTS.get(dialect, dialect)
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty SQL.")

    try:
        statements = [s for s in sqlglot.parse(sql, read=read) if s is not None]
    except ParseError as e:
        raise UnsafeSQLError(f"SQL could not be parsed: {e}") from e

    if len(statements) != 1:
        raise UnsafeSQLError(f"Expected exactly one statement, got {len(statements)}.")

    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise UnsafeSQLError(f"Only read-only SELECT queries are allowed (got {stmt.key.upper()}).")

    for node_type in _FORBIDDEN:
        found = stmt.find(node_type)
        if found is not None:
            raise UnsafeSQLError(f"Forbidden operation in query: {found.key.upper()}.")

    for func in stmt.find_all(exp.Anonymous):
        name = (func.name or "").lower()
        if name in _FORBIDDEN_FUNCTIONS:
            raise UnsafeSQLError(f"Forbidden function in query: {name}.")

    if isinstance(stmt, (exp.Select, exp.Union)) and stmt.args.get("limit") is None:
        stmt = stmt.limit(max_rows)

    return stmt.sql(dialect=read, pretty=True)


def expensive_query_reasons(sql: str, dialect: str = "sqlite") -> list[str]:
    """Return human-readable reasons if a validated query looks expensive."""
    read = _DIALECTS.get(dialect, dialect)
    try:
        stmt = sqlglot.parse_one(sql, read=read)
    except ParseError:
        return []

    reasons: list[str] = []
    joins = list(stmt.find_all(exp.Join))
    if any((j.args.get("kind") or "").upper() == "CROSS" for j in joins):
        reasons.append("Contains a CROSS JOIN (Cartesian product)")
    if len(joins) >= 3:
        reasons.append(f"Joins {len(joins) + 1} tables ({len(joins)} JOINs)")

    if isinstance(stmt, exp.Select):
        has_star = any(isinstance(e, exp.Star) for e in stmt.expressions)
        if has_star and stmt.args.get("where") is None:
            reasons.append("Scans all columns (SELECT *) without a WHERE filter")

    for like in stmt.find_all((exp.Like, exp.ILike)):
        pat = like.expression
        if isinstance(pat, exp.Literal) and pat.is_string and str(pat.this).startswith("%"):
            reasons.append("Uses a leading-wildcard LIKE pattern (full table scan)")
            break

    return reasons
