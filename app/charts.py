"""Deterministic chart selection: pick a sensible chart from the result shape.

Kept out of the LLM on purpose - it's cheaper, faster and never hallucinates
a column name.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

_DATE_NAME = re.compile(r"(date|day|week|month|year|quarter|period|time)", re.I)
_DATE_VALUE = re.compile(r"^\d{4}(-\d{2}){0,2}")
_ID_NAME = re.compile(r"(^id$|_id$)", re.I)
_PCT_NAME = re.compile(r"(percent|pct|share|rate|ratio|proportion)", re.I)


def _is_temporal(series: pd.Series) -> bool:
    if _DATE_NAME.search(str(series.name)):
        return True
    sample = series.dropna().astype(str).head(20)
    return len(sample) > 0 and all(_DATE_VALUE.match(v) for v in sample)


def _is_percentage(columns: list[str], rows: list[list[Any]]) -> bool:
    """Return True if the result looks like a share/percentage breakdown."""
    for col in columns:
        if _PCT_NAME.search(col):
            return True
    # Heuristic: 2-col result where values sum close to 100
    if len(columns) == 2:
        df = pd.DataFrame(rows, columns=columns)
        numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric) == 1:
            total = df[numeric[0]].sum()
            if 95 <= total <= 105:
                return True
    return False


def suggest_chart(columns: list[str], rows: list[list[Any]]) -> dict | None:
    """Return {\"type\": \"bar\"|\"line\"|\"scatter\"|\"pie\", \"x\": col, \"y\": col} or None."""
    if len(rows) < 2 or len(columns) < 2:
        return None

    df = pd.DataFrame(rows, columns=columns)
    numeric = [
        c for c in columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    measures = [c for c in numeric if not _ID_NAME.search(c)]
    dimensions = [c for c in columns if c not in numeric]

    if not measures:
        return None

    # Pie chart for small categorical breakdowns that look like shares
    if dimensions and len(rows) <= 12 and _is_percentage(columns, rows):
        return {"type": "pie", "x": dimensions[0], "y": measures[0]}

    if dimensions:
        x = dimensions[0]
        y = measures[0]
        if _is_temporal(df[x]):
            return {"type": "line", "x": x, "y": y}
        if df[x].nunique() <= 30:
            return {"type": "bar", "x": x, "y": y}
        return None

    # numeric-only results, e.g. (year, revenue) or (price, units_sold)
    if len(numeric) >= 2:
        x, y = numeric[0], next((m for m in measures if m != numeric[0]), None)
        if y is None:
            return None
        kind = "line" if _is_temporal(df[x]) else "scatter"
        return {"type": kind, "x": x, "y": y}
    return None
