"""Persistent SQLite store for query history and instant UI replay."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any


class QueryHistoryStore:
    """Persist executed turns to SQLite so query history survives restarts."""

    def __init__(self, db_path: str | Path = "data/history.db"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_history (
                id           TEXT PRIMARY KEY,
                thread_id    TEXT NOT NULL,
                question     TEXT NOT NULL,
                answer       TEXT NOT NULL,
                sql          TEXT,
                columns_json TEXT NOT NULL,
                rows_json    TEXT NOT NULL,
                chart_json   TEXT,
                attempts     INTEGER NOT NULL DEFAULT 0,
                source       TEXT NOT NULL DEFAULT 'sample_db',
                created_at   TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def save_turn(self, turn: dict[str, Any], *, source: str, thread_id: str) -> dict[str, Any]:
        """Persist a completed turn and return its UI history entry."""
        entry_id = str(uuid.uuid4())
        created_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        columns = list(turn.get("columns") or [])
        rows = list(turn.get("rows") or [])
        chart = turn.get("chart")

        self._conn.execute(
            """
            INSERT INTO query_history (
                id, thread_id, question, answer, sql,
                columns_json, rows_json, chart_json, attempts, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry_id,
                thread_id,
                turn["question"],
                turn.get("answer") or "",
                turn.get("sql"),
                json.dumps(columns),
                json.dumps(rows),
                json.dumps(chart) if chart is not None else None,
                int(turn.get("attempts") or 0),
                source,
                created_at,
            ),
        )
        self._conn.commit()
        return {
            "id": entry_id,
            "question": turn["question"],
            "timestamp": created_at[-8:],
            "row_count": len(rows),
            "source": source,
            "turn": dict(turn),
        }

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent history entries (oldest-to-newest for sidebar slice)."""
        rows = self._conn.execute(
            "SELECT * FROM query_history ORDER BY rowid DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        entries: list[dict[str, Any]] = []
        for row in reversed(rows):
            columns = json.loads(row["columns_json"])
            data_rows = json.loads(row["rows_json"])
            chart = json.loads(row["chart_json"]) if row["chart_json"] else None
            entries.append({
                "id": row["id"],
                "question": row["question"],
                "timestamp": row["created_at"][-8:],
                "row_count": len(data_rows),
                "source": row["source"],
                "turn": {
                    "uid": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "sql": row["sql"],
                    "columns": columns,
                    "rows": data_rows,
                    "chart": chart,
                    "attempts": row["attempts"],
                },
            })
        return entries

    def clear(self) -> None:
        """Delete all saved query history."""
        self._conn.execute("DELETE FROM query_history")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
