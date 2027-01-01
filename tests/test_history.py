"""Tests for the persistent SQLite query history store."""

from __future__ import annotations

from app.history import QueryHistoryStore


def test_save_and_reload_across_instances(tmp_path):
    db_file = tmp_path / "history.db"
    store1 = QueryHistoryStore(db_file)
    store1.save_turn(
        {
            "uid": "u1",
            "question": "How many customers?",
            "answer": "600 customers.",
            "sql": "SELECT COUNT(*) FROM customers",
            "columns": ["n"],
            "rows": [[600]],
            "chart": None,
            "attempts": 1,
        },
        source="sample_db",
        thread_id="t1",
    )
    store1.save_turn(
        {
            "uid": "u2",
            "question": "Top cities?",
            "answer": "Mumbai leads.",
            "sql": "SELECT city, COUNT(*) n FROM customers GROUP BY city",
            "columns": ["city", "n"],
            "rows": [["Mumbai", 100]],
            "chart": {"type": "bar", "x": "city", "y": "n"},
            "attempts": 2,
        },
        source="sample_db",
        thread_id="t1",
    )
    store1.close()

    store2 = QueryHistoryStore(db_file)
    entries = store2.recent(10)
    assert len(entries) == 2
    assert entries[0]["question"] == "How many customers?"
    assert entries[1]["question"] == "Top cities?"
    assert entries[1]["row_count"] == 1
    assert entries[1]["turn"]["chart"] == {"type": "bar", "x": "city", "y": "n"}
    assert entries[1]["turn"]["attempts"] == 2
    store2.close()


def test_recent_respects_limit_and_clear():
    store = QueryHistoryStore(":memory:")
    for i in range(5):
        store.save_turn(
            {"question": f"Q{i}", "answer": f"A{i}", "columns": [], "rows": []},
            source="sample_db",
            thread_id="t",
        )
    recent = store.recent(2)
    assert [e["question"] for e in recent] == ["Q3", "Q4"]

    store.clear()
    assert store.recent(10) == []
    store.close()
