"""Tests for Schema RAG table retrieval on small and 120-table databases."""

from __future__ import annotations

import sqlite3

from langchain_core.language_models.fake_chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.db import Database
from app.graph import build_graph, initial_state
from app.schema_rag import SchemaRetriever, tokenize


def _build_large_db(path) -> Database:
    """Create a 120-table SQLite DB across realistic business domains."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, full_name TEXT, department_id INTEGER)")
    con.execute("CREATE TABLE departments (department_id INTEGER PRIMARY KEY, department_name TEXT)")
    con.execute(
        "CREATE TABLE payroll_runs (run_id INTEGER PRIMARY KEY, "
        "employee_id INTEGER REFERENCES employees(employee_id), gross_salary REAL, pay_date TEXT)"
    )
    con.execute(
        "CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, customer_name TEXT, "
        "amount_due REAL, due_date TEXT, status TEXT)"
    )
    con.execute(
        "CREATE TABLE invoice_payments (payment_id INTEGER PRIMARY KEY, "
        "invoice_id INTEGER REFERENCES invoices(invoice_id), paid_amount REAL, paid_at TEXT)"
    )
    con.execute("INSERT INTO invoices VALUES (1, 'Acme Corp', 5000.0, '2026-01-10', 'overdue')")
    con.execute("INSERT INTO payroll_runs VALUES (1, 1, 95000.0, '2026-01-31')")
    con.execute("INSERT INTO employees VALUES (1, 'Ananya Sharma', 1)")
    con.execute("INSERT INTO departments VALUES (1, 'Engineering')")

    # Add 115 unrelated filler tables (total = 120 tables).
    for i in range(115):
        con.execute(
            f"CREATE TABLE telemetry_sensor_{i} (id INTEGER PRIMARY KEY, metric_{i} REAL, recorded_at TEXT)"
        )
    con.commit()
    con.close()
    return Database(f"sqlite:///{path}")


def test_tokenize_handles_camel_snake_and_plurals():
    assert tokenize("customerOrders") == ["customer", "order"]
    assert tokenize("product_categories") == ["product", "category"]
    assert "the" not in tokenize("Show me the total orders")


def test_small_db_returns_full_schema(db):
    retriever = SchemaRetriever(db, threshold=10, top_k=2)
    assert retriever.select_tables("anything") == db.table_names
    assert retriever.retrieve_schema("anything") == db.schema


def test_large_db_prunes_and_expands_foreign_keys(tmp_path):
    large_db = _build_large_db(tmp_path / "large.db")
    assert len(large_db.table_names) == 120

    retriever = SchemaRetriever(large_db, threshold=10, top_k=3, max_tables=6)
    selected = retriever.select_tables("What is the total overdue invoice amount and payments?")

    assert "invoices" in selected
    assert "invoice_payments" in selected
    assert len(selected) <= 6

    pruned = retriever.retrieve_schema("overdue invoice payments")
    assert len(pruned) < len(large_db.schema) * 0.15


def test_large_db_matches_payroll_and_employees_fk(tmp_path):
    large_db = _build_large_db(tmp_path / "large_hr.db")
    retriever = SchemaRetriever(large_db, threshold=10, top_k=2, max_tables=5)
    selected = retriever.select_tables("Total gross salary from payroll runs")

    assert "payroll_runs" in selected
    assert "employees" in selected  # pulled in via outgoing FK


def test_graph_uses_pruned_schema_from_retriever(tmp_path):
    large_db = _build_large_db(tmp_path / "large_graph.db")
    captured_prompts: list[str] = []

    class RecordingLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "recording"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            captured_prompts.append(str(messages[0].content))
            if len(captured_prompts) == 1:
                text = "```sql\nSELECT SUM(amount_due) AS overdue_total FROM invoices WHERE status = 'overdue'\n```"
            else:
                text = "Overdue invoices total 5000.0."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    retriever = SchemaRetriever(large_db, threshold=10, top_k=3, max_tables=5)
    agent = build_graph(RecordingLLM(), large_db, schema_retriever=retriever)
    state = agent.invoke(initial_state("Total overdue invoice amount?"))

    assert state["rows"] == [[5000.0]]
    assert "TABLE invoices" in captured_prompts[0]
    assert "telemetry_sensor_99" not in captured_prompts[0]
