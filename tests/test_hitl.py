"""Tests for human-in-the-loop approval of expensive queries (LangGraph interrupt)."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph import build_graph, initial_state
from app.guardrails import expensive_query_reasons


def test_expensive_query_reasons_flags_risky_patterns():
    assert expensive_query_reasons("SELECT COUNT(*) FROM customers") == []
    assert expensive_query_reasons("SELECT * FROM customers WHERE is_prime = 1") == []

    assert any("CROSS JOIN" in r for r in expensive_query_reasons(
        "SELECT * FROM customers CROSS JOIN orders"
    ))
    assert any("JOINs" in r for r in expensive_query_reasons(
        "SELECT c.name FROM customers c "
        "JOIN orders o ON o.customer_id = c.customer_id "
        "JOIN order_items oi ON oi.order_id = o.order_id "
        "JOIN products p ON p.product_id = oi.product_id"
    ))
    assert any("SELECT *" in r for r in expensive_query_reasons("SELECT * FROM orders"))
    assert any("LIKE" in r for r in expensive_query_reasons(
        "SELECT name FROM customers WHERE email LIKE '%@example.com'"
    ))


def test_cheap_query_skips_interrupt(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT COUNT(*) FROM customers\n```",
        "600 customers.",
    ])
    agent = build_graph(llm, db, checkpointer=MemorySaver(), require_approval=True)
    state = agent.invoke(initial_state("How many customers?"), {"configurable": {"thread_id": "hitl-cheap"}})
    assert "__interrupt__" not in state
    assert state["rows"] == [[600]]


def test_expensive_query_interrupt_and_approve(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT * FROM customers\n```",
        "Here are the customers.",
    ])
    agent = build_graph(llm, db, checkpointer=MemorySaver(), require_approval=True)
    cfg = {"configurable": {"thread_id": "hitl-approve"}}

    paused = agent.invoke(initial_state("Show all customers"), cfg)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert "customers" in payload["sql"] and "*" in payload["sql"]
    assert payload["reasons"]

    resumed = agent.invoke(Command(resume={"approved": True}), cfg)
    assert resumed["answer"] == "Here are the customers."
    assert len(resumed["rows"]) > 0


def test_expensive_query_interrupt_and_cancel(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT * FROM customers\n```",
        "Should not reach answer LLM.",
    ])
    agent = build_graph(llm, db, checkpointer=MemorySaver(), require_approval=True)
    cfg = {"configurable": {"thread_id": "hitl-cancel"}}

    paused = agent.invoke(initial_state("Show all customers"), cfg)
    assert "__interrupt__" in paused

    cancelled = agent.invoke(Command(resume={"approved": False}), cfg)
    assert cancelled["cannot_answer"] is True
    assert "cancelled" in cancelled["answer"].lower()
    assert cancelled["rows"] == []
