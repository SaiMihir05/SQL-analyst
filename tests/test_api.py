"""Tests for the FastAPI REST service."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.api import create_app


def test_health_and_schema(db):
    client = TestClient(create_app(db=db, llm=FakeListChatModel(responses=[])))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["dialect"] == "sqlite"
    assert health.json()["tables"] == 5

    schema = client.get("/schema")
    assert schema.status_code == 200
    assert "customers" in schema.json()["tables"]
    assert "TABLE customers" in schema.json()["schema"]


def test_ask_happy_path_and_followup_thread(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT COUNT(*) AS n FROM customers\n```",
        "There are 600 customers.",
        "```sql\nSELECT COUNT(*) AS n FROM customers WHERE is_prime = 1\n```",
        "157 are prime.",
    ])
    client = TestClient(create_app(db=db, llm=llm))

    r1 = client.post("/ask", json={"question": "How many customers?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "completed"
    assert d1["rows"] == [[600]]
    assert d1["answer"] == "There are 600 customers."

    r2 = client.post("/ask", json={"question": "How many are prime?", "thread_id": d1["thread_id"]})
    assert r2.status_code == 200
    assert r2.json()["thread_id"] == d1["thread_id"]
    assert r2.json()["rows"] == [[157]]


def test_ask_hitl_approval_and_rejection(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT * FROM customers\n```",
        "Here are the customers.",
        "```sql\nSELECT * FROM orders\n```",
        "Should not run.",
    ])
    client = TestClient(create_app(db=db, llm=llm, require_approval=True))

    paused = client.post("/ask", json={"question": "Show all customers"}).json()
    assert paused["status"] == "approval_required"
    assert paused["approval_reasons"]

    approved = client.post("/approve", json={"thread_id": paused["thread_id"], "approved": True}).json()
    assert approved["status"] == "completed"
    assert len(approved["rows"]) > 0

    paused2 = client.post("/ask", json={"question": "Show all orders"}).json()
    assert paused2["status"] == "approval_required"

    rejected = client.post("/approve", json={"thread_id": paused2["thread_id"], "approved": False}).json()
    assert rejected["status"] == "completed"
    assert rejected["cannot_answer"] is True
    assert rejected["rows"] == []


def test_approve_unknown_thread_returns_404(db):
    client = TestClient(create_app(db=db, llm=FakeListChatModel(responses=[])))
    resp = client.post("/approve", json={"thread_id": "missing", "approved": True})
    assert resp.status_code == 404
