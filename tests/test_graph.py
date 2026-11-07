"""End-to-end graph tests with a scripted fake LLM - no API key needed."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph, extract_sql, initial_state


def make_agent(db, responses, **kw):
    llm = FakeListChatModel(responses=responses)
    return build_graph(llm, db, checkpointer=MemorySaver(), **kw)


CFG = {"configurable": {"thread_id": "t1"}}


def test_happy_path(db):
    agent = make_agent(db, [
        "```sql\nSELECT COUNT(*) AS n FROM customers\n```",
        "We have 600 customers.",
    ])
    state = agent.invoke(initial_state("How many customers?"), CFG)
    assert state["rows"] == [[600]]
    assert state["attempts"] == 1
    assert state["answer"] == "We have 600 customers."


def test_self_corrects_bad_column(db):
    agent = make_agent(db, [
        "```sql\nSELECT COUNT(*) FROM customers WHERE prime = 1\n```",  # wrong column
        "```sql\nSELECT COUNT(*) FROM customers WHERE is_prime = 1\n```",
        "157 customers are prime members.",
    ])
    state = agent.invoke(initial_state("How many prime customers?"), CFG)
    assert state["attempts"] == 2
    assert state["error"] is None
    assert state["rows"][0][0] > 0


def test_guardrails_block_and_retry(db):
    agent = make_agent(db, [
        "```sql\nDELETE FROM customers\n```",
        "```sql\nSELECT COUNT(*) FROM customers\n```",
        "600",
    ])
    state = agent.invoke(initial_state("Remove all customers"), CFG)
    assert state["attempts"] == 2
    assert state["rows"] == [[600]]


def test_gives_up_after_max_attempts(db):
    agent = make_agent(db, ["```sql\nSELECT nope FROM nowhere\n```"] * 3, max_attempts=3)
    state = agent.invoke(initial_state("??"), CFG)
    assert state["attempts"] == 3
    assert "couldn't build a working query" in state["answer"]


def test_cannot_answer(db):
    agent = make_agent(db, ["CANNOT_ANSWER: There is no weather data."])
    state = agent.invoke(initial_state("Weather in Mumbai?"), CFG)
    assert state["cannot_answer"] is True
    assert "weather" in state["answer"].lower()


def test_memory_carries_across_turns(db):
    agent = make_agent(db, [
        "```sql\nSELECT COUNT(*) FROM orders\n```", "4000 orders.",
        "```sql\nSELECT COUNT(*) FROM orders WHERE status='cancelled'\n```", "Some were cancelled.",
    ])
    cfg = {"configurable": {"thread_id": "memory"}}
    agent.invoke(initial_state("How many orders?"), cfg)
    state = agent.invoke(initial_state("And how many of those were cancelled?"), cfg)
    assert len(state["messages"]) == 4          # 2 questions + 2 answers persisted
    assert "SQL used" in state["messages"][1].content
    assert state["attempts"] == 1               # per-turn fields reset


def test_extract_sql():
    assert extract_sql("Sure!\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"
