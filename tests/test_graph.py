"""End-to-end graph tests with a scripted fake LLM - no API key needed."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph import (
    _text,
    answer_memory_message,
    build_graph,
    extract_sql,
    initial_state,
    stream_answer,
)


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
    assert extract_sql("```SQL\nSELECT 2;;\n```") == "SELECT 2"
    assert extract_sql("SELECT 3") == "SELECT 3"


def test_text_handles_content_blocks():
    msg = AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}])
    assert _text(msg) == "Hello world"


def test_defer_answer_and_stream_answer(db):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT COUNT(*) AS n FROM customers\n```",
        "There are 600 customers.",
    ])
    agent = build_graph(llm, db, checkpointer=MemorySaver(), defer_answer=True)
    cfg = {"configurable": {"thread_id": "stream-t1"}}

    state = agent.invoke(initial_state("How many customers?"), cfg)
    assert state["rows"] == [[600]]
    assert state["answer"] == ""  # deferred so LLM isn't called twice

    chunks = list(stream_answer(llm, state))
    full_text = "".join(chunks)
    assert "600" in full_text

    agent.update_state(
        cfg,
        {"answer": full_text, "messages": [answer_memory_message(full_text, state["sql"])]},
        as_node="answer",
    )
    updated = agent.get_state(cfg).values
    assert updated["answer"] == full_text
    assert "SQL used" in updated["messages"][-1].content


def test_stream_answer_refusal_does_not_call_llm():
    class ExplodingLLM:
        def stream(self, _messages):
            raise AssertionError("LLM should not be called for refusals")

    state = {"cannot_answer": True, "answer": "I can't answer that.", "rows": [], "columns": []}
    assert list(stream_answer(ExplodingLLM(), state)) == ["I can't answer that."]


def test_empty_result_set(db):
    agent = make_agent(db, [
        "```sql\nSELECT name FROM customers WHERE city = 'Atlantis'\n```",
        "No customers found in Atlantis.",
    ])
    state = agent.invoke(initial_state("Customers in Atlantis?"), {"configurable": {"thread_id": "empty"}})
    assert state["rows"] == []
    assert state["chart"] is None
    assert "Atlantis" in state["answer"]
