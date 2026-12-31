"""Tests for the few-shot SQL example retriever."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.few_shot import DEFAULT_EXAMPLES, FewShotRetriever
from app.graph import build_graph, initial_state
from app.guardrails import validate_sql


def test_default_examples_pass_guardrails_and_run_on_db(db):
    for ex in DEFAULT_EXAMPLES:
        safe = validate_sql(ex.sql, db.dialect)
        _, rows = db.run(safe)
        assert len(rows) > 0, f"Example returned no rows: {ex.question}"


def test_retriever_ranks_relevant_examples_first():
    retriever = FewShotRetriever(top_k=2)
    hits = retriever.retrieve("What is the cancellation rate by payment method?")
    assert len(hits) >= 1
    assert "payment_method" in hits[0].sql


def test_retriever_returns_empty_for_unrelated_question():
    retriever = FewShotRetriever(top_k=2)
    assert retriever.retrieve("xylophone zebra quantum") == []
    assert retriever.format_examples("xylophone zebra quantum") == ""


def test_graph_injects_few_shot_examples_into_prompt(db):
    prompts: list[str] = []

    class RecordingLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "recording"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            prompts.append(str(messages[0].content))
            if len(prompts) == 1:
                text = "```sql\nSELECT COUNT(*) FROM customers\n```"
            else:
                text = "600 customers."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    agent = build_graph(RecordingLLM(), db, few_shot_retriever=FewShotRetriever(top_k=2))
    state = agent.invoke(initial_state("What is our monthly revenue trend?"))

    assert state["rows"] == [[600]]
    assert "SIMILAR VERIFIED EXAMPLES" in prompts[0]
    assert "strftime" in prompts[0]
