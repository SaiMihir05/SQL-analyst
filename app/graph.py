"""The agent: a LangGraph state machine with a self-correction loop.

    START -> generate_sql -> validate_sql -> execute_sql -> answer -> END
                 ^               |               |
                 |____ error ____|____ error ____|   (until MAX_ATTEMPTS, then give_up)

Key design choices:
- Nodes are plain Python functions; routing is conditional edges.
- AgentState is a typed dict persisted by the LangGraph checkpointer.
- The LLM is called twice per turn: once for SQL, once for the answer.
- Chart selection is deterministic (no LLM call) to avoid hallucinated columns.
- stream_answer() exposes the final answer as a token generator for streaming UIs.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from app.charts import suggest_chart
from app.db import Database
from app.few_shot import FewShotRetriever
from app.guardrails import UnsafeSQLError, expensive_query_reasons, validate_sql
from app.prompts import ANSWER_SYSTEM, ANSWER_USER, SQL_RETRY, SQL_SYSTEM
from app.schema_rag import SchemaRetriever

HISTORY_MESSAGES = 6      # prior chat messages given to the SQL writer (follow-up questions)
ANSWER_PREVIEW_ROWS = 30  # rows shown to the LLM when it writes the final answer


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # persisted chat history
    question: str
    sql: str
    error: str | None
    attempts: int
    columns: list[str]
    rows: list[list[Any]]
    cannot_answer: bool
    answer: str
    chart: dict | None


def initial_state(question: str) -> dict:
    """Input for one turn. Per-turn fields are reset; `messages` accumulates."""
    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "sql": "",
        "error": None,
        "attempts": 0,
        "columns": [],
        "rows": [],
        "cannot_answer": False,
        "answer": "",
        "chart": None,
    }


def _text(message: AIMessage) -> str:
    """Normalise content: some providers return a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in content
    )


_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    match = _SQL_BLOCK.search(text)
    return (match.group(1) if match else text).strip().rstrip(";").strip()


def _markdown_table(columns: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "(no rows)"
    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns)
    body = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
    return f"{head}\n{body}"


def _answer_messages(state: AgentState) -> list[AnyMessage]:
    rows, columns = state["rows"], state["columns"]
    preview = rows[:ANSWER_PREVIEW_ROWS]
    truncated = f", showing first {len(preview)}" if len(rows) > len(preview) else ""
    return [
        SystemMessage(ANSWER_SYSTEM),
        HumanMessage(ANSWER_USER.format(
            question=state["question"], sql=state["sql"], n_rows=len(rows),
            truncated=truncated, table=_markdown_table(columns, preview),
        )),
    ]


def answer_memory_message(text: str, sql: str) -> AIMessage:
    """Format an assistant turn so follow-ups can inspect the prior SQL."""
    return AIMessage(f"{text}\n\nSQL used:\n```sql\n{sql}\n```")


def build_graph(
    llm: BaseChatModel,
    db: Database,
    *,
    max_attempts: int = 3,
    max_rows: int = 500,
    checkpointer=None,
    defer_answer: bool = False,
    schema_retriever: SchemaRetriever | None = None,
    few_shot_retriever: FewShotRetriever | None = None,
    require_approval: bool = False,
):
    # ---------------------------------------------------------------- nodes
    def generate_sql(state: AgentState) -> dict:
        schema = schema_retriever.retrieve_schema(state["question"]) if schema_retriever else db.schema
        examples = few_shot_retriever.format_examples(state["question"]) if few_shot_retriever else ""
        system = SystemMessage(SQL_SYSTEM.format(dialect=db.dialect, schema=schema, examples=examples))
        history = state["messages"][:-1][-HISTORY_MESSAGES:]
        messages = [system, *history, HumanMessage(state["question"])]

        if state.get("error"):  # self-correction: show the model its own mistake
            messages.append(AIMessage(f"```sql\n{state['sql']}\n```"))
            messages.append(HumanMessage(
                SQL_RETRY.format(sql=state["sql"], error=state["error"], dialect=db.dialect)
            ))

        reply = _text(llm.invoke(messages))
        attempts = state["attempts"] + 1

        if "CANNOT_ANSWER" in reply:
            reason = reply.split("CANNOT_ANSWER:", 1)[-1].strip() or "That isn't in this database."
            return {"cannot_answer": True, "answer": reason, "attempts": attempts, "error": None}

        return {"sql": extract_sql(reply), "attempts": attempts, "error": None}

    def validate(state: AgentState) -> dict:
        try:
            return {"sql": validate_sql(state["sql"], db.dialect, max_rows), "error": None}
        except UnsafeSQLError as e:
            return {"error": f"Blocked by guardrails: {e}"}

    def approve(state: AgentState) -> dict:
        if not require_approval:
            return {}
        reasons = expensive_query_reasons(state["sql"], db.dialect)
        if not reasons:
            return {}
        decision = interrupt({"sql": state["sql"], "reasons": reasons})
        approved = decision is True or (isinstance(decision, dict) and bool(decision.get("approved")))
        if approved:
            return {}
        msg = "Query execution was cancelled before running."
        return {"cannot_answer": True, "answer": msg, "messages": [AIMessage(msg)]}

    def execute(state: AgentState) -> dict:
        try:
            columns, rows = db.run(state["sql"], max_rows)
            return {"columns": columns, "rows": rows, "error": None}
        except Exception as e:  # DB errors are fed back to the LLM
            return {"error": str(e).split("\n[SQL:")[0][:800]}

    def answer(state: AgentState) -> dict:
        if state["cannot_answer"]:
            text = f"I can't answer that from this database. {state['answer']}"
            return {"answer": text, "messages": [AIMessage(text)]}

        chart = suggest_chart(state["columns"], state["rows"])
        if defer_answer:
            # Caller will stream the answer via stream_answer() and persist it.
            return {"answer": "", "chart": chart}

        reply = llm.invoke(_answer_messages(state))
        text = _text(reply).strip()
        return {
            "answer": text,
            "chart": chart,
            "messages": [answer_memory_message(text, state["sql"])],
        }

    def give_up(state: AgentState) -> dict:
        text = (
            f"I couldn't build a working query after {state['attempts']} attempts. "
            f"Last error: {state['error']}\n\nTry rephrasing or naming the tables/columns you mean."
        )
        return {"answer": text, "messages": [AIMessage(text)]}

    # ---------------------------------------------------------------- routing
    def after_generate(state: AgentState) -> Literal["answer", "validate"]:
        return "answer" if state["cannot_answer"] else "validate"

    def retry_or(next_node: str):
        def route(state: AgentState) -> str:
            if not state.get("error"):
                return next_node
            return "generate_sql" if state["attempts"] < max_attempts else "give_up"
        return route

    def after_approve(state: AgentState) -> Literal["execute", "__end__"]:
        return END if state.get("cannot_answer") else "execute"

    # ---------------------------------------------------------------- graph
    g = StateGraph(AgentState)
    g.add_node("generate_sql", generate_sql)
    g.add_node("validate", validate)
    g.add_node("approve", approve)
    g.add_node("execute", execute)
    g.add_node("answer", answer)
    g.add_node("give_up", give_up)

    g.add_edge(START, "generate_sql")
    g.add_conditional_edges("generate_sql", after_generate, ["answer", "validate"])
    g.add_conditional_edges("validate", retry_or("approve"), ["approve", "generate_sql", "give_up"])
    g.add_conditional_edges("approve", after_approve, ["execute", END])
    g.add_conditional_edges("execute", retry_or("answer"), ["answer", "generate_sql", "give_up"])
    g.add_edge("answer", END)
    g.add_edge("give_up", END)

    return g.compile(checkpointer=checkpointer)


def stream_answer(llm: BaseChatModel, state: AgentState) -> Generator[str, None, None]:
    """Stream the final answer tokens directly from the LLM.

    Use this in the UI *after* the graph has run (with `defer_answer=True`)
    so the answer is generated once and displayed token-by-token.
    """
    if state.get("cannot_answer") or (state.get("error") and not state.get("rows")):
        if state.get("answer"):
            yield state["answer"]
        return

    for chunk in llm.stream(_answer_messages(state)):
        content = chunk.content
        if isinstance(content, str) and content:
            yield content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    yield block["text"]
