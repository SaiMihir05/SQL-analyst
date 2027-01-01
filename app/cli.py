"""Terminal chat:  python -m app.cli   (or pass a single question as an argument)."""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver

from app import config
from app.db import Database
from app.few_shot import FewShotRetriever
from app.graph import build_graph, initial_state
from app.schema_rag import SchemaRetriever


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SQL Analyst Agent CLI")
    parser.add_argument("question", nargs="*", help="Single question to run (omit for interactive chat)")
    parser.add_argument("--schema", action="store_true", help="Print the introspected database schema and exit")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON output")
    return parser


def main(argv: list[str] | None = None, *, db: Database | None = None, llm=None) -> None:
    args = build_cli_parser().parse_args(argv)
    active_db = db or Database(config.DATABASE_URL)

    if args.schema:
        print(active_db.schema)
        return

    retriever = SchemaRetriever(
        active_db,
        threshold=config.SCHEMA_RAG_THRESHOLD,
        top_k=config.SCHEMA_TOP_K,
    )
    agent = build_graph(
        llm or config.get_llm(),
        active_db,
        max_attempts=config.MAX_ATTEMPTS,
        max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
        schema_retriever=retriever,
        few_shot_retriever=FewShotRetriever(),
    )
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    def ask(q: str) -> None:
        state = agent.invoke(initial_state(q), thread)
        if args.as_json:
            print(json.dumps({
                "question": q,
                "sql": state.get("sql", ""),
                "answer": state.get("answer", ""),
                "columns": state.get("columns", []),
                "rows": state.get("rows", []),
                "chart": state.get("chart"),
                "attempts": state.get("attempts", 0),
                "cannot_answer": bool(state.get("cannot_answer")),
            }, indent=2))
            return
        if state.get("sql"):
            print(f"\n\033[2m{state['sql']}\033[0m")
        print(f"\n{state['answer']}\n")
        if state.get("attempts", 0) > 1:
            print(f"(self-corrected, {state['attempts']} attempts)\n")

    if args.question:
        ask(" ".join(args.question))
        return

    print(f"SQL Analyst Agent · {config.LLM_PROVIDER}:{config.LLM_MODEL} · {active_db.dialect}")
    print("Ask a question about your data (Ctrl+C to quit).\n")
    try:
        while q := input("> ").strip():
            ask(q)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
