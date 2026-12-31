"""Terminal chat:  python -m app.cli   (or pass a single question as an argument)."""

from __future__ import annotations

import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver

from app import config
from app.db import Database
from app.few_shot import FewShotRetriever
from app.graph import build_graph, initial_state
from app.schema_rag import SchemaRetriever


def main() -> None:
    db = Database(config.DATABASE_URL)
    retriever = SchemaRetriever(db, threshold=config.SCHEMA_RAG_THRESHOLD, top_k=config.SCHEMA_TOP_K)
    agent = build_graph(
        config.get_llm(), db,
        max_attempts=config.MAX_ATTEMPTS, max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
        schema_retriever=retriever,
        few_shot_retriever=FewShotRetriever(),
    )
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    def ask(q: str) -> None:
        state = agent.invoke(initial_state(q), thread)
        if state.get("sql"):
            print(f"\n\033[2m{state['sql']}\033[0m")
        print(f"\n{state['answer']}\n")
        if state.get("attempts", 0) > 1:
            print(f"(self-corrected, {state['attempts']} attempts)\n")

    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
        return

    print(f"SQL Analyst Agent · {config.LLM_PROVIDER}:{config.LLM_MODEL} · {db.dialect}")
    print("Ask a question about your data (Ctrl+C to quit).\n")
    try:
        while q := input("> ").strip():
            ask(q)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
