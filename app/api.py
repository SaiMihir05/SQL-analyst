"""FastAPI REST service for SQL Analyst Agent.

Run locally:
    uvicorn app.api:app --reload
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app import config
from app.db import Database
from app.few_shot import FewShotRetriever
from app.graph import build_graph, initial_state
from app.schema_rag import SchemaRetriever


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language analytics question")
    thread_id: str | None = Field(default=None, description="Optional conversation thread ID")


class ApproveRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    approved: bool


class AskResponse(BaseModel):
    thread_id: str
    status: str
    answer: str = ""
    sql: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    attempts: int = 0
    cannot_answer: bool = False
    approval_reasons: list[str] = Field(default_factory=list)


def _format_state(thread_id: str, state: dict[str, Any]) -> AskResponse:
    if "__interrupt__" in state and state["__interrupt__"]:
        payload = state["__interrupt__"][0].value
        return AskResponse(
            thread_id=thread_id,
            status="approval_required",
            sql=payload.get("sql", ""),
            approval_reasons=list(payload.get("reasons") or []),
            attempts=int(state.get("attempts") or 0),
        )

    failed_or_refused = bool(state.get("cannot_answer") or (state.get("error") and not state.get("rows")))
    return AskResponse(
        thread_id=thread_id,
        status="completed",
        answer=state.get("answer") or "",
        sql=state.get("sql") or "",
        columns=[] if failed_or_refused else list(state.get("columns") or []),
        rows=[] if failed_or_refused else list(state.get("rows") or []),
        chart=None if failed_or_refused else state.get("chart"),
        attempts=int(state.get("attempts") or 0),
        cannot_answer=bool(state.get("cannot_answer")),
    )


def create_app(
    db: Database | None = None,
    llm: Any = None,
    *,
    require_approval: bool = False,
) -> FastAPI:
    """Create a FastAPI app with optional injected DB/LLM (for tests)."""
    api = FastAPI(title="SQL Analyst Agent API", version="0.1.0")
    runtime: dict[str, Any] = {"db": db, "llm": llm, "agent": None}

    def _get_runtime() -> tuple[Database, Any]:
        if runtime["db"] is None:
            runtime["db"] = Database(config.DATABASE_URL)
        if runtime["llm"] is None:
            runtime["llm"] = config.get_llm()
        if runtime["agent"] is None:
            active_db: Database = runtime["db"]
            retriever = SchemaRetriever(
                active_db,
                threshold=config.SCHEMA_RAG_THRESHOLD,
                top_k=config.SCHEMA_TOP_K,
            )
            runtime["agent"] = build_graph(
                runtime["llm"],
                active_db,
                max_attempts=config.MAX_ATTEMPTS,
                max_rows=config.MAX_ROWS,
                checkpointer=MemorySaver(),
                schema_retriever=retriever,
                few_shot_retriever=FewShotRetriever(),
                require_approval=require_approval,
            )
        return runtime["db"], runtime["agent"]

    @api.get("/health")
    def health() -> dict[str, Any]:
        active_db, _ = _get_runtime()
        return {
            "status": "ok",
            "dialect": active_db.dialect,
            "tables": len(active_db.table_names),
        }

    @api.get("/schema")
    def schema() -> dict[str, Any]:
        active_db, _ = _get_runtime()
        return {
            "dialect": active_db.dialect,
            "tables": active_db.table_names,
            "schema": active_db.schema,
        }

    @api.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        _, agent = _get_runtime()
        thread_id = req.thread_id or str(uuid.uuid4())
        cfg = {"configurable": {"thread_id": thread_id}}
        state = agent.invoke(initial_state(req.question), cfg)
        return _format_state(thread_id, state)

    @api.post("/approve", response_model=AskResponse)
    def approve(req: ApproveRequest) -> AskResponse:
        _, agent = _get_runtime()
        cfg = {"configurable": {"thread_id": req.thread_id}}
        snapshot = agent.get_state(cfg)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail="Unknown thread_id")
        state = agent.invoke(Command(resume={"approved": req.approved}), cfg)
        return _format_state(req.thread_id, state)

    return api


app = create_app()
