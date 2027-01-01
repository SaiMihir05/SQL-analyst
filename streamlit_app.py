"""Streamlit chat UI.   streamlit run streamlit_app.py"""

from __future__ import annotations

import uuid

import pandas as pd
import plotly.express as px
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app import config
from app.csv_loader import load_csv_database
from app.db import Database
from app.few_shot import FewShotRetriever
from app.graph import answer_memory_message, build_graph, initial_state, stream_answer
from app.history import QueryHistoryStore
from app.schema_rag import SchemaRetriever

st.set_page_config(page_title="SQL Analyst Agent", page_icon="📊", layout="wide")

EXAMPLES = [
    "What's our total revenue by month in 2025?",
    "Top 5 products by revenue",
    "Which city has the most prime customers?",
    "Average rating per category, best first",
    "Compare the cancellation rate by payment method",
    "Now show that only for 2026",
]

STEP_LABELS = {
    "generate_sql": "✍️ Writing SQL",
    "validate": "🛡️ Safety check",
    "execute": "▶️ Running query",
    "answer": "💬 Preparing answer",
    "approve": "🛡️ Checking query cost",
    "give_up": "🛑 Out of attempts",
}


@st.cache_resource(show_spinner="Connecting to database and model…")
def load_agent(require_approval: bool = False):
    db = Database(config.DATABASE_URL)
    _ = db.schema  # warm the cache, fail fast on a bad DATABASE_URL
    llm = config.get_llm()
    retriever = SchemaRetriever(db, threshold=config.SCHEMA_RAG_THRESHOLD, top_k=config.SCHEMA_TOP_K)
    agent = build_graph(
        llm,
        db,
        max_attempts=config.MAX_ATTEMPTS,
        max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
        defer_answer=True,
        schema_retriever=retriever,
        few_shot_retriever=FewShotRetriever(),
        require_approval=require_approval,
    )
    return db, llm, agent


def load_csv_agent(csv_bytes: bytes, filename: str, llm, *, require_approval: bool = False):
    """Build a fresh agent backed by a user-uploaded CSV."""
    csv_db, table_name = load_csv_database(csv_bytes, filename)
    csv_agent = build_graph(
        llm,
        csv_db,
        max_attempts=config.MAX_ATTEMPTS,
        max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
        defer_answer=True,
        require_approval=require_approval,
    )
    return csv_db, csv_agent, table_name


def render_chart(chart: dict | None, df: pd.DataFrame) -> bool:
    if not chart:
        return False
    chart_type = chart["type"]
    if chart_type == "pie":
        fig = px.pie(df, names=chart["x"], values=chart["y"])
    else:
        kind = {"bar": px.bar, "line": px.line, "scatter": px.scatter}[chart_type]
        kwargs = {"markers": True} if chart_type == "line" else {}
        fig = kind(df, x=chart["x"], y=chart["y"], **kwargs)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380)
    st.plotly_chart(fig, width="stretch")
    return True


def render_result(turn: dict, *, show_answer: bool = True) -> None:
    if show_answer and turn.get("answer"):
        st.markdown(turn["answer"])
    if turn.get("attempts", 0) > 1 and turn.get("sql"):
        st.caption(f"🔁 Self-corrected · {turn['attempts']} attempts")
    if not turn.get("columns"):
        return
    df = pd.DataFrame(turn["rows"], columns=turn["columns"])
    tabs = st.tabs(["📈 Chart", "🧾 Data", "🧠 SQL"] if turn.get("chart") else ["🧾 Data", "🧠 SQL"])
    i = 0
    if turn.get("chart"):
        with tabs[0]:
            render_chart(turn["chart"], df)
        i = 1
    with tabs[i]:
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download CSV",
            df.to_csv(index=False),
            "result.csv",
            key=f"dl-{turn['uid']}",
        )
    with tabs[i + 1]:
        st.code(turn["sql"], language="sql")


@st.cache_resource
def load_history_store() -> QueryHistoryStore:
    return QueryHistoryStore("data/history.db")


# ------------------------------------------------------------------ setup
if "require_approval" not in st.session_state:
    st.session_state.require_approval = False

history_store = load_history_store()

try:
    db, llm, agent = load_agent(st.session_state.require_approval)
except Exception as e:  # missing API key, missing DB, etc.
    st.error(f"**Setup problem:** {e}")
    st.info(
        "Check your `.env` (copy `.env.example`) and run `python scripts/seed_db.py` "
        "to create the sample database."
    )
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.turns = []
    # history: list of full turn snapshots persisted in SQLite for instant replay
    st.session_state.history = history_store.recent(20)
    st.session_state.csv_agent = None   # None = use built-in DB
    st.session_state.pending_approval = None

csv_active = st.session_state.get("csv_agent") is not None
active_db = st.session_state.csv_agent[0] if csv_active else db
active_agent = st.session_state.csv_agent[1] if csv_active else agent
active_source = f"csv:{st.session_state.csv_agent[2]}" if csv_active else "sample_db"

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📊 SQL Analyst Agent")
    st.caption(f"`{config.LLM_PROVIDER}:{config.LLM_MODEL}` · {active_db.dialect}")

    if st.button("➕ New chat", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.turns = []
        st.session_state.pending_approval = None
        st.rerun()

    st.toggle(
        "🛡️ Approve expensive queries",
        key="require_approval",
        help="Pause before running CROSS JOINs, 3+ table JOINs, SELECT * without WHERE, or leading-wildcard LIKEs.",
    )

    # -- CSV upload
    st.divider()
    st.subheader("📂 Upload your own CSV")
    uploaded = st.file_uploader("Upload a CSV to query it", type=["csv"], label_visibility="collapsed")
    if uploaded is not None:
        if st.button("🔄 Load CSV into agent", width="stretch"):
            with st.spinner(f"Loading `{uploaded.name}`…"):
                try:
                    result = load_csv_agent(
                        uploaded.getvalue(),
                        uploaded.name,
                        llm,
                        require_approval=st.session_state.require_approval,
                    )
                    st.session_state.csv_agent = result
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.turns = []
                    st.session_state.pending_approval = None
                    st.success(f"✅ Loaded `{uploaded.name}` — now querying your CSV!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load CSV: {e}")
    if csv_active:
        if st.button("🗄️ Back to sample database", width="stretch"):
            st.session_state.csv_agent = None
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.turns = []
            st.rerun()

    # -- Active data source indicator
    if csv_active:
        st.info(f"Querying CSV table `{st.session_state.csv_agent[2]}`", icon="📂")
    else:
        st.divider()
        st.subheader("💡 Try asking")
        for q in EXAMPLES:
            if st.button(q, width="stretch", key=f"ex-{q}"):
                st.session_state.pending = q

    # -- Query history with instant replay + re-run
    if st.session_state.get("history"):
        st.divider()
        hcol, ccol = st.columns([3, 1])
        with hcol:
            st.subheader("🕒 Query History")
        with ccol:
            if st.button("Clear", key="clear-history", help="Clear history"):
                history_store.clear()
                st.session_state.history = []
                st.rerun()
        for entry in reversed(st.session_state.history[-20:]):
            ts = entry["timestamp"]
            rows = entry.get("row_count", "?")
            label = entry["question"]
            display = label if len(label) <= 30 else label[:27] + "…"
            col_replay, col_rerun = st.columns([5, 1])
            with col_replay:
                if st.button(
                    display,
                    key=f"replay-{entry['id']}",
                    help=f"🕒 {ts} · {rows} rows ({entry['source']}) — click to replay instantly",
                    width="stretch",
                ):
                    replayed = {**entry["turn"], "uid": str(uuid.uuid4())}
                    st.session_state.turns.append(replayed)
                    st.rerun()
            with col_rerun:
                if st.button("↻", key=f"rerun-{entry['id']}", help="Re-run live against current DB"):
                    st.session_state.pending = label

    # -- Schema viewer
    st.divider()
    with st.expander(f"🗂️ Schema ({len(active_db.table_names)} tables)"):
        st.code(active_db.schema, language="text")

# ------------------------------------------------------------------ chat
st.header("Ask your database anything")
if csv_active:
    st.info(f"📂 Querying uploaded CSV — table: `{st.session_state.csv_agent[2]}`")
else:
    st.caption(
        "Plain English in → validated SQL, results, a chart and a streamed answer out. "
        "Errors are fed back to the agent so it can fix its own queries."
    )

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_result(turn)

def _finalize_turn(question: str, cfg: dict, final: dict) -> None:
    """Stream or display the final answer, record turn + history, and render tabs."""
    failed_or_refused = bool(final.get("cannot_answer") or (final.get("error") and not final.get("rows")))

    if failed_or_refused:
        answer_text = final.get("answer") or ""
        st.markdown(answer_text)
    else:
        answer_text = str(st.write_stream(stream_answer(llm, final))).strip()
        active_agent.update_state(
            cfg,
            {
                "answer": answer_text,
                "messages": [answer_memory_message(answer_text, final.get("sql", ""))],
            },
            as_node="answer",
        )

    turn = {
        "uid": str(uuid.uuid4()),
        "question": question,
        "answer": answer_text,
        "sql": final.get("sql"),
        "columns": [] if failed_or_refused else final.get("columns", []),
        "rows": [] if failed_or_refused else final.get("rows", []),
        "chart": None if failed_or_refused else final.get("chart"),
        "attempts": final.get("attempts", 0),
    }
    st.session_state.turns.append(turn)

    entry = history_store.save_turn(turn, source=active_source, thread_id=st.session_state.thread_id)
    st.session_state.history.append(entry)

    render_result(turn, show_answer=False)


# Handle pending HITL approval if a query paused on interrupt()
if st.session_state.get("pending_approval"):
    pending = st.session_state.pending_approval
    with st.chat_message("assistant"):
        st.warning("⚠️ **Approval needed before running this query:**")
        for reason in pending["reasons"]:
            st.markdown(f"- {reason}")
        st.code(pending["sql"], language="sql")
        c1, c2 = st.columns(2)
        approved_click = c1.button("✅ Approve & Run", width="stretch")
        cancel_click = c2.button("❌ Cancel", width="stretch")
        if approved_click or cancel_click:
            cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
            st.session_state.pending_approval = None
            active_agent.invoke(Command(resume={"approved": approved_click}), cfg)
            final = active_agent.get_state(cfg).values
            _finalize_turn(pending["question"], cfg, final)
            st.rerun()

question = st.chat_input("e.g. Which category had the highest profit margin last year?")
question = question or st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
        interrupted_payload = None
        with st.status("Thinking…", expanded=True) as status:
            try:
                for update in active_agent.stream(initial_state(question), cfg, stream_mode="updates"):
                    if "__interrupt__" in update:
                        interrupted_payload = update["__interrupt__"][0].value
                        continue
                    for node, data in update.items():
                        label = STEP_LABELS.get(node, node)
                        if node == "generate_sql" and data.get("attempts", 1) > 1:
                            label += f" (attempt {data['attempts']})"
                        if data.get("error"):
                            status.write(f"{label} → ⚠️ `{data['error'][:160]}` — retrying")
                        elif node == "execute":
                            status.write(f"{label} → {len(data.get('rows', []))} rows")
                        else:
                            status.write(label)
                if interrupted_payload:
                    status.update(label="Awaiting approval 🛡️", state="running", expanded=False)
                else:
                    status.update(label="Done ✅", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"Agent error: {e}")
                st.stop()

        if interrupted_payload:
            st.session_state.pending_approval = {
                "question": question,
                "sql": interrupted_payload["sql"],
                "reasons": interrupted_payload["reasons"],
            }
            st.rerun()

        final = active_agent.get_state(cfg).values
        _finalize_turn(question, cfg, final)
