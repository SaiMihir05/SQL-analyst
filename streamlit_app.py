"""Streamlit chat UI.   streamlit run streamlit_app.py"""

from __future__ import annotations

import datetime
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from app import config
from app.db import Database
from app.graph import build_graph, initial_state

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
    "answer": "💬 Writing answer",
    "give_up": "🛑 Out of attempts",
}


@st.cache_resource(show_spinner="Connecting to database and model…")
def load_agent():
    db = Database(config.DATABASE_URL)
    _ = db.schema  # warm the cache, fail fast on a bad DATABASE_URL
    agent = build_graph(
        config.get_llm(), db,
        max_attempts=config.MAX_ATTEMPTS, max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
    )
    return db, agent


def load_csv_agent(csv_bytes: bytes, filename: str):
    """Build a fresh agent backed by a user-uploaded CSV."""
    engine, table_name = csv_to_engine(csv_bytes, filename)

    # Build a Database wrapper around the in-memory SQLite engine
    db = Database.__new__(Database)
    db.url = "sqlite://"
    db.engine = engine
    db.sample_rows = 3
    db.timeout_ms = 5_000

    agent = build_graph(
        config.get_llm(), db,
        max_attempts=config.MAX_ATTEMPTS, max_rows=config.MAX_ROWS,
        checkpointer=MemorySaver(),
    )
    return db, agent, table_name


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
    st.plotly_chart(fig, use_container_width=True)
    return True


def render_result(turn: dict) -> None:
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
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download CSV",
            df.to_csv(index=False),
            "result.csv",
            key=f"dl-{turn['id']}",
        )
    with tabs[i + 1]:
        st.code(turn["sql"], language="sql")


# ------------------------------------------------------------------ setup
try:
    db, agent = load_agent()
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
    # history: list of {id, question, timestamp, row_count}
    st.session_state.history = []
    st.session_state.csv_agent = None   # None = use built-in DB

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📊 SQL Analyst Agent")
    st.caption(f"`{config.LLM_PROVIDER}:{config.LLM_MODEL}` · {db.dialect}")

    if st.button("➕ New chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.turns = []
        st.rerun()

    # -- CSV upload
    st.divider()
    st.subheader("📂 Upload your own CSV")
    uploaded = st.file_uploader("Upload a CSV to query it", type=["csv"], label_visibility="collapsed")
    if uploaded is not None:
        if st.button("🔄 Load CSV into agent", use_container_width=True):
            with st.spinner(f"Loading `{uploaded.name}`…"):
                try:
                    result = load_csv_agent(uploaded.getvalue(), uploaded.name)
                    st.session_state.csv_agent = result
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.turns = []
                    st.success(f"✅ Loaded `{uploaded.name}` — now querying your CSV!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load CSV: {e}")
    if st.session_state.get("csv_agent"):
        if st.button("🗄️ Back to sample database", use_container_width=True):
            st.session_state.csv_agent = None
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.turns = []
            st.rerun()

    # -- Active data source indicator
    if st.session_state.get("csv_agent"):
        st.info("📂 Querying your uploaded CSV", icon="📂")
    else:
        # -- Example questions (only shown for sample DB)
        st.divider()
        st.subheader("💡 Try asking")
        for q in EXAMPLES:
            if st.button(q, use_container_width=True, key=f"ex-{q}"):
                st.session_state.pending = q

    # -- Query history
    if st.session_state.get("history"):
        st.divider()
        st.subheader("🕒 Query History")
        # Show newest first
        for entry in reversed(st.session_state.history[-20:]):
            ts = entry["timestamp"]
            rows = entry.get("row_count", "?")
            label = entry["question"]
            # Truncate long questions for display
            display = label if len(label) <= 38 else label[:35] + "…"
            if st.button(
                f"{display}",
                key=f"hist-{entry['id']}",
                help=f"🕒 {ts}  ·  {rows} rows — click to re-ask",
                use_container_width=True,
            ):
                st.session_state.pending = label

    # -- Schema viewer
    st.divider()
    active_db_view = st.session_state.csv_agent[0] if st.session_state.get("csv_agent") else db
    with st.expander(f"🗂️ Schema ({len(active_db_view.table_names)} tables)"):
        st.code(active_db_view.schema, language="text")

# ------------------------------------------------------------------ chat
st.header("Ask your database anything")
csv_active = st.session_state.get("csv_agent") is not None
if csv_active:
    _, _, csv_table = st.session_state.csv_agent
    st.info(f"📂 Querying uploaded CSV — table: `{csv_table}`")
else:
    st.caption(
        "Plain English in → validated SQL, results, a chart and an answer out. "
        "Errors are fed back to the agent so it can fix its own queries."
    )

# Pick the active agent (CSV or default) — defined once here, used below
active_agent = st.session_state.csv_agent[1] if csv_active else agent

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_result(turn)

question = st.chat_input("e.g. Which category had the highest profit margin last year?")
question = question or st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.status("Thinking…", expanded=True) as status:
            try:
                for update in active_agent.stream(initial_state(question), cfg, stream_mode="updates"):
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
                status.update(label="Done ✅", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"Agent error: {e}")
                st.stop()

        final = active_agent.get_state(cfg).values
        turn = {
            "id": len(st.session_state.turns),
            "question": question,
            **{k: final.get(k) for k in ("answer", "sql", "columns", "rows", "chart", "attempts")},
        }
        if final.get("cannot_answer") or (final.get("error") and not final.get("rows")):
            turn["columns"], turn["rows"] = [], []
        st.session_state.turns.append(turn)

        # Save to history panel
        st.session_state.history.append({
            "id": str(uuid.uuid4()),
            "question": question,
            "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
            "row_count": len(turn.get("rows") or []),
        })

        render_result(turn)
