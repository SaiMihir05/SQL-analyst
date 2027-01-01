<div align="center">

# 📊 SQL Analyst Agent

**Ask your database questions in plain English. Get validated SQL, results, a chart and an answer.**

An agentic Text-to-SQL system built with **LangGraph** that writes SQL, checks it against safety guardrails,
runs it read-only, and **fixes its own mistakes** by reading the database error, all inside a chat UI.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/SaiMihir05/SQL-analyst/actions/workflows/ci.yml/badge.svg)

<!-- Record a 20-second GIF of the app and put it here: it's the most important part of the README -->
<!-- ![demo](docs/demo.gif) -->

</div>

---

## ✨ Features

| | |
|---|---|
| 🔁 **Self-correcting loop** | Failed queries (bad column, wrong join, syntax) are fed back to the LLM with the error, up to `MAX_ATTEMPTS` |
| 🛡️ **SQL guardrails** | Every query is **parsed into an AST** with `sqlglot`. Only single read-only `SELECT`s pass. `DROP`, `DELETE`, `PRAGMA`, `SELECT INTO`, stacked statements are blocked; a `LIMIT` is added automatically |
| 🔒 **Defense in depth** | Even if a query slipped through, SQLite is opened read-only and Postgres runs in a `READ ONLY` transaction with a statement timeout |
| 🧠 **Conversation memory** | LangGraph checkpointer keeps history, so follow-ups like *"now show that only for 2026"* work |
| 📈 **Auto charts** | Deterministic chart picker (line for time series, bar for categories) — no LLM call, no hallucinated columns |
| 🙅 **Knows its limits** | Questions the schema can't answer get a clear "can't answer" instead of made-up SQL |
| 🔌 **Model-agnostic** | Gemini, OpenAI, Claude, or a free local model via Ollama — a one-line `.env` change |
| ⚡ **Streaming answers** | Token-by-token answer streaming in the UI with a single LLM answer call per turn |
| 📂 **CSV upload** | Drop in any CSV and query it instantly in an in-memory SQLite database |
| 🕒 **History replay** | Persistent SQLite query history (`data/history.db`) with instant replay and one-click live re-run |
| 🌐 **REST API** | FastAPI service (`app/api.py`) with `/ask`, `/approve`, `/schema`, and `/health` endpoints |
| 🔎 **Schema RAG** | Zero-dependency BM25 + 1-hop foreign-key expansion for large databases (100+ tables) |
| 📚 **Few-shot SQL** | BM25-retrieved verified question → SQL examples injected dynamically for complex queries |
| 🛡️ **HITL approval** | Optional LangGraph `interrupt` pause before running expensive queries (`CROSS JOIN`, 3+ joins, `SELECT *` without `WHERE`) |
| 📏 **Evals** | Execution-accuracy benchmark over 20 easy → hard questions, including 2 refusal cases and offline gold-SQL validation |
| ✅ **Tested** | 88 tests run with scripted fake LLMs: no API key needed in CI |

## 🏗️ Architecture

```mermaid
flowchart LR
    Q([User question]) --> G[generate_sql<br/><i>LLM + schema + history</i>]
    G -- CANNOT_ANSWER --> A
    G --> V{validate<br/><i>sqlglot guardrails</i>}
    V -- blocked --> R{attempts left?}
    V -- ok --> E{execute<br/><i>read-only DB</i>}
    E -- DB error --> R
    R -- yes: error fed back --> G
    R -- no --> X[give_up]
    E -- rows --> A[answer<br/><i>LLM summary + chart</i>]
    A --> Z([Response])
    X --> Z
```

The graph lives in [`app/graph.py`](app/graph.py). State is a typed dict; chat history uses LangGraph's
`add_messages` reducer and a checkpointer, so each `thread_id` is an independent conversation.

**Why these design choices?**
- **Parse, don't regex.** Regex blocklists (`if "DROP" in sql`) are easy to bypass. An AST check catches forbidden nodes anywhere, including inside CTEs and subqueries.
- **Schema with sample rows.** Showing 3 real rows per table tells the model how dates, statuses and booleans are actually stored — a big accuracy win for little prompt cost.
- **Errors are the best prompt.** The database's own error message ("no such column: prime") is the most precise feedback the model can get.
- **Keep the LLM out of what code can do.** Chart selection and safety are deterministic; the LLM only writes SQL and prose.

## 🚀 Quickstart

```bash
git clone https://github.com/SaiMihir05/SQL-analyst.git
cd sql-analyst-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # add your GOOGLE_API_KEY (free at aistudio.google.com)
python scripts/seed_db.py   # creates data/shop.db
streamlit run streamlit_app.py
```

Or with Docker:

```bash
cp .env.example .env   # add your key
docker compose up --build
# open http://localhost:8501
```

Prefer the terminal or a REST API?

```bash
python -m app.cli "Top 5 products by revenue"
python -m app.cli --json "Count orders by status"
python -m app.cli --schema     # inspect database schema
python -m app.cli              # interactive chat

uvicorn app.api:app --reload   # REST API: POST /ask, POST /approve, GET /schema, GET /health
```

## 🗄️ Sample database

`scripts/seed_db.py` generates a realistic Indian e-commerce dataset (deterministic seed):

| Table | Rows | Notes |
|---|---|---|
| `customers` | 600 | 12 cities, prime membership flag |
| `products` | 38 | 6 categories, price **and** cost (so you can ask about profit) |
| `orders` | 4,000 | Jan 2024 – Jun 2026, growth trend, **Diwali spikes** in Oct/Nov |
| `order_items` | ~6,700 | quantity, discounted unit price |
| `reviews` | ~1,200 | 1–5 star ratings |

**Questions to try:** *"Monthly revenue trend"*, *"Which category has the best profit margin?"*,
*"Cancellation rate by payment method"*, *"How much of our sales come from the festive season?"*,
then a follow-up like *"same thing but only for Bengaluru"*.

**Use your own data:** point `DATABASE_URL` at any SQLite or Postgres database. The schema is introspected automatically.

## 📏 Evaluation

```bash
python -m evals.run_evals --check-gold   # validate all gold SQL offline (no API key)
python -m evals.run_evals                # run all 20 benchmark questions
python -m evals.run_evals --only hard    # filter by difficulty
```

A prediction counts as correct when it returns the **same data** as a hand-written gold query
(order-insensitive, extra columns allowed, numbers rounded). The script reports accuracy per difficulty,
how many questions needed self-correction, latency, and a README-ready Markdown row, and writes `evals/results.json`.

| Model | Easy | Medium | Hard | Refusal | Overall |
|---|---|---|---|---|---|
| _run it and fill this in_ | | | | | |

> 💡 Comparing two models (e.g. Gemini Flash vs a local Qwen) in this table is a great addition to the README.

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Graph tests use LangChain's `FakeListChatModel` to script the LLM, covering the happy path, self-correction after a
bad column, guardrail blocks, giving up after max attempts, refusals, and multi-turn memory.

## 📁 Project structure

```
├── app/
│   ├── graph.py        # LangGraph agent: nodes, routing, self-correction loop, streaming
│   ├── guardrails.py   # AST-based SQL safety validation (sqlglot)
│   ├── db.py           # read-only DB access + schema introspection
│   ├── csv_loader.py   # in-memory SQLite loader for uploaded CSV files
│   ├── history.py      # persistent SQLite store for query history & instant replay
│   ├── api.py          # FastAPI REST service (/ask, /approve, /schema, /health)
│   ├── schema_rag.py   # BM25 + FK-expansion retriever for large DBs (100+ tables)
│   ├── few_shot.py     # BM25 retriever over verified question -> SQL examples
│   ├── charts.py       # deterministic chart selection (bar, line, scatter, pie)
│   ├── prompts.py      # prompt templates
│   ├── config.py       # env config + LLM factory
│   └── cli.py          # terminal interface (--json, --schema, interactive)
├── streamlit_app.py    # chat UI with streaming, CSV upload, HITL approval, and history replay
├── scripts/seed_db.py  # sample database generator
├── evals/              # 20-question execution-accuracy benchmark + offline validator
├── tests/              # 88-test pytest suite (no API key needed)
└── Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## 🗺️ Roadmap

| Day | Focus | Status |
|-----|-------|--------|
| Day 1 | Git setup, CI fixes, pie chart support, Streamlit deprecation fixes | ✅ Done |
| Day 2 | System architecture diagram (Excalidraw) | ✅ Done |
| Day 3 | Query history sidebar with instant replay & live re-run | ✅ Done |
| Day 4 | Streaming LLM answer tokens (single LLM call per turn) | ✅ Done |
| Day 5 | CSV upload — query your own data (hardened loader + tests) | ✅ Done |
| Day 6 | Expand evals (20 cases + `--check-gold`); run live benchmark to fill table | 🟡 Ready to run |
| Day 7 | Schema RAG for large databases (100+ tables, BM25 + FK expansion) | ✅ Done |

Longer-term ideas:
- [x] Human-in-the-loop approval for expensive queries (LangGraph `interrupt`)
- [x] Few-shot examples retrieved from a library of verified question → SQL pairs
- [ ] LangSmith dataset + online evals

## 📄 License

MIT
