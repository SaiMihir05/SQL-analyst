<div align="center">

# 📊 SQL Analyst Agent

**Ask your database questions in plain English. Get validated SQL, results, a chart and an answer.**

An agentic Text-to-SQL system built with **LangGraph** that writes SQL, checks it against safety guardrails,
runs it read-only, and **fixes its own mistakes** by reading the database error, all inside a chat UI.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/SaiMihir05/sql-analyst-agent/actions/workflows/ci.yml/badge.svg)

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
| 📏 **Evals** | Execution-accuracy benchmark over 15 easy → hard questions, including a refusal case |
| ✅ **Tested** | 28 tests run with a scripted fake LLM: no API key needed in CI |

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
git clone https://github.com/SaiMihir05/sql-analyst-agent.git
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

Prefer the terminal?

```bash
python -m app.cli "Top 5 products by revenue"
python -m app.cli          # interactive chat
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
python -m evals.run_evals           # all questions
python -m evals.run_evals --only hard
```

A prediction counts as correct when it returns the **same data** as a hand-written gold query
(order-insensitive, extra columns allowed, numbers rounded). The script reports accuracy per difficulty,
how many questions needed self-correction, and latency, and writes `evals/results.json`.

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
│   ├── graph.py        # LangGraph agent: nodes, routing, self-correction loop
│   ├── guardrails.py   # AST-based SQL safety validation
│   ├── db.py           # read-only DB access + schema introspection
│   ├── charts.py       # deterministic chart selection
│   ├── prompts.py      # prompt templates
│   ├── config.py       # env config + LLM factory
│   └── cli.py          # terminal interface
├── streamlit_app.py    # chat UI with live agent steps
├── scripts/seed_db.py  # sample database generator
├── evals/              # execution-accuracy benchmark
├── tests/              # pytest suite (no API key needed)
└── Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## 🗺️ Roadmap

| Day | Focus | Status |
|-----|-------|--------|
| Day 1 | Git setup, CI fixes, pie chart support, Streamlit deprecation fixes | ✅ Done |
| Day 2 | System architecture diagram (Excalidraw) | 🔜 |
| Day 3 | Query history sidebar with replay | 🔜 |
| Day 4 | Streaming LLM answer tokens | 🔜 |
| Day 5 | CSV upload — query your own data | 🔜 |
| Day 6 | Run evals, fill benchmark table | 🔜 |
| Day 7 | Schema RAG for large databases (100+ tables) | 🔜 |

Longer-term ideas:
- [ ] Human-in-the-loop approval for expensive queries (LangGraph `interrupt`)
- [ ] Few-shot examples retrieved from a library of verified question → SQL pairs
- [ ] LangSmith dataset + online evals

## 📄 License

MIT
