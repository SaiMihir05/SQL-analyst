# Contributing to SQL Analyst Agent

Thanks for your interest! This project is a learning-focused build — contributions, issues and suggestions are welcome.

## Quick setup

```bash
git clone https://github.com/SaiMihir05/sql-analyst-agent.git
cd sql-analyst-agent
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements-dev.txt
cp .env.example .env          # add your GOOGLE_API_KEY
python scripts/seed_db.py
```

## Run tests (no API key needed)

```bash
pytest -q
```

## Run the app

```bash
streamlit run streamlit_app.py
```

## Code style

```bash
ruff check .
ruff format .
```

## Project layout

```
app/          → agent logic (graph, guardrails, db, charts, prompts, config)
streamlit_app.py → chat UI
scripts/      → database seeding
evals/        → benchmark questions and runner
tests/        → pytest suite (fake LLM, no API key)
docs/         → architecture diagrams
```

## Day-by-day roadmap

See [README.md](README.md#roadmap) for the planned improvements.

