"""Execution-accuracy evals.

    python -m evals.run_evals                 # all questions (requires API key)
    python -m evals.run_evals --only hard     # filter by difficulty
    python -m evals.run_evals --check-gold    # validate gold SQL offline (no API key)

A prediction is correct when it returns the same data as the gold query:
same number of rows, and every gold column's values appear as some column of
the prediction (order-insensitive, numbers rounded). This tolerates extra
columns, different aliases and different row order - the things that don't
change the answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from app import config
from app.db import Database
from app.few_shot import FewShotRetriever
from app.graph import build_graph, initial_state
from app.guardrails import validate_sql
from app.schema_rag import SchemaRetriever

HERE = Path(__file__).parent
DIFF_ORDER = ("easy", "medium", "hard", "refusal")


def _norm(v):
    if isinstance(v, float):
        return round(v, 2)
    return v


def _column_bags(columns, rows):
    return [Counter(_norm(r[i]) for r in rows) for i in range(len(columns))]


def results_match(gold: tuple, pred: tuple) -> bool:
    (g_cols, g_rows), (p_cols, p_rows) = gold, pred
    if len(g_rows) != len(p_rows):
        return False
    pred_bags = _column_bags(p_cols, p_rows)
    return all(bag in pred_bags for bag in _column_bags(g_cols, g_rows))


def check_gold_queries(cases: list[dict], db: Database) -> list[tuple[str, str]]:
    """Validate every non-null gold SQL query against guardrails and the DB."""
    failures: list[tuple[str, str]] = []
    for case in cases:
        gold_sql = case.get("gold_sql")
        if gold_sql is None:
            continue
        try:
            safe_sql = validate_sql(gold_sql, db.dialect, max_rows=10_000)
            _, rows = db.run(safe_sql, 10_000)
            if not rows:
                failures.append((case["id"], "gold SQL returned 0 rows"))
        except Exception as e:
            failures.append((case["id"], str(e)))
    return failures


def format_markdown_row(model: str, results: list[dict]) -> str:
    """Format a README-ready Markdown benchmark table row."""
    cells = [f"`{model}`"]
    for diff in DIFF_ORDER:
        subset = [r for r in results if r["difficulty"] == diff]
        if subset:
            c = sum(r["correct"] for r in subset)
            cells.append(f"{c}/{len(subset)} ({100 * c / len(subset):.0f}%)")
        else:
            cells.append("—")
    total = len(results)
    correct = sum(r["correct"] for r in results)
    cells.append(f"**{correct}/{total} ({100 * correct / max(total, 1):.1f}%)**")
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="easy | medium | hard | refusal")
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    parser.add_argument("--check-gold", action="store_true", help="validate gold SQL offline (no API key)")
    parser.add_argument("--out", default=str(HERE / "results.json"))
    args = parser.parse_args()

    cases = json.loads((HERE / "questions.json").read_text())
    if args.only:
        cases = [c for c in cases if c["difficulty"] == args.only]
    if args.limit is not None:
        cases = cases[: args.limit]

    db = Database(config.DATABASE_URL)

    if args.check_gold:
        failures = check_gold_queries(cases, db)
        n_sql = sum(1 for c in cases if c.get("gold_sql") is not None)
        if failures:
            for cid, err in failures:
                print(f"❌ {cid}: {err}")
            sys.exit(1)
        print(f"✅ All {n_sql} gold SQL queries passed guardrails and returned rows.")
        return

    retriever = SchemaRetriever(db, threshold=config.SCHEMA_RAG_THRESHOLD, top_k=config.SCHEMA_TOP_K)
    agent = build_graph(
        config.get_llm(),
        db,
        max_attempts=config.MAX_ATTEMPTS,
        max_rows=10_000,
        schema_retriever=retriever,
        few_shot_retriever=FewShotRetriever(),
    )

    results = []
    for case in cases:
        t0 = time.perf_counter()
        state = agent.invoke(initial_state(case["question"]))
        latency = time.perf_counter() - t0

        if case["gold_sql"] is None:
            ok = bool(state.get("cannot_answer"))
        elif state.get("cannot_answer") or state.get("error"):
            ok = False
        else:
            gold = db.run(case["gold_sql"], 10_000)
            ok = results_match(gold, (state["columns"], state["rows"]))

        results.append({
            "id": case["id"], "difficulty": case["difficulty"], "correct": ok,
            "attempts": state.get("attempts"), "latency_s": round(latency, 2),
            "sql": state.get("sql"), "error": state.get("error"),
        })
        print(f"{'✅' if ok else '❌'} [{case['difficulty']:<7}] {case['id']:<28} "
              f"attempts={state.get('attempts')}  {latency:5.1f}s")

    total = len(results)
    correct = sum(r["correct"] for r in results)
    model_name = f"{config.LLM_PROVIDER}:{config.LLM_MODEL}"
    print(f"\nExecution accuracy: {correct}/{total} = {100 * correct / max(total, 1):.1f}%")
    for diff in DIFF_ORDER:
        subset = [r for r in results if r["difficulty"] == diff]
        if subset:
            c = sum(r["correct"] for r in subset)
            print(f"  {diff:<8} {c}/{len(subset)}")
    retried = sum(1 for r in results if (r["attempts"] or 0) > 1)
    print(f"Questions that needed self-correction: {retried}")
    print(f"Avg latency: {sum(r['latency_s'] for r in results) / max(total, 1):.1f}s")
    print("\nREADME table row:")
    print(format_markdown_row(model_name, results))

    Path(args.out).write_text(json.dumps({
        "model": model_name,
        "accuracy": correct / max(total, 1),
        "results": results,
    }, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
