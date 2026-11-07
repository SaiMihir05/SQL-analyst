"""Execution-accuracy evals.

    python -m evals.run_evals                 # all questions
    python -m evals.run_evals --only hard     # filter by difficulty

A prediction is correct when it returns the same data as the gold query:
same number of rows, and every gold column's values appear as some column of
the prediction (order-insensitive, numbers rounded). This tolerates extra
columns, different aliases and different row order - the things that don't
change the answer.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from app import config
from app.db import Database
from app.graph import build_graph, initial_state

HERE = Path(__file__).parent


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="easy | medium | hard | refusal")
    parser.add_argument("--out", default=str(HERE / "results.json"))
    args = parser.parse_args()

    cases = json.loads((HERE / "questions.json").read_text())
    if args.only:
        cases = [c for c in cases if c["difficulty"] == args.only]

    db = Database(config.DATABASE_URL)
    agent = build_graph(config.get_llm(), db, max_attempts=config.MAX_ATTEMPTS, max_rows=10_000)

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
        print(f"{'✅' if ok else '❌'} [{case['difficulty']:<7}] {case['id']:<24} "
              f"attempts={state.get('attempts')}  {latency:5.1f}s")

    total = len(results)
    correct = sum(r["correct"] for r in results)
    print(f"\nExecution accuracy: {correct}/{total} = {100 * correct / max(total, 1):.1f}%")
    by_diff = Counter(r["difficulty"] for r in results)
    for diff, n in by_diff.items():
        c = sum(r["correct"] for r in results if r["difficulty"] == diff)
        print(f"  {diff:<8} {c}/{n}")
    retried = sum(1 for r in results if (r["attempts"] or 0) > 1)
    print(f"Questions that needed self-correction: {retried}")
    print(f"Avg latency: {sum(r['latency_s'] for r in results) / max(total, 1):.1f}s")

    Path(args.out).write_text(json.dumps({
        "model": f"{config.LLM_PROVIDER}:{config.LLM_MODEL}",
        "accuracy": correct / max(total, 1),
        "results": results,
    }, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
