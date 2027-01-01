"""Tests for the CLI interface (--schema, --json, single question)."""

from __future__ import annotations

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.cli import main


def test_cli_schema_flag_prints_schema(db, capsys):
    main(["--schema"], db=db)
    out = capsys.readouterr().out
    assert "TABLE customers" in out
    assert "TABLE orders" in out


def test_cli_json_flag_outputs_structured_result(db, capsys):
    llm = FakeListChatModel(responses=[
        "```sql\nSELECT COUNT(*) AS n FROM customers\n```",
        "600 customers.",
    ])
    main(["--json", "How many customers?"], db=db, llm=llm)
    payload = json.loads(capsys.readouterr().out)
    assert payload["question"] == "How many customers?"
    assert payload["rows"] == [[600]]
    assert payload["answer"] == "600 customers."
    assert payload["attempts"] == 1
