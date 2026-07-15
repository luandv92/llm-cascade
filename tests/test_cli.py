"""CLI tests via capsys. Providers are mocked so no network calls happen."""
from __future__ import annotations

import json

from llm_cascade import cli
from llm_cascade.providers import local_provider


def test_routes_flag_prints_table(capsys):
    rc = cli.main(["--routes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "trivial" in out
    assert "heavy" in out
    assert "code" in out


def test_routes_json_flag(capsys):
    rc = cli.main(["--routes", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["code"] == "heavy"


def test_stats_flag_prints_json(capsys):
    rc = cli.main(["--stats"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data == {"paid_calls": 0, "free_calls": 0, "total_cost_usd": 0.0, "by_model": {}}


def test_no_prompt_errors(capsys):
    rc = cli.main([])
    assert rc == 2
    err = capsys.readouterr().err
    assert "no prompt" in err


def test_prompt_runs_completion(monkeypatch, capsys):
    monkeypatch.setattr(local_provider, "generate", lambda *a, **kw: "cli answer")
    rc = cli.main(["hello", "world", "--task", "trivial"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cli answer" in out
    assert "trivial" in out


def test_prompt_json_output(monkeypatch, capsys):
    monkeypatch.setattr(local_provider, "generate", lambda *a, **kw: "cli answer")
    cli.main(["hello", "--task", "trivial", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["text"] == "cli answer"
    assert data["tier"] == "trivial"
    assert data["cost_usd"] == 0.0
