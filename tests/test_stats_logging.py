"""Tests for the savings ledger (`_log_call` / `stats`), using tmp_path +
monkeypatch for the log path -- no real disk state outside the test sandbox
is ever touched."""
from __future__ import annotations

import json

from llm_cascade import router


def test_stats_empty_when_no_log():
    result = router.stats()
    assert result == {"paid_calls": 0, "free_calls": 0, "total_cost_usd": 0.0, "by_model": {}}


def test_log_call_appends_jsonl_and_stats_aggregates(tmp_path, monkeypatch):
    log_path = tmp_path / "custom-log.jsonl"
    monkeypatch.setenv("LLM_CASCADE_LOG_PATH", str(log_path))

    router._log_call("openrouter:model-a:free", 10, 20, 0.0)
    router._log_call("claude-sonnet-5", 100, 200, 1.234)
    router._log_call("claude-sonnet-5", 50, 60, 0.456)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["model"] == "openrouter:model-a:free"
    assert first["cost_usd"] == 0.0
    assert "ts" in first

    result = router.stats()
    assert result["free_calls"] == 1
    assert result["paid_calls"] == 2
    assert result["total_cost_usd"] == round(1.234 + 0.456, 4)
    assert result["by_model"]["claude-sonnet-5"] == 2
    assert result["by_model"]["openrouter:model-a:free"] == 1


def test_log_call_creates_parent_directory(tmp_path, monkeypatch):
    nested = tmp_path / "nested" / "dir" / "log.jsonl"
    monkeypatch.setenv("LLM_CASCADE_LOG_PATH", str(nested))
    router._log_call("claude-sonnet-5", 1, 1, 0.01)
    assert nested.exists()


def test_stats_ignores_malformed_lines(tmp_path, monkeypatch):
    log_path = tmp_path / "log.jsonl"
    monkeypatch.setenv("LLM_CASCADE_LOG_PATH", str(log_path))
    log_path.write_text("not json\n" + json.dumps({"model": "x", "cost_usd": 0.5}) + "\n",
                         encoding="utf-8")
    result = router.stats()
    assert result["paid_calls"] == 1
    assert result["total_cost_usd"] == 0.5
