"""End-to-end router.route()/complete()/complete_json() tests. All three
providers are mocked -- no real network calls to Ollama, OpenRouter, or
Anthropic happen here."""
from __future__ import annotations

import pytest

from llm_cascade import router
from llm_cascade.providers import anthropic_provider, local_provider, openrouter_provider


def test_trivial_tier_uses_local_only(monkeypatch):
    monkeypatch.setattr(local_provider, "generate",
                         lambda prompt, model=None, system=None, **kw: "local answer")
    result = router.route("trivial", "hello")
    assert result.text == "local answer"
    assert result.tier == "trivial"
    assert result.model == "local:ollama"
    assert result.cost_usd == 0.0


def test_local_tier_uses_ollama_when_up(monkeypatch):
    monkeypatch.setattr(local_provider, "is_up", lambda: True)
    monkeypatch.setattr(local_provider, "generate", lambda *a, **kw: "ollama answer")
    result = router.route("classify", "hello")  # "classify" defaults to tier "local"
    assert result.tier == "local"
    assert result.text == "ollama answer"
    assert result.cost_usd == 0.0


def test_local_tier_falls_back_to_openrouter_when_ollama_down(monkeypatch):
    # no_local_ollama autouse fixture already makes is_up() return False
    monkeypatch.setattr(openrouter_provider, "complete",
                         lambda *a, **kw: {"text": "free cloud answer", "model": "model-a:free",
                                           "input_tokens": 1, "output_tokens": 2})
    result = router.route("classify", "hello")
    assert result.tier == "local"
    assert result.text == "free cloud answer"
    assert result.cost_usd == 0.0
    assert result.model == "openrouter:model-a:free"


def test_local_tier_falls_back_to_paid_when_everything_free_fails(monkeypatch):
    monkeypatch.setattr(openrouter_provider, "complete", lambda *a, **kw: None)
    monkeypatch.setattr(anthropic_provider, "complete",
                         lambda *a, **kw: {"text": "paid answer", "model": "claude-sonnet-5",
                                           "input_tokens": 10, "output_tokens": 20})
    result = router.route("classify", "hello")
    assert result.text == "paid answer"
    assert result.cost_usd > 0
    assert result.model == "claude-sonnet-5"


def test_light_tier_skips_openrouter_unless_env_opt_in(monkeypatch):
    monkeypatch.delenv("LLM_CASCADE_LIGHT_FREE", raising=False)
    called = {"openrouter": False}

    def _or_complete(*a, **kw):
        called["openrouter"] = True
        return None

    monkeypatch.setattr(openrouter_provider, "complete", _or_complete)
    monkeypatch.setattr(anthropic_provider, "complete",
                         lambda *a, **kw: {"text": "sonnet answer", "model": "claude-sonnet-5",
                                           "input_tokens": 1, "output_tokens": 1})
    result = router.route("rewrite", "hello")
    assert result.tier == "light"
    assert called["openrouter"] is False
    assert result.text == "sonnet answer"


def test_light_tier_tries_openrouter_when_opted_in(monkeypatch):
    monkeypatch.setenv("LLM_CASCADE_LIGHT_FREE", "1")
    monkeypatch.setattr(openrouter_provider, "complete",
                         lambda *a, **kw: {"text": "free light answer", "model": "model-a:free",
                                           "input_tokens": 1, "output_tokens": 1})
    result = router.route("rewrite", "hello")
    assert result.text == "free light answer"
    assert result.cost_usd == 0.0


def test_heavy_tier_goes_straight_to_paid_opus(monkeypatch):
    seen = {}

    def _claude_complete(prompt, system, model_id, thinking, effort, max_tokens, fallback_id):
        seen["model_id"] = model_id
        seen["thinking"] = thinking
        return {"text": "deep answer", "model": model_id, "input_tokens": 100, "output_tokens": 200}

    monkeypatch.setattr(anthropic_provider, "complete", _claude_complete)
    result = router.route("code", "hello")
    assert result.tier == "heavy"
    assert seen["model_id"] == "claude-opus-4-8"
    assert seen["thinking"] == "adaptive"
    assert result.cost_usd > 0


def test_no_free_cloud_kill_switch_disables_openrouter(monkeypatch):
    monkeypatch.setenv("LLM_CASCADE_NO_FREE_CLOUD", "1")
    called = {"openrouter": False}

    def _or_complete(*a, **kw):
        called["openrouter"] = True
        return {"text": "should not be used", "model": "model-a:free",
                "input_tokens": 1, "output_tokens": 1}

    monkeypatch.setattr(openrouter_provider, "complete", _or_complete)
    monkeypatch.setattr(anthropic_provider, "complete",
                         lambda *a, **kw: {"text": "paid answer", "model": "claude-sonnet-5",
                                           "input_tokens": 1, "output_tokens": 1})
    result = router.route("classify", "hello")  # tier "local": cheap_cloud=True normally
    assert called["openrouter"] is False
    assert result.text == "paid answer"


def test_paid_api_down_degrades_to_free_cloud(monkeypatch):
    def _raise(*a, **kw):
        raise RuntimeError("no credits left")

    monkeypatch.setattr(anthropic_provider, "complete", _raise)
    monkeypatch.setattr(openrouter_provider, "complete",
                         lambda *a, **kw: {"text": "degraded free answer", "model": "model-a:free",
                                           "input_tokens": 1, "output_tokens": 1})
    result = router.route("code", "hello")  # heavy tier: doesn't try openrouter first normally
    assert result.text == "degraded free answer"
    assert result.cost_usd == 0.0


def test_paid_and_free_both_down_degrades_to_local(monkeypatch):
    def _raise(*a, **kw):
        raise RuntimeError("down")

    monkeypatch.setattr(anthropic_provider, "complete", _raise)
    monkeypatch.setattr(openrouter_provider, "complete", lambda *a, **kw: None)
    monkeypatch.setattr(local_provider, "is_up", lambda: True)
    monkeypatch.setattr(local_provider, "generate", lambda *a, **kw: "last resort local answer")
    result = router.route("code", "hello")
    assert result.text == "last resort local answer"
    assert result.cost_usd == 0.0


def test_everything_down_raises(monkeypatch):
    def _raise(*a, **kw):
        raise RuntimeError("down")

    monkeypatch.setattr(anthropic_provider, "complete", _raise)
    monkeypatch.setattr(openrouter_provider, "complete", lambda *a, **kw: None)
    with pytest.raises(RuntimeError):
        router.route("code", "hello")


def test_complete_returns_text_only(monkeypatch):
    monkeypatch.setattr(local_provider, "generate", lambda *a, **kw: "plain text")
    text = router.complete("hello", task="trivial")
    assert text == "plain text"


def test_complete_json_parses_fenced_object(monkeypatch):
    monkeypatch.setattr(local_provider, "is_up", lambda: True)
    monkeypatch.setattr(local_provider, "generate",
                         lambda *a, **kw: '```json\n{"a": 1, "b": "two"}\n```')
    data = router.complete_json("hello", task="extract")
    assert data == {"a": 1, "b": "two"}


def test_complete_json_parses_plain_object_with_surrounding_text(monkeypatch):
    monkeypatch.setattr(local_provider, "is_up", lambda: True)
    monkeypatch.setattr(local_provider, "generate",
                         lambda *a, **kw: 'Sure, here you go: {"ok": true} thanks!')
    data = router.complete_json("hello", task="extract")
    assert data == {"ok": True}
