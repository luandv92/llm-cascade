"""OpenRouter provider tests -- `urllib.request.urlopen` is mocked; nothing hits
the real API."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from llm_cascade.providers import openrouter_provider as orp


def _response(payload: dict):
    m = MagicMock()
    m.read.return_value = json.dumps(payload).encode("utf-8")
    m.__enter__.return_value = m
    m.__exit__.return_value = False
    return m


def test_no_api_key_returns_none(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert orp.complete("hello") is None


def test_success_first_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    payload = {"choices": [{"message": {"content": "hi there"}}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 7}}
    with patch("urllib.request.urlopen", return_value=_response(payload)) as mocked:
        result = orp.complete("hello", models=["model-a:free", "model-b:free"])
    assert result == {"text": "hi there", "model": "model-a:free",
                       "input_tokens": 5, "output_tokens": 7}
    assert mocked.call_count == 1


def test_429_rotates_to_next_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    payload = {"choices": [{"message": {"content": "second model answered"}}], "usage": {}}
    state = {"calls": 0}

    def _side_effect(req, timeout=90):
        state["calls"] += 1
        if state["calls"] == 1:
            raise Exception("HTTP Error 429: Too Many Requests")
        return _response(payload)

    with patch("urllib.request.urlopen", side_effect=_side_effect):
        result = orp.complete("hello", models=["model-a:free", "model-b:free"])
    assert result["text"] == "second model answered"
    assert result["model"] == "model-b:free"
    assert state["calls"] == 2


def test_all_models_fail_returns_none(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    with patch("urllib.request.urlopen", side_effect=Exception("boom")):
        result = orp.complete("hello", models=["model-a:free", "model-b:free"])
    assert result is None


def test_empty_content_is_treated_as_failure_and_rotates(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    empty_payload = {"choices": [{"message": {"content": ""}}], "usage": {}}
    good_payload = {"choices": [{"message": {"content": "real answer"}}], "usage": {}}
    responses = [_response(empty_payload), _response(good_payload)]

    with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: responses.pop(0)):
        result = orp.complete("hello", models=["model-a:free", "model-b:free"])
    assert result["text"] == "real answer"
    assert result["model"] == "model-b:free"


def test_free_models_env_single_override(monkeypatch):
    monkeypatch.setenv("LLM_CASCADE_OPENROUTER_MODEL", "custom/model:free")
    assert orp.free_models() == ["custom/model:free"]


def test_free_models_env_list_override(monkeypatch):
    monkeypatch.delenv("LLM_CASCADE_OPENROUTER_MODEL", raising=False)
    monkeypatch.setenv("LLM_CASCADE_OPENROUTER_MODELS", "a/one:free, b/two:free")
    assert orp.free_models() == ["a/one:free", "b/two:free"]


def test_free_models_default_when_no_env():
    assert orp.free_models() == list(orp.DEFAULT_FREE_MODELS)


def test_headers_include_referer_and_title_when_set(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("LLM_CASCADE_HTTP_REFERER", "https://example.com")
    monkeypatch.setenv("LLM_CASCADE_APP_TITLE", "My App")
    payload = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
    captured = {}

    def _side_effect(req, timeout=90):
        captured["headers"] = {k.lower(): v for k, v in dict(req.headers).items()}
        return _response(payload)

    with patch("urllib.request.urlopen", side_effect=_side_effect):
        orp.complete("hello", models=["model-a:free"])
    assert captured["headers"]["http-referer"] == "https://example.com"
    assert captured["headers"]["x-title"] == "My App"


def test_headers_omit_referer_and_title_when_unset(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.delenv("LLM_CASCADE_HTTP_REFERER", raising=False)
    monkeypatch.delenv("LLM_CASCADE_APP_TITLE", raising=False)
    payload = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
    captured = {}

    def _side_effect(req, timeout=90):
        captured["headers"] = {k.lower(): v for k, v in dict(req.headers).items()}
        return _response(payload)

    with patch("urllib.request.urlopen", side_effect=_side_effect):
        orp.complete("hello", models=["model-a:free"])
    assert "http-referer" not in captured["headers"]
    assert "x-title" not in captured["headers"]
