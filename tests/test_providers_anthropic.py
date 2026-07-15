"""Anthropic provider tests -- the `anthropic` SDK is faked via `sys.modules`
(see the `fake_anthropic` fixture in conftest.py), so no network calls happen
and the real package need not be installed."""
from __future__ import annotations

import sys

import pytest

from llm_cascade.providers import anthropic_provider as ap


def test_missing_api_key_raises_clear_error(monkeypatch, fake_anthropic):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        ap.complete("hi", None, "claude-sonnet-5", "off", "low", 100)


def test_missing_sdk_gives_actionable_install_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # simulate the SDK not being installed
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setattr(ap, "_client", None)
    with pytest.raises(RuntimeError, match=r"pip install llm-cascade\[anthropic\]"):
        ap.complete("hi", None, "claude-sonnet-5", "off", "low", 100)


def test_success_returns_text_and_usage(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(fake_anthropic.Message("hello world", 12, 34))
    result = ap.complete("hi", None, "claude-sonnet-5", "off", "low", 100)
    assert result == {"text": "hello world", "model": "claude-sonnet-5",
                       "input_tokens": 12, "output_tokens": 34}


def test_overload_falls_back_to_fallback_model(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(Exception("Error: 529 overloaded_error"))
    fake_anthropic.responses.append(fake_anthropic.Message("fallback answer"))
    result = ap.complete("hi", None, "claude-opus-4-8", "adaptive", "high", 100,
                          fallback_model_id="claude-sonnet-5")
    assert result["text"] == "fallback answer"
    assert result["model"] == "claude-sonnet-5"


def test_overload_without_fallback_propagates(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(Exception("529 overloaded_error"))
    with pytest.raises(Exception, match="overloaded_error"):
        ap.complete("hi", None, "claude-opus-4-8", "adaptive", "high", 100)


def test_non_overload_error_propagates(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(ValueError("totally unrelated bug"))
    with pytest.raises(ValueError):
        ap.complete("hi", None, "claude-sonnet-5", "off", "low", 100,
                     fallback_model_id="claude-haiku-4-5")


def test_streaming_used_for_large_max_tokens(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(fake_anthropic.Message("long answer"))
    result = ap.complete("hi", None, "claude-opus-4-8", "adaptive", "high", 9000)
    assert result["text"] == "long answer"
    kind, _kwargs = fake_anthropic.calls[0]
    assert kind == "stream"


def test_create_used_for_small_max_tokens(monkeypatch, fake_anthropic):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    fake_anthropic.responses.append(fake_anthropic.Message("short answer"))
    ap.complete("hi", None, "claude-sonnet-5", "off", "low", 500)
    kind, _kwargs = fake_anthropic.calls[0]
    assert kind == "create"


def test_is_overload_detects_known_markers():
    assert ap.is_overload(Exception("HTTP 529"))
    assert ap.is_overload(Exception("rate_limit_error: slow down"))
    assert not ap.is_overload(Exception("KeyError: 'foo'"))
