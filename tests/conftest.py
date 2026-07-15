"""Shared test fixtures.

Every test in this suite is hermetic: no real network calls (Ollama,
OpenRouter, Anthropic) and no accidental reads of the developer's own
``~/.llm_cascade`` config or log file.
"""
from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Clean environment for every test: no leaked API keys, a config path that
    doesn't exist (so built-in defaults apply), and a scratch log path."""
    for var in (
        "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "OPENROUTER_API_KEY",
        "LLM_CASCADE_CONFIG", "LLM_CASCADE_LOG_PATH", "LLM_CASCADE_NO_FREE_CLOUD",
        "LLM_CASCADE_LIGHT_FREE", "LLM_CASCADE_HTTP_REFERER", "LLM_CASCADE_APP_TITLE",
        "LLM_CASCADE_OPENROUTER_MODEL", "LLM_CASCADE_OPENROUTER_MODELS",
        "LLM_CASCADE_OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(tmp_path / "does-not-exist.toml"))
    monkeypatch.setenv("LLM_CASCADE_LOG_PATH", str(tmp_path / "log.jsonl"))
    yield


@pytest.fixture(autouse=True)
def no_local_ollama(monkeypatch):
    """Ollama is assumed unreachable unless a test explicitly says otherwise --
    keeps tests from ever attempting a real localhost:11434 connection."""
    from llm_cascade.providers import local_provider
    monkeypatch.setattr(local_provider, "is_up", lambda: False)


@pytest.fixture
def fake_anthropic(monkeypatch):
    """Install a fake `anthropic` module into `sys.modules` so
    `from anthropic import Anthropic` succeeds without the real SDK installed,
    and expose a way to script its behavior.

    Usage:
        fake_anthropic.responses.append(fake_anthropic.Message("hello", 10, 20))
        fake_anthropic.responses.append(RuntimeError("529 overloaded"))
    Each entry in `responses` is consumed (in order) by the next
    `messages.create`/`messages.stream` call; exceptions are raised instead of
    returned. `calls` records every ("create"|"stream", kwargs) invocation.
    """

    class Usage:
        def __init__(self, input_tokens=10, output_tokens=20):
            self.input_tokens = input_tokens
            self.output_tokens = output_tokens

    class TextBlock:
        def __init__(self, text):
            self.type = "text"
            self.text = text

    class Message:
        def __init__(self, text="mock response", input_tokens=10, output_tokens=20):
            self.content = [TextBlock(text)]
            self.usage = Usage(input_tokens, output_tokens)

    class StreamCtx:
        def __init__(self, message):
            self._message = message

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def get_final_message(self):
            return self._message

    responses: list = []
    calls: list = []

    def _next_response():
        if not responses:
            return Message("default mock response")
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            return Message(item)
        return item  # already a Message instance

    class Messages:
        def create(self, **kwargs):
            calls.append(("create", kwargs))
            return _next_response()

        def stream(self, **kwargs):
            calls.append(("stream", kwargs))
            return StreamCtx(_next_response())

    class Anthropic:
        def __init__(self, api_key=None):
            self.api_key = api_key
            self.messages = Messages()

    fake_module = types.ModuleType("anthropic")
    fake_module.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    # anthropic_provider caches a client in a module-level global; reset it so
    # each test builds a fresh Anthropic() from the fake module above.
    from llm_cascade.providers import anthropic_provider
    monkeypatch.setattr(anthropic_provider, "_client", None)

    return types.SimpleNamespace(module=fake_module, responses=responses, calls=calls,
                                  Message=Message)
