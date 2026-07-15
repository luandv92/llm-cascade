"""OpenRouter provider: free-tier (``:free`` suffix) models.

Free models are rate-limited upstream (expect occasional 429s), so this tries
each configured model in order and moves to the next on any error. Returns
``None`` only if every model fails or no API key is configured -- callers
treat that as "this tier had nothing, try the next one."
"""
from __future__ import annotations

import json
import os
import urllib.request

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Tried in order. Different providers per entry so rate limits are
# uncorrelated -- if one is saturated, the next usually isn't.
DEFAULT_FREE_MODELS: tuple[str, ...] = (
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
)


def free_models() -> list[str]:
    """The list of ``:free`` models to try, in order.

    ``LLM_CASCADE_OPENROUTER_MODEL`` pins a single model; the plural
    ``LLM_CASCADE_OPENROUTER_MODELS`` sets a comma-separated list. Either env
    var overrides the built-in default.
    """
    single = os.environ.get("LLM_CASCADE_OPENROUTER_MODEL")
    if single:
        return [single.strip()]
    raw = os.environ.get("LLM_CASCADE_OPENROUTER_MODELS")
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    return list(DEFAULT_FREE_MODELS)


def _api_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    return key.strip() if key else None


def _headers(key: str) -> dict:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    referer = os.environ.get("LLM_CASCADE_HTTP_REFERER")
    title = os.environ.get("LLM_CASCADE_APP_TITLE")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def complete(prompt: str, system: str | None = None, max_tokens: int | None = None,
             models: list[str] | None = None) -> dict | None:
    """Try each free model in order; return the first success.

    Returns ``{"text", "model", "input_tokens", "output_tokens"}``, or ``None``
    if there's no API key or every model in the list failed.
    """
    key = _api_key()
    if not key:
        return None
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    headers = _headers(key)
    for model in (models if models is not None else free_models()):
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens or 1500}
        req = urllib.request.Request(
            OPENROUTER_URL, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message", {}).get("content") or "").strip()
            if not text:
                continue
            usage = data.get("usage") or {}
            return {
                "text": text,
                "model": model,
                "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "output_tokens": int(usage.get("completion_tokens", 0) or 0),
            }
        except Exception:
            continue  # 429 / invalid slug / timeout -> try the next free model
    return None
