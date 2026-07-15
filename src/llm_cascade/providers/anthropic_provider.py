"""Anthropic provider: the paid, top-of-cascade tier.

The ``anthropic`` SDK is imported lazily (only when this tier is actually
used) so the library has zero required dependencies. Install it with
``pip install llm-cascade[anthropic]``.
"""
from __future__ import annotations

import os

# Model families that accept adaptive-thinking + effort params. Anything else
# (e.g. Haiku) gets a plain call with no extra body.
_ADAPTIVE_MODELS = {"claude-opus-4-8", "claude-sonnet-5"}

_OVERLOAD_MARKERS = (
    "rate_limit", "overloaded", "quota", "529", "503", "capacity",
    "too many requests", "model_not_available",
)

_client = None


def _api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
    return key.strip() if key else None


def get_client():
    """Lazily construct (and cache) the Anthropic client.

    Raises a clear, actionable `RuntimeError` if the SDK isn't installed or no
    API key is configured, instead of letting an SDK-internal error surface.
    """
    global _client
    if _client is None:
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise RuntimeError(
                "The 'anthropic' package is required for paid completions. "
                "Install it with: pip install llm-cascade[anthropic]"
            ) from e
        key = _api_key()
        if not key:
            raise RuntimeError(
                "Missing ANTHROPIC_API_KEY (set the environment variable, or "
                "CLAUDE_API_KEY as an alias)."
            )
        _client = Anthropic(api_key=key)
    return _client


def is_overload(error: Exception) -> bool:
    """Heuristic: does this exception look like a transient overload (as
    opposed to a real bug), i.e. worth retrying against the fallback model?"""
    message = str(error).lower()
    return any(marker in message for marker in _OVERLOAD_MARKERS)


def _extra_body(model_id: str, thinking: str, effort: str | None) -> dict:
    """Adaptive-thinking / effort params, sent via `extra_body` so this works
    across SDK versions. Only the adaptive-thinking model family accepts them."""
    if model_id not in _ADAPTIVE_MODELS:
        return {}
    body: dict = {}
    if thinking == "adaptive":
        body["thinking"] = {"type": "adaptive"}
    elif thinking == "off":
        body["thinking"] = {"type": "disabled"}
    if effort:
        body["output_config"] = {"effort": effort}
    return body


def _text(message) -> str:
    """Concatenate only the text content blocks (skip thinking/tool blocks)."""
    return "".join(
        getattr(block, "text", "") for block in message.content
        if getattr(block, "type", None) == "text"
    ).strip()


def complete(prompt: str, system: str | None, model_id: str, thinking: str,
             effort: str | None, max_tokens: int,
             fallback_model_id: str | None = None) -> dict:
    """Call the given model; on overload, retry once against `fallback_model_id`.

    Returns ``{"text", "model", "input_tokens", "output_tokens"}``. Non-overload
    errors, and overload errors with no fallback configured, propagate to the
    caller (the router decides whether to degrade to a free tier).
    """
    client = get_client()
    base = {"model": model_id, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    if system:
        base["system"] = system

    def _call(mid: str):
        kwargs = {**base, "model": mid}
        extra_body = _extra_body(mid, thinking, effort)
        # Streaming for large outputs avoids client-side HTTP timeouts.
        if max_tokens >= 8000:
            with client.messages.stream(**kwargs, extra_body=extra_body) as stream:
                message = stream.get_final_message()
        else:
            message = client.messages.create(**kwargs, extra_body=extra_body)
        return mid, message

    try:
        used_model, message = _call(model_id)
    except Exception as e:
        if fallback_model_id and is_overload(e):
            used_model, message = _call(fallback_model_id)
        else:
            raise

    usage = getattr(message, "usage", None)
    return {
        "text": _text(message),
        "model": used_model,
        "input_tokens": getattr(usage, "input_tokens", 0) if usage else 0,
        "output_tokens": getattr(usage, "output_tokens", 0) if usage else 0,
    }
