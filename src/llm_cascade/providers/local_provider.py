"""Local provider: cost-free text generation via a local Ollama server.

This is the bottom of the cascade -- $0, no network egress beyond localhost
(or wherever ``LLM_CASCADE_OLLAMA_BASE_URL`` points). If Ollama isn't running,
`is_up()` returns False and the router moves on to the next tier.
"""
from __future__ import annotations

import json
import os
import urllib.request

DEFAULT_BASE_URL = "http://localhost:11434"

# Lane name -> Ollama model tag. A lane is a "quality knob" independent of the
# exact model pulled; pass an exact Ollama tag directly as `model=` to bypass
# lanes entirely.
DEFAULT_LANES: dict[str, str] = {
    "fast": "qwen2.5:3b",
    "quality": "qwen2.5:7b",
    "creative": "qwen2.5:14b",
}
DEFAULT_LANE = "fast"

DEFAULT_OPTIONS: dict[str, float | int] = {"temperature": 0.7, "num_predict": 512}


def _base_url() -> str:
    url = os.environ.get("LLM_CASCADE_OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    return url.rstrip("/").removesuffix("/v1")


def _post(path: str, payload: dict, timeout: int = 240) -> dict:
    req = urllib.request.Request(
        f"{_base_url()}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def is_up() -> bool:
    """Quick reachability check -- call this before `generate()`/`chat()` so a
    down Ollama fails fast instead of waiting out a long timeout."""
    try:
        urllib.request.urlopen(f"{_base_url()}/api/tags", timeout=4)
        return True
    except Exception:
        return False


def installed_models() -> list[str]:
    """Tags currently pulled in the local Ollama instance (empty list if down)."""
    try:
        with urllib.request.urlopen(f"{_base_url()}/api/tags", timeout=5) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]
    except Exception:
        return []


def _resolve(model: str | None, lanes: dict[str, str] | None = None) -> str:
    """Map a lane name ('fast'/'quality'/...) or exact tag to an installed model.
    Falls back to any installed qwen model, then to whatever is installed, if the
    requested tag isn't pulled yet."""
    lane_map = lanes or DEFAULT_LANES
    want = lane_map.get(model or DEFAULT_LANE, model or lane_map[DEFAULT_LANE])
    have = installed_models()
    if want in have:
        return want
    for m in have:
        if "qwen" in m:
            return m
    return have[0] if have else want


def generate(prompt: str, model: str | None = None, system: str | None = None,
             options: dict | None = None, timeout: int = 180,
             lanes: dict[str, str] | None = None) -> str:
    """Single-shot completion. `model` is a lane name or an exact Ollama tag."""
    payload = {
        "model": _resolve(model, lanes),
        "prompt": prompt,
        "stream": False,
        "options": {**DEFAULT_OPTIONS, **(options or {})},
    }
    if system:
        payload["system"] = system
    return _post("/api/generate", payload, timeout).get("response", "").strip()


def chat(prompt: str, model: str | None = None, system: str | None = None,
         options: dict | None = None, timeout: int = 180,
         lanes: dict[str, str] | None = None) -> str:
    """Chat-style completion (same return shape as `generate()`)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    payload = {
        "model": _resolve(model, lanes),
        "messages": msgs,
        "stream": False,
        "options": {**DEFAULT_OPTIONS, **(options or {})},
    }
    return _post("/api/chat", payload, timeout).get("message", {}).get("content", "").strip()
