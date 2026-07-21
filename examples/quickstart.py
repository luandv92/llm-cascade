#!/usr/bin/env python3
"""Quickstart for llm-cascade.

    python examples/quickstart.py

You need at least one backend reachable, or every call here will fail:

  * Ollama running locally (free) -- covers the `local` tier, and acts as the
    last-resort fallback for the paid tiers too. Nothing to configure.
  * and/or OPENROUTER_API_KEY / ANTHROPIC_API_KEY -- unlocks the `light` and
    `heavy` tiers.

With no backend at all, the cascade exhausts every tier and raises. That's the
documented behaviour, not a bug -- so the calls below are wrapped to show the
error instead of dying on the first one.
"""
from __future__ import annotations

from llm_cascade import complete, complete_json, pick, route, stats


def main() -> None:
    # route() is the main entrypoint: it returns a Completion with the text,
    # the tier and model that served it, and the USD cost (0.0 for free tiers).
    # "summarize" maps to the `local` tier -- served by Ollama when it's up.
    try:
        result = route("summarize", "Summarize: the quick brown fox jumps over the lazy dog.")
        print(f"[{result.tier} -> {result.model}, ${result.cost_usd:.4f}]")
        print(result.text)
    except Exception as e:
        print("route() skipped -- no backend answered:", e)
    print()

    # complete() is a thin wrapper that returns just the text. "creative" maps
    # to the `heavy` tier, so this one wants a paid key (and falls back to
    # Ollama if there isn't one).
    try:
        caption = complete("Write one short, upbeat product tagline.", task="creative")
        print("Tagline:", caption)
    except Exception as e:
        print("complete() skipped -- no backend answered:", e)
    print()

    # complete_json() asks the model for structured output and parses it.
    try:
        data = complete_json(
            'Extract as JSON: {"name": str, "age": int}. Text: "Alice is 30 years old."',
            task="extract",
        )
        print("Extracted JSON:", data)
    except Exception as e:  # pragma: no cover - depends on which tier is available
        print("complete_json skipped:", e)
    print()

    # pick() resolves a task name to its routing config without running anything.
    print("Route for 'code':", pick("code"))
    print()

    # stats() reads the cumulative savings ledger (~/.llm_cascade/log.jsonl).
    print("Savings ledger:", stats())


if __name__ == "__main__":
    main()
