#!/usr/bin/env python3
"""Quickstart for llm-cascade.

Run it as-is with no configuration to see the local-only ("trivial") tier, or
set ANTHROPIC_API_KEY / OPENROUTER_API_KEY to unlock the higher tiers.

    python examples/quickstart.py
"""
from __future__ import annotations

from llm_cascade import complete, complete_json, pick, route, stats


def main() -> None:
    # route() is the main entrypoint: it returns a Completion with the text,
    # the tier and model that served it, and the USD cost (0.0 for free tiers).
    result = route("summarize", "Summarize: the quick brown fox jumps over the lazy dog.")
    print(f"[{result.tier} -> {result.model}, ${result.cost_usd:.4f}]")
    print(result.text)
    print()

    # complete() is a thin wrapper that returns just the text.
    caption = complete("Write one short, upbeat product tagline.", task="creative")
    print("Tagline:", caption)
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
