"""llm-cascade: free-first LLM routing for Python.

Routes each task through a cost ladder -- local Ollama ($0) -> OpenRouter free
models ($0) -> paid Anthropic API -- with automatic fallback and a savings
ledger. Zero required dependencies; install the `anthropic` extra to unlock
the paid tiers.

    from llm_cascade import route
    result = route("summarize", "Long text here...")
    print(result.text, result.tier, result.model, result.cost_usd)
"""
from __future__ import annotations

from .router import Completion, complete, complete_json, pick, route, stats

__version__ = "0.1.0"

__all__ = [
    "route",
    "complete",
    "complete_json",
    "pick",
    "stats",
    "Completion",
    "__version__",
]
