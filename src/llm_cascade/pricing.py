"""Per-model USD pricing, overridable via the config file (see `config.py`).

This module only affects the numbers reported by `stats()` / `llm-cascade
--stats` -- it has no bearing on what a provider actually bills you.
"""
from __future__ import annotations

from . import config as _config


def price_table(cfg: dict | None = None) -> dict[str, tuple[float, float]]:
    """Model id -> (usd_per_1m_input_tokens, usd_per_1m_output_tokens)."""
    cfg = cfg if cfg is not None else _config.load_config()
    return {model: tuple(prices) for model, prices in cfg["pricing"].items()}


def model_ids(cfg: dict | None = None) -> dict[str, str]:
    """Tier name ('opus'/'sonnet'/'haiku') -> concrete Anthropic model id."""
    cfg = cfg if cfg is not None else _config.load_config()
    return dict(cfg["models"])


def cost_usd(model_id: str, input_tokens: int, output_tokens: int,
             cfg: dict | None = None) -> float:
    """Estimated USD cost for one call. Unknown model ids price at $0."""
    price_in, price_out = price_table(cfg).get(model_id, (0.0, 0.0))
    return (input_tokens / 1e6) * price_in + (output_tokens / 1e6) * price_out
