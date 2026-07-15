"""Configuration loading for llm-cascade.

Precedence (lowest to highest):

1. Built-in defaults (this module).
2. An optional TOML file -- ``~/.llm_cascade/routes.toml`` by default, or the
   path given in the ``LLM_CASCADE_CONFIG`` environment variable.
3. Environment variables for the handful of settings that make sense as
   env vars (API keys, HTTP headers, the log path, the free-cloud opt-in and
   kill-switch). These are read directly by the modules that use them --
   see ``router.py`` and ``providers/openrouter_provider.py`` -- rather than
   being folded into the dict returned here.

Call :func:`load_config` to get the merged config. It re-reads the file (if
any) on every call, which keeps tests simple (no caching to reset) at a
negligible cost for a CLI/library that isn't called thousands of times a
second.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python >= 3.11
except ModuleNotFoundError:  # pragma: no cover - exercised only on Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

DEFAULT_CONFIG_PATH = Path.home() / ".llm_cascade" / "routes.toml"
DEFAULT_LOG_PATH = Path.home() / ".llm_cascade" / "log.jsonl"

# The routing policy: which tier handles each task name. Anything not listed
# here falls back to `default_task_tier`. This is the one table most users
# will want to edit -- add task names via the TOML file's [task_routes].
DEFAULT_TASK_ROUTES: dict[str, str] = {
    "classify": "local",
    "extract": "local",
    "summarize": "local",
    "translate": "local",
    "rewrite": "light",
    "code": "heavy",
    "review": "heavy",
    "plan": "heavy",
    "creative": "heavy",
    "chat": "local",
}

DEFAULTS: dict[str, Any] = {
    "models": {
        "opus": "claude-opus-4-8",
        "sonnet": "claude-sonnet-5",
        "haiku": "claude-haiku-4-5",
    },
    # USD per 1M tokens: [input, output]. Used only for the numbers shown by
    # `llm-cascade --stats`; it never affects what a provider actually bills.
    "pricing": {
        "claude-opus-4-8": [5.0, 25.0],
        "claude-sonnet-5": [2.0, 10.0],
        "claude-haiku-4-5": [1.0, 5.0],
    },
    "task_routes": dict(DEFAULT_TASK_ROUTES),
    "default_task_tier": "light",
    # OpenRouter ":free" models tried in order. Different providers per entry
    # so rate limits are uncorrelated -- if one is saturated, the next usually
    # isn't. Override via [openrouter_models] in the TOML file, or the
    # LLM_CASCADE_OPENROUTER_MODEL(S) environment variables (env wins).
    "openrouter_models": [
        "meta-llama/llama-3.3-70b-instruct:free",
        "qwen/qwen3-next-80b-a3b-instruct:free",
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "nousresearch/hermes-3-llama-3.1-405b:free",
    ],
}


def _config_file_path() -> Path:
    """Where to look for the optional TOML config file. Doesn't need to exist."""
    env_path = os.environ.get("LLM_CASCADE_CONFIG")
    return Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_PATH


def _load_toml_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def log_path() -> Path:
    """Where the savings ledger (JSONL) is written and read from.

    Override with the ``LLM_CASCADE_LOG_PATH`` environment variable; defaults
    to ``~/.llm_cascade/log.jsonl``.
    """
    override = os.environ.get("LLM_CASCADE_LOG_PATH")
    return Path(override).expanduser() if override else DEFAULT_LOG_PATH


def load_config() -> dict:
    """Merge built-in defaults with an optional TOML file and return the result.

    Never raises: a missing or unparsable config file is silently treated as
    "no overrides", since the built-in defaults are a complete, working
    configuration on their own.
    """
    cfg = _deep_merge({}, DEFAULTS)
    file_cfg = _load_toml_file(_config_file_path())
    return _deep_merge(cfg, file_cfg)
