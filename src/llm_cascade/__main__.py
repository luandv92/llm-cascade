"""Enables `python -m llm_cascade` as an alias for the `llm-cascade` console script."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
