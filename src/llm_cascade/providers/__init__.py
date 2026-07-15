"""Provider backends for the llm-cascade routing engine.

Each provider module exposes a small, mockable surface (no provider-specific
types leak out): plain strings and dicts in, plain dicts/strings out. See
`local_provider.py`, `openrouter_provider.py`, and `anthropic_provider.py`.
"""
