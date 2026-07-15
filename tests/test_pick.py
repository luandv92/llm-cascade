"""Tests for router.pick() -- pure, in-memory, no I/O."""
from __future__ import annotations

from llm_cascade.router import TIERS, pick


def test_pick_known_task_resolves_tier():
    cfg = pick("code")
    assert cfg["tier"] == "heavy"
    assert cfg["model_id"] == "claude-opus-4-8"


def test_pick_direct_tier_name():
    cfg = pick("light")
    assert cfg["tier"] == "light"
    assert cfg["model_id"] == "claude-sonnet-5"


def test_pick_unknown_task_falls_back_to_default():
    cfg = pick("some-made-up-task-xyz")
    assert cfg["tier"] == "light"  # default_task_tier


def test_pick_empty_string_falls_back_to_default():
    cfg = pick("")
    assert cfg["tier"] == "light"


def test_pick_case_insensitive():
    assert pick("CODE")["tier"] == pick("code")["tier"]
    assert pick("  Rewrite  ")["tier"] == pick("rewrite")["tier"]


def test_pick_trivial_tier_has_no_model_id():
    cfg = pick("trivial")
    assert cfg.get("local") is True
    assert "model_id" not in cfg


def test_pick_local_tier_prefers_local_first():
    cfg = pick("classify")
    assert cfg["tier"] == "local"
    assert cfg.get("prefer_local") is True


def test_pick_heavy_tier_uses_adaptive_thinking():
    cfg = pick("review")
    assert cfg["tier"] == "heavy"
    assert cfg["thinking"] == "adaptive"
    assert cfg["fallback"] == "sonnet"


def test_all_tiers_defined():
    for tier in ("trivial", "local", "cheap", "light", "heavy"):
        assert tier in TIERS
