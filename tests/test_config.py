"""Tests for config precedence: built-in defaults -> optional TOML file ->
environment variables."""
from __future__ import annotations

from llm_cascade import config


def test_defaults_when_no_file():
    cfg = config.load_config()
    assert cfg["default_task_tier"] == "light"
    assert cfg["task_routes"]["code"] == "heavy"
    assert cfg["models"]["opus"] == "claude-opus-4-8"


def test_toml_file_overrides_and_extends_task_routes(monkeypatch, tmp_path):
    toml_path = tmp_path / "routes.toml"
    toml_path.write_text(
        '[task_routes]\n'
        'code = "light"\n'
        'my_custom_task = "heavy"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(toml_path))
    cfg = config.load_config()
    assert cfg["task_routes"]["code"] == "light"            # overridden
    assert cfg["task_routes"]["my_custom_task"] == "heavy"  # added
    assert cfg["task_routes"]["review"] == "heavy"          # untouched default survives merge


def test_toml_file_overrides_model_ids(monkeypatch, tmp_path):
    toml_path = tmp_path / "routes.toml"
    toml_path.write_text('[models]\nsonnet = "claude-sonnet-6"\n', encoding="utf-8")
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(toml_path))
    cfg = config.load_config()
    assert cfg["models"]["sonnet"] == "claude-sonnet-6"
    assert cfg["models"]["opus"] == "claude-opus-4-8"  # untouched


def test_toml_file_overrides_pricing(monkeypatch, tmp_path):
    toml_path = tmp_path / "routes.toml"
    toml_path.write_text(
        '[pricing]\n"claude-sonnet-5" = [1.0, 2.0]\n', encoding="utf-8"
    )
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(toml_path))
    cfg = config.load_config()
    assert cfg["pricing"]["claude-sonnet-5"] == [1.0, 2.0]


def test_toml_file_overrides_openrouter_models(monkeypatch, tmp_path):
    toml_path = tmp_path / "routes.toml"
    toml_path.write_text(
        'openrouter_models = ["some/model:free"]\n', encoding="utf-8"
    )
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(toml_path))
    cfg = config.load_config()
    assert cfg["openrouter_models"] == ["some/model:free"]


def test_missing_config_file_path_is_silently_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(tmp_path / "nope.toml"))
    cfg = config.load_config()  # must not raise
    assert cfg["default_task_tier"] == "light"


def test_malformed_toml_file_is_silently_ignored(monkeypatch, tmp_path):
    toml_path = tmp_path / "broken.toml"
    toml_path.write_text("this is not [valid toml", encoding="utf-8")
    monkeypatch.setenv("LLM_CASCADE_CONFIG", str(toml_path))
    cfg = config.load_config()  # must not raise
    assert cfg["default_task_tier"] == "light"


def test_log_path_default(monkeypatch):
    monkeypatch.delenv("LLM_CASCADE_LOG_PATH", raising=False)
    path = config.log_path()
    assert str(path).endswith("log.jsonl")


def test_log_path_env_override(monkeypatch, tmp_path):
    custom = tmp_path / "custom" / "cost.jsonl"
    monkeypatch.setenv("LLM_CASCADE_LOG_PATH", str(custom))
    assert config.log_path() == custom
