# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-07-15

### Added

- Initial release.
- `route()` / `complete()` / `complete_json()` core API with a free-first cascade:
  local Ollama -> OpenRouter free models -> paid Anthropic API.
- Automatic fallback on provider overload, and a final degrade-to-free safety net
  if the paid API is unreachable for any reason.
- `pick()` to resolve a task or tier name to its routing config, and `stats()` to
  read the cumulative savings ledger.
- `llm-cascade` CLI (`--task`, `--routes`, `--stats`, `--json`).
- Configuration via optional TOML file (`~/.llm_cascade/routes.toml` or
  `LLM_CASCADE_CONFIG`) with environment variable overrides.
- Zero required third-party dependencies (optional `[anthropic]` extra).
