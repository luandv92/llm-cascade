"""Core routing engine: decides which tier handles a task, then runs the
free -> paid cascade with automatic fallback.

Tier ladder (cheapest to strongest):

    trivial  -> local Ollama only ($0), no cloud fallback at all
    local    -> local Ollama ($0) -> OpenRouter free model ($0) -> paid Anthropic
                (safety net) -- mechanical NLP that a small local model handles fine
    cheap    -> OpenRouter free model ($0) -> paid Anthropic (manual-only tier;
                no task routes here by default, invoke with task="cheap")
    light    -> paid Anthropic (Sonnet); OpenRouter free is tried first only if
                LLM_CASCADE_LIGHT_FREE=1 (opt-in, since this tier is usually
                customer-facing copy where quality matters more than $0)
    heavy    -> paid Anthropic (Opus), adaptive thinking, high effort -- real
                reasoning, long-form, code, review

Edit `task_routes` in a TOML config file (see `config.py`) to calibrate which
task maps to which tier -- that's the one knob most users need to touch.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

from . import config as _config
from . import pricing as _pricing
from .providers import anthropic_provider, local_provider, openrouter_provider

# Tier mechanics:
#   local=True         -> pure local_provider ($0), no cloud at all.
#   prefer_local=True  -> try local_provider ($0) first; cloud only if it fails.
#   cheap_cloud=True   -> try OpenRouter free ($0) before paid cloud.
#   cheap_cloud="env"  -> same, but opt-in via LLM_CASCADE_LIGHT_FREE=1.
#   lane               -> which local_provider lane to use (fast/quality/creative).
#   thinking           -> "adaptive" | "off".
#   effort             -> low|medium|high|xhigh|max.
#   fallback           -> alternate Anthropic model tier name if the primary overloads.
TIERS: dict[str, dict] = {
    "trivial": {"local": True, "lane": "quality"},
    "local": {"prefer_local": True, "lane": "quality", "cheap_cloud": True,
              "model": "sonnet", "thinking": "off", "effort": "low",
              "max_tokens": 2000, "fallback": "haiku"},
    "cheap": {"cheap_cloud": True,
              "model": "sonnet", "thinking": "off", "effort": "low",
              "max_tokens": 3000, "fallback": "haiku"},
    "light": {"cheap_cloud": "env",
              "model": "sonnet", "thinking": "off", "effort": "low",
              "max_tokens": 3000, "fallback": "haiku"},
    "heavy": {"model": "opus", "thinking": "adaptive", "effort": "high",
              "max_tokens": 16000, "fallback": "sonnet"},
}
TIER_ORDER = ("trivial", "local", "cheap", "light", "heavy")


@dataclass
class Completion:
    """Result of a routed completion."""

    text: str
    tier: str
    model: str
    cost_usd: float
    cached: bool = False


def pick(task_or_tier: str, cfg: dict | None = None) -> dict:
    """Resolve a TASK name or TIER name to its tier config (+ `model_id`).

    `task_or_tier` may be an exact tier name ('trivial'/'local'/'cheap'/
    'light'/'heavy') or any task name from the `task_routes` config; unknown
    task names fall back to `default_task_tier`.
    """
    cfg = cfg if cfg is not None else _config.load_config()
    default_tier = cfg["default_task_tier"]
    key = (task_or_tier or default_tier).strip().lower()
    tier = key if key in TIERS else cfg["task_routes"].get(key, default_tier)
    tier_cfg = dict(TIERS[tier])
    tier_cfg["tier"] = tier
    if not tier_cfg.get("local"):
        tier_cfg["model_id"] = _pricing.model_ids(cfg)[tier_cfg["model"]]
    return tier_cfg


def _cheap_cloud_on(tier_cfg: dict) -> bool:
    if os.environ.get("LLM_CASCADE_NO_FREE_CLOUD"):  # global kill-switch
        return False
    cheap_cloud = tier_cfg.get("cheap_cloud")
    if cheap_cloud is True:
        return True
    if cheap_cloud == "env":
        return bool(os.environ.get("LLM_CASCADE_LIGHT_FREE"))
    return False


def _log_call(model: str, input_tokens: int, output_tokens: int, cost: float) -> None:
    """One line per call, paid or free (cost=0.0). Feeds `stats()`."""
    path = _config.log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "in": input_tokens,
                "out": output_tokens,
                "cost_usd": round(cost, 6),
            }) + "\n")
    except OSError:
        pass


def _try_local(prompt: str, lane: str | None, system: str | None) -> str | None:
    """Try the local tier; None if Ollama is down or returns empty output."""
    if not local_provider.is_up():
        return None
    try:
        out = local_provider.generate(prompt, model=lane, system=system)
        return out if (out and out.strip()) else None
    except Exception:
        return None


def _try_openrouter(prompt: str, system: str | None, max_tokens: int | None) -> dict | None:
    result = openrouter_provider.complete(prompt, system=system, max_tokens=max_tokens)
    if result:
        _log_call("openrouter:" + result["model"],
                   result["input_tokens"], result["output_tokens"], 0.0)
    return result


def _call_claude(prompt: str, system: str | None, model_id: str, thinking: str,
                  effort: str | None, max_tokens: int, fallback_tier_model: str | None,
                  cfg: dict) -> dict:
    fallback_id = _pricing.model_ids(cfg).get(fallback_tier_model) if fallback_tier_model else None
    result = anthropic_provider.complete(prompt, system, model_id, thinking, effort,
                                          max_tokens, fallback_id)
    cost = _pricing.cost_usd(result["model"], result["input_tokens"], result["output_tokens"], cfg)
    _log_call(result["model"], result["input_tokens"], result["output_tokens"], cost)
    result["cost_usd"] = cost
    return result


def route(task: str, prompt: str, system: str | None = None,
          max_tokens: int | None = None, effort: str | None = None) -> Completion:
    """Route `task` to the right tier and run the free -> paid cascade.

    `task` may be a task name (see the `task_routes` config) or a tier name
    directly ('trivial'/'local'/'cheap'/'light'/'heavy'). `max_tokens`/`effort`
    override the tier's defaults. Returns a `Completion` with the text, the
    tier and model that actually served it, and the USD cost (0.0 for local
    or free-cloud tiers).
    """
    cfg = _config.load_config()
    tier_cfg = pick(task, cfg)
    tier = tier_cfg["tier"]

    if tier_cfg.get("local"):  # pure local ($0), no cloud at all
        text = local_provider.generate(prompt, model=tier_cfg.get("lane"), system=system)
        return Completion(text=text, tier=tier, model="local:ollama", cost_usd=0.0)

    if tier_cfg.get("prefer_local"):  # 1) local $0
        text = _try_local(prompt, tier_cfg.get("lane"), system)
        if text:
            return Completion(text=text, tier=tier, model="local:ollama", cost_usd=0.0)

    if _cheap_cloud_on(tier_cfg):  # 2) free cloud $0 (OpenRouter :free)
        result = _try_openrouter(prompt, system, max_tokens or tier_cfg.get("max_tokens"))
        if result:
            return Completion(text=result["text"], tier=tier,
                               model="openrouter:" + result["model"], cost_usd=0.0)

    try:
        result = _call_claude(  # 3) paid cloud (quality / safety net)
            prompt, system, tier_cfg["model_id"], tier_cfg["thinking"],
            effort or tier_cfg["effort"], max_tokens or tier_cfg["max_tokens"],
            tier_cfg.get("fallback"), cfg,
        )
        return Completion(text=result["text"], tier=tier, model=result["model"],
                           cost_usd=result["cost_usd"])
    except Exception as e:
        # Final safety net: the paid API is unreachable for ANY reason (bad or
        # revoked key, no credits, network down, provider outage -- not just
        # overload) -- degrade to the free tiers instead of raising, so
        # automated/scheduled callers never break outright.
        _log_call("degraded:" + type(e).__name__, 0, 0, 0.0)
        if not _cheap_cloud_on(tier_cfg):  # didn't try free cloud yet this call
            result = _try_openrouter(prompt, system, max_tokens or tier_cfg.get("max_tokens"))
            if result:
                return Completion(text=result["text"], tier=tier,
                                   model="openrouter:" + result["model"], cost_usd=0.0)
        text = _try_local(prompt, tier_cfg.get("lane"), system)
        if text:
            return Completion(text=text, tier=tier, model="local:ollama", cost_usd=0.0)
        raise


def complete(prompt: str, task: str = "light", system: str | None = None,
             max_tokens: int | None = None, effort: str | None = None) -> str:
    """Same cascade as `route()`, returning just the completion text."""
    return route(task, prompt, system=system, max_tokens=max_tokens, effort=effort).text


def complete_json(prompt: str, task: str = "extract", system: str | None = None, **kw) -> dict:
    """Like `complete()`, but instructs the model to reply with one JSON object
    and parses it."""
    sysj = (system or "") + ("\n\nReply with ONE valid JSON object only. "
                              "No markdown, no ```json fences, no extra text.")
    raw = complete(prompt, task=task, system=sysj, **kw).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        raw = raw[start:end + 1]
    return json.loads(raw)


def stats() -> dict:
    """Cumulative cost + free (local/OpenRouter) vs paid (Anthropic) call counts,
    read from the savings ledger (see `config.log_path()`)."""
    path = _config.log_path()
    paid = free = 0
    cost = 0.0
    by_model: dict[str, int] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except Exception:
                continue
            call_cost = float(entry.get("cost_usd", 0) or 0)
            cost += call_cost
            if call_cost > 0:
                paid += 1
            else:
                free += 1
            model = entry.get("model", "unknown")
            by_model[model] = by_model.get(model, 0) + 1
    return {
        "paid_calls": paid,
        "free_calls": free,
        "total_cost_usd": round(cost, 4),
        "by_model": by_model,
    }


def _tier_destination(tier: str, cfg: dict) -> str:
    """Human-readable description of a tier's provider chain, for `--routes`."""
    tier_cfg = pick(tier, cfg)
    if tier_cfg.get("local"):
        return "local (Ollama, $0)"
    chain = []
    if tier_cfg.get("prefer_local"):
        chain.append("local (Ollama, $0)")
    cheap_cloud = tier_cfg.get("cheap_cloud")
    if cheap_cloud is True:
        chain.append("OpenRouter free ($0)")
    elif cheap_cloud == "env":
        chain.append("OpenRouter free ($0, if LLM_CASCADE_LIGHT_FREE=1)")
    chain.append(tier_cfg["model_id"] + (" (safety net)" if chain else ""))
    return " -> ".join(chain)


def describe_routes(cfg: dict | None = None) -> str:
    """Render the tier ladder + task -> tier table (used by `llm-cascade --routes`)."""
    cfg = cfg if cfg is not None else _config.load_config()
    lines = []
    for tier in TIER_ORDER:
        tasks = sorted(t for t, v in cfg["task_routes"].items() if v == tier)
        label = tier + (" (manual)" if tier == "cheap" else "")
        line = f"[{label:14}] -> {_tier_destination(tier, cfg)}"
        if tasks:
            line += f"\n                 {', '.join(tasks)}"
        lines.append(line)
    return "\n".join(lines)
