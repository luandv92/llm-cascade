"""Command-line interface for llm-cascade.

    llm-cascade "prompt here" --task summarize
    llm-cascade --routes
    llm-cascade --stats
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config as _config
from . import router


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-cascade",
        description="Free-first LLM routing: local Ollama -> OpenRouter free -> paid Anthropic.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to complete")
    parser.add_argument("--task", default="light",
                         help="Task name or tier (trivial/local/cheap/light/heavy)")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--effort", default=None,
                         choices=[None, "low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--routes", action="store_true",
                         help="Print the tier ladder and task routing table")
    parser.add_argument("--stats", action="store_true",
                         help="Print cumulative cost and savings")
    parser.add_argument("--json", action="store_true",
                         help="Print machine-readable JSON instead of plain text")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.routes:
        if args.json:
            print(json.dumps(_config.load_config()["task_routes"], indent=2, ensure_ascii=False))
        else:
            print(router.describe_routes())
        return 0

    if args.stats:
        print(json.dumps(router.stats(), indent=2, ensure_ascii=False))
        return 0

    prompt = " ".join(args.prompt)
    if not prompt:
        print("error: no prompt given (pass a prompt, or use --routes / --stats)",
              file=sys.stderr)
        return 2

    result = router.route(args.task, prompt, max_tokens=args.max_tokens, effort=args.effort)
    if args.json:
        print(json.dumps({
            "text": result.text,
            "tier": result.tier,
            "model": result.model,
            "cost_usd": result.cost_usd,
        }, indent=2, ensure_ascii=False))
    else:
        print(f"[task={args.task} -> tier={result.tier} -> {result.model}]\n")
        print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
