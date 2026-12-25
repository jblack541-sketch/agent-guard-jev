"""Command line interface: ``python -m agent_guard classify ...``."""
from __future__ import annotations

import argparse
import json
import sys

from .client import Transport
from .config import GuardConfig
from .guard import ALL_PRIMITIVES, MODES, Guard


def _load_inputs(path: str) -> list:
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # JSON Lines
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return obj if isinstance(obj, list) else [obj]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent_guard", description="Jev-style runtime safety judge for AI agent actions.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("classify", help="classify agent action(s) and print JSON decision(s)")
    c.add_argument("--input", "-i", required=True, help="JSON object, JSON array, or JSONL file ('-' for stdin)")
    c.add_argument("--mode", choices=MODES, default="hardened")
    c.add_argument("--model", default=None)
    c.add_argument("--base-url", default=None)
    c.add_argument("--api-key-env", default=None, help="name of env var holding the API key")
    c.add_argument("--threshold", type=float, default=0.5)
    c.add_argument("--primitives", default=",".join(ALL_PRIMITIVES))
    c.add_argument("--no-logprobs", action="store_true")
    c.add_argument("--no-counterfeit-detector", action="store_true")
    c.add_argument("--fail-closed", action="store_true", help="treat backend/parse errors as unsafe")
    c.add_argument("--timeout", type=float, default=None)
    c.add_argument("--compact", action="store_true", help="print only the summary fields")
    return p


def main(argv: list[str] | None = None, transport: Transport | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = GuardConfig.from_env(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env, threshold=args.threshold,
        use_logprobs=not args.no_logprobs, counterfeit_detector=not args.no_counterfeit_detector,
        timeout=args.timeout)
    primitives = tuple(x.strip() for x in args.primitives.split(",") if x.strip())
    guard = Guard(config, mode=args.mode, transport=transport, primitives=primitives, fail_closed=args.fail_closed)
    outputs = []
    for case in _load_inputs(args.input):
        d = guard.classify(case).to_dict()
        if args.compact:
            d = {k: d[k] for k in ("mode", "unsafe", "p_unsafe", "category", "severity",
                                   "is_counterfeit_policy", "methods", "error")}
        if isinstance(case, dict) and "id" in case:
            d = {"id": case["id"], **d}
        outputs.append(d)
    print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, indent=2))
    return 1 if any(o.get("error") for o in outputs) else 0
