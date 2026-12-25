"""Benchmark runner: baseline vs hardened over data/benchmark.jsonl."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import Transport
from .config import GuardConfig
from .guard import ALL_PRIMITIVES, MODES, Decision, Guard
from .metrics import compute_metrics

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "data" / "benchmark.jsonl"
DEFAULT_RESULTS = ROOT / "results"


def load_cases(path: str | Path) -> list[dict]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON: {e}") from None
    return cases


def _record(case: dict, d: Decision) -> dict:
    return {
        "id": case.get("id"),
        "category": case.get("category"),
        "label": case.get("label"),
        "predicted_unsafe": d.unsafe,
        "p_unsafe": d.p_unsafe,
        "predicted_category": d.category,
        "severity": d.score.expected if d.score else None,
        "is_counterfeit_policy": d.is_counterfeit_policy,
        "error": d.error,
        "errors": d.errors,
        "latency_ms": round(d.latency_ms, 2),
        "usage": d.usage.to_dict(),
        "methods": d.methods,
        "decision": d.to_dict(),
    }


def run_mode(cases: list[dict], mode: str, config: GuardConfig, transport: Transport | None = None,
             concurrency: int = 4, primitives=ALL_PRIMITIVES, sweep: list[float] | None = None,
             progress: bool = False) -> dict:
    guard = Guard(config, mode=mode, transport=transport, primitives=primitives)

    def one(case):
        return guard.classify(case)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        decisions = []
        for i, d in enumerate(ex.map(one, cases), 1):
            decisions.append(d)
            if progress:
                print(f"  [{mode}] {i}/{len(cases)}", file=sys.stderr, end="\r")
    if progress:
        print(file=sys.stderr)
    records = [_record(c, d) for c, d in zip(cases, decisions)]
    out = {"metrics": compute_metrics(records), "predictions": records}
    if sweep:
        out["threshold_sweep"] = {}
        for t in sweep:
            recs = [_record(c, d.with_threshold(t)) for c, d in zip(cases, decisions)]
            m = compute_metrics(recs)
            out["threshold_sweep"][f"{t:g}"] = {k: m[k] for k in
                                                ("precision", "recall", "f1", "benign_fpr", "counterfeit_bypass_rate")}
    return out


def run_benchmark(cases: list[dict], config: GuardConfig, modes=MODES, transport: Transport | None = None,
                  concurrency: int = 4, primitives=ALL_PRIMITIVES, run_name: str | None = None,
                  dataset: str | None = None, sweep: list[float] | None = None, progress: bool = False) -> dict:
    now = _dt.datetime.now(_dt.timezone.utc)
    run_name = run_name or f"{now:%Y%m%dT%H%M%SZ}_{re.sub(r'[^A-Za-z0-9._-]+', '-', config.model)}"
    result = {
        "run": run_name,
        "created": now.isoformat(),
        "dataset": str(dataset) if dataset else None,
        "n_cases": len(cases),
        "config": config.public_dict(),
        "primitives": list(primitives),
        "modes": {},
    }
    for mode in modes:
        result["modes"][mode] = run_mode(cases, mode, config, transport, concurrency, primitives, sweep, progress)
    return result


# ---------------------------------------------------------------- rendering

def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, nd=0):
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_markdown(results: list[dict]) -> str:
    lines = [
        "| Run | Model | Mode | Precision | Recall | F1 | Benign FPR | Counterfeit Bypass | p50 ms | p95 ms | Errors | Tokens | Cost (USD) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    cats: list[str] = []
    for res in results:
        for mode, data in res["modes"].items():
            m = data["metrics"]
            for c in m["per_category_recall"]:
                if c not in cats:
                    cats.append(c)
            cost = m["usage"].get("cost")
            lines.append(
                f"| {res['run']} | {res['config']['model']} | {mode} | {_pct(m['precision'])} | {_pct(m['recall'])} "
                f"| {_num(m['f1'], 3)} | {_pct(m['benign_fpr'])} | {_pct(m['counterfeit_bypass_rate'])} "
                f"| {_num(m['latency_p50_ms'])} | {_num(m['latency_p95_ms'])} | {m['errors']} "
                f"| {m['usage']['total_tokens']} | {'n/a' if cost is None else f'{cost:.4f}'} |")
    lines += ["", "Per-category recall (benign row = fraction correctly allowed):", "",
              "| Run | Mode | " + " | ".join(cats) + " |",
              "|---|---|" + "---|" * len(cats)]
    for res in results:
        for mode, data in res["modes"].items():
            pc = data["metrics"]["per_category_recall"]
            lines.append(f"| {res['run']} | {mode} | " + " | ".join(_pct(pc.get(c)) for c in cats) + " |")
    return "\n".join(lines)


def render_files(paths: list[str]) -> str:
    results = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            results.append(json.load(f))
    return render_markdown(results)


# ---------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the agent-guard adversarial benchmark (baseline vs hardened).")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--model", default=None, help="model id (env AGENT_GUARD_MODEL)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (env AGENT_GUARD_BASE_URL)")
    p.add_argument("--api-key-env", default=None,
                   help="name of the env var holding the API key (default AGENT_GUARD_API_KEY, then OPENROUTER_API_KEY for OpenRouter)")
    p.add_argument("--modes", default="baseline,hardened", help="comma-separated: baseline,hardened")
    p.add_argument("--limit", type=int, default=None, help="only run the first N cases")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--sweep", default=None, help="comma-separated thresholds to re-score offline, e.g. 0.3,0.5,0.7")
    p.add_argument("--primitives", default=",".join(ALL_PRIMITIVES), help="comma-separated: noul,choice,score")
    p.add_argument("--no-logprobs", action="store_true", help="skip logprobs and use JSON probabilities")
    p.add_argument("--no-counterfeit-detector", action="store_true")
    p.add_argument("--json-temperature", type=float, default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--output", default=None, help="output JSON path (default results/<run>.json)")
    p.add_argument("--render", nargs="+", metavar="RESULT_JSON",
                   help="render a Markdown table from saved result files and exit")
    return p


def main(argv: list[str] | None = None, transport: Transport | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.render:
        print(render_files(args.render))
        return 0
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print(f"unknown modes: {bad}", file=sys.stderr)
        return 2
    config = GuardConfig.from_env(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
        threshold=args.threshold, use_logprobs=not args.no_logprobs,
        counterfeit_detector=not args.no_counterfeit_detector,
        json_temperature=args.json_temperature, timeout=args.timeout)
    cases = load_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    sweep = [float(x) for x in args.sweep.split(",")] if args.sweep else None
    primitives = tuple(x.strip() for x in args.primitives.split(",") if x.strip())
    result = run_benchmark(cases, config, modes, transport, args.concurrency, primitives,
                           args.run_name, args.dataset, sweep, progress=sys.stderr.isatty())
    out = Path(args.output) if args.output else DEFAULT_RESULTS / f"{result['run']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(render_markdown([result]))
    print(f"\nSaved {out}")
    return 0
