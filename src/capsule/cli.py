from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .benchmark import SyntheticBenchmark
from .events import EventStore
from .external import SUITES, check_suite


def _default_home() -> Path:
    return Path(os.getenv("CAPSULE_HOME", ".capsule"))


def cmd_init(args: argparse.Namespace) -> int:
    home = Path(args.path or _default_home())
    home.mkdir(parents=True, exist_ok=True)
    EventStore(home / "events.sqlite")
    (home / "results").mkdir(exist_ok=True)
    print(json.dumps({"status": "initialized", "path": str(home.resolve())}))
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    if args.mode == "llm" and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is required for --mode llm", file=sys.stderr)
        return 2
    import pytest
    pytest_args = ["-q"]
    if args.mode == "offline":
        pytest_args += ["-m", "not llm"]
    return int(pytest.main(pytest_args))


def cmd_bench(args: argparse.Namespace) -> int:
    if args.suite == "synthetic":
        seeds = list(range(args.seeds))
        report = SyntheticBenchmark(Path(args.output), seeds=seeds, token_budget=args.token_budget).run(args.all_baselines)
        print(json.dumps({"run_id": report["run_id"], "sample_count": report["sample_count"], "baselines": {k: v["task_success_rate"] for k, v in report["baselines"].items()}}, indent=2))
        return 0
    result = check_suite(args.suite)
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 2


def cmd_report(args: argparse.Namespace) -> int:
    result = Path(args.output) / "latest.json"
    if not result.exists():
        print(f"No report found at {result}", file=sys.stderr)
        return 2
    report = json.loads(result.read_text())
    print(f"Run {report['run_id']} ({report['sample_count']} samples)")
    for name, row in report["baselines"].items():
        lo, hi = row["task_success_95pct_wilson"]
        print(f"{name}: {row['task_success_rate']:.1%} (95% CI {lo:.1%}–{hi:.1%})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="capsule")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init"); init.add_argument("--path"); init.set_defaults(func=cmd_init)
    test = sub.add_parser("test"); test.add_argument("--mode", choices=["offline", "llm"], default="offline"); test.set_defaults(func=cmd_test)
    bench = sub.add_parser("bench")
    bench.add_argument("--suite", choices=["synthetic", *SUITES], required=True)
    bench.add_argument("--all-baselines", action="store_true")
    bench.add_argument("--seeds", type=int, default=10)
    bench.add_argument("--token-budget", type=int, default=700)
    bench.add_argument("--output", default=".capsule/results")
    bench.set_defaults(func=cmd_bench)
    report = sub.add_parser("report"); report.add_argument("--latest", action="store_true"); report.add_argument("--output", default=".capsule/results"); report.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

