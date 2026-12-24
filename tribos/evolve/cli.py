"""
Command line of the self-improving outer loop (docs/agentic/self-improving-outer-loop.md).

    uv run python -m tribos.evolve.cli run --dry-run --iterations 5    # offline: no key, no network, no cost
    uv run python -m tribos.evolve.cli run --model <id> --iterations 10
    uv run python -m tribos.evolve.cli show <run_id>

It never runs as part of the product, and it never merges, commits or pushes: a run ends with a folder to review.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUNS_DIR = ".evolve_runs"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tribos.evolve.cli", description=(__doc__ or "").split("\n\n")[0].strip())
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="mine, propose, gate and archive; ends with a patch bundle for review")
    run.add_argument("--iterations", type=int, default=5)
    run.add_argument("--dry-run", action="store_true", help="scripted stand-in model: no key, no network, no cost")
    run.add_argument("--model", help="the pinned model of every rollout (required without --dry-run)")
    run.add_argument("--proposer-model", help="the model that writes proposals (default: --model)")
    run.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=20261223)
    run.add_argument("--max-tokens", type=int, default=120_000, help="token budget of one task")
    run.add_argument("--max-seconds", type=float, default=300.0, help="time budget of one task")
    run.add_argument("--concurrency", type=int, default=3, help="tasks at once")
    run.add_argument("--surfaces", default="config", help="comma-separated: config, hints (default: config only)")
    run.add_argument("--ci", choices=("fast", "full"), default="fast",
                     help="test scope per iteration; the winner always has to pass the full suite")
    run.add_argument("--ci-workers", type=int, default=4)
    run.add_argument("--repeats", type=int, default=1,
                     help="runs of every task; more runs decide smaller improvements and cost as many times more")
    run.add_argument("--tolerance", type=float, default=0.0, help="allowed drop of the regression verified pass rate")
    run.add_argument("--suite", type=Path, help="folder with train.jsonl, regression.jsonl and held_out.jsonl")
    run.add_argument("--run-id")
    run.add_argument("--keep-workspace", action="store_true", help="keep the evaluated copy of the repository")
    show = sub.add_parser("show", help="print the archive of a run")
    show.add_argument("run_id")
    for command in (run, show):
        command.add_argument("--runs-dir", type=Path, default=Path(RUNS_DIR))
    return p


def _run(args: argparse.Namespace) -> int:
    from .benchmark import RunSpec, load_suite, subprocess_runner
    from .gate import GateConfig, offline_ci
    from .loop import EvolveRun, RunSettings
    from .offline import MODEL_NAME, scripted_proposer
    from .proposer import ModelFn, chat_model
    from .trace_store import check_id
    from .workspace import repo_root

    if args.dry_run and (args.model or args.proposer_model):
        raise ValueError("--dry-run uses a stand-in model; leave --model and --proposer-model out")
    if not args.dry_run and not args.model:
        raise ValueError("name the pinned model with --model, or use --dry-run")
    source = repo_root(Path.cwd())
    suite = load_suite(args.suite)
    spec = RunSpec(model=args.model or MODEL_NAME, offline=args.dry_run, reasoning_effort=args.effort, seed=args.seed,
                   temperature=args.temperature, max_tokens=args.max_tokens, max_seconds=args.max_seconds,
                   concurrency=args.concurrency)
    settings = RunSettings(
        iterations=args.iterations, repeats=args.repeats, seed=args.seed, ci=args.ci, gate=GateConfig(regression_tolerance=args.tolerance),
        surfaces=tuple(s.strip() for s in args.surfaces.split(",") if s.strip()),
        proposer="fixed list (dry run)" if args.dry_run else args.proposer_model or args.model)
    model: ModelFn
    if args.dry_run:
        model = scripted_proposer
    else:
        from dotenv import load_dotenv

        load_dotenv(source / ".env")
        model = chat_model(settings.proposer)
        searched = len(suite.split("train")) + len(suite.split("regression"))
        rollouts = ((settings.iterations + 1) * searched + 2 * len(suite.split("held_out"))) * settings.repeats
        print(f"This run calls {spec.model} for up to {rollouts} tasks of at most {spec.max_tokens:,} tokens each "
              f"({rollouts * spec.max_tokens:,} tokens at the most), plus the proposals of {settings.proposer}.")
    run_id = check_id(args.run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + ("-dry" if args.dry_run else ""))
    runs = args.runs_dir if args.runs_dir.is_absolute() else source / args.runs_dir
    with tempfile.TemporaryDirectory(prefix="tribos-evolve-cache-", ignore_cleanup_errors=True) as cache:
        ci = functools.partial(offline_ci, workers=args.ci_workers, cache=Path(cache))
        result = EvolveRun(source, runs / run_id, suite, spec, settings, runner=subprocess_runner, model=model, ci=ci,
                           log=functools.partial(print, flush=True)).run(keep_workspace=args.keep_workspace)
    print()
    print(render(json.loads((result.run_dir / "archive.json").read_text(encoding="utf-8"))))
    if result.bundle:
        print(f"\nFor review: {result.bundle}\nNothing was merged or committed.")
    return 0


def _cell(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return f"{'-':>8} {'-':>8} {'-':>7}"
    tokens = metrics["median_tokens"]
    return (f"{metrics['verified_pass_rate']:>8.0%} {'-' if tokens is None else format(tokens, ',.0f'):>8} "
            f"{metrics['median_wall_clock']:>6.1f}s")


def render(archive: dict[str, Any]) -> str:
    meta = archive["meta"]
    lines = [f"Run {meta['run_id']}, model {meta['spec']['model']}"]
    if meta.get("dry_run"):
        lines.append("DRY RUN with a stand-in model: the numbers are not evidence about a real model.")
    lines.append(f"{'candidate':<10} {'parent':<10} {'verified':>8} {'tokens':>8} {'time':>7}  result (train and regression together)")
    for e in archive["candidates"]:
        status = e["status"] if e["status"] != "rejected" else f"rejected at {e['stage']}: {'; '.join(e['reasons'])[:110]}"
        lines.append(f"{e['id']:<10} {e['parent_id'] or '-':<10} {_cell(e['combined'])}  {'* ' if e['pareto'] else ''}{status}")
        lines += [f"{'':<21} {c}" for c in e["changes"]]
    lines.append("* on the Pareto frontier")
    lines += meta.get("notes") or []
    if meta.get("winner"):
        lines.append(f"Winner: {meta['winner']}")
    return "\n".join(lines)


def _show(args: argparse.Namespace) -> int:
    from .trace_store import check_id, read_json

    print(render(read_json(args.runs_dir / check_id(args.run_id) / "archive.json")))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        return _run(args) if args.command == "run" else _show(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
