"""
Command line of the ablation suite (docs/agentic/ablation-suite.md).

    uv run python -m tribos.eval.ablation.cli run --model <id> --smoke    # prints the plan, runs nothing
    uv run python -m tribos.eval.ablation.cli run --dry-run --smoke       # stand-in model, no network
    uv run python -m tribos.eval.ablation.cli run --live --model <id> --smoke --max-tokens 2000000
    uv run python -m tribos.eval.ablation.cli report .ablation_runs/<run-id>
    uv run python -m tribos.eval.ablation.cli compare .ablation_runs/<before> .ablation_runs/<after>

Only `--live` spends money, and it needs `--max-tokens`.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from .config import LAYERS, MODES, SKILL_USER, ModelTier, design, harness_sha256, load_tasks

RUNS_DIR = ".ablation_runs"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tribos.eval.ablation.cli", description=(__doc__ or "").split("\n\n")[0].strip()
    )
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a matrix of configurations; prints the plan only without --dry-run or --live")
    kind = run.add_mutually_exclusive_group()
    kind.add_argument(
        "--dry-run", action="store_true", help="rehearse with a stand-in model: no key, no network, no cost"
    )
    kind.add_argument("--live", action="store_true", help="call the models; needs --model and --max-tokens")
    run.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ID[:EFFORT]",
        help="a pinned model, with its reasoning effort (low, medium, high); repeat it to test transfer",
    )
    run.add_argument(
        "--configs",
        default="layers",
        help="comma-separated: layers, leave-one-out, modes, or configurations such as core+gaps, full-nli, "
        f"core@debate. Layers: {', '.join(LAYERS)}. Modes: {', '.join(MODES)}. Core always takes part",
    )
    run.add_argument("--smoke", action="store_true", help="the 10-task subset of v1, or of the dev split of v2")
    run.add_argument(
        "--benchmark", default="v1", help="version of the pinned tasks: a folder of tribos/eval/ablation/tasks"
    )
    run.add_argument(
        "--split",
        choices=("dev", "sealed_test"),
        help="for a benchmark with splits; dev if not given. sealed_test decides about a finished change: never tune on it",
    )
    run.add_argument("--tasks", default="", help="comma-separated task ids")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--max-tokens", type=int, help="the most tokens the whole experiment may spend")
    run.add_argument("--max-runs", type=int, default=100, help="the most runs the whole experiment may start")
    run.add_argument(
        "--run-tokens", type=int, default=120_000, help="token budget of one run, the same in every configuration"
    )
    run.add_argument("--run-calls", type=int, default=30, help="model calls of one run")
    run.add_argument("--run-tools", type=int, default=30, help="tool calls of one run")
    run.add_argument("--run-seconds", type=float, default=300.0, help="time budget of one run")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=20261223)
    run.add_argument("--concurrency", type=int, default=1, help="runs at once; it changes the measured times")
    run.add_argument(
        "--skills", type=Path, help="procedural.db to recall from; required by the layer procedural_memory"
    )
    run.add_argument("--skills-user", default=SKILL_USER, help="the user whose skills the store holds")
    run.add_argument("--run-id", help="name of the experiment; an existing one is continued")
    report = sub.add_parser("report", help="write scorecard.md and scorecard.json")
    report.add_argument(
        "runs", nargs="+", type=Path, help="experiment folders of the same tasks, for example one per model"
    )
    report.add_argument("--out", type=Path, help="default: the first experiment folder")
    comp = sub.add_parser(
        "compare", help="the same configurations in two experiments, for example two harness versions"
    )
    comp.add_argument("before", type=Path)
    comp.add_argument("after", type=Path)
    for command in (report, comp):
        command.add_argument(
            "--allow-benchmark-mismatch",
            action="store_true",
            help="compare although the task files differ; the report says so",
        )
    run.add_argument("--runs-dir", type=Path, default=Path(RUNS_DIR))
    return p


def _run(args: argparse.Namespace) -> int:
    from ...evolve.offline import MODEL_NAME
    from ...evolve.trace_store import check_id
    from .report import markdown, scorecard, write
    from .runner import (
        Caps,
        Experiment,
        Limits,
        Plan,
        build_manifests,
        repo_root,
        run_experiment,
        subprocess_execute,
    )

    if args.dry_run and args.model:
        raise ValueError("--dry-run uses a stand-in model; leave --model out")
    if args.live and not args.max_tokens:
        raise ValueError("--live needs --max-tokens: the most the whole experiment may spend")
    if not args.dry_run and not args.model:
        raise ValueError("name the pinned model with --model, or use --dry-run")
    configs = design([name.strip() for name in args.configs.split(",") if name.strip()])
    if any(c.procedural_memory for c in configs) and args.skills is None:
        raise ValueError("procedural_memory needs --skills: with an empty store the layer could not do anything")
    if args.skills is not None and not args.skills.is_file():
        raise ValueError(f"no skill store at {args.skills}")
    tasks = load_tasks(args.benchmark, split=args.split)
    chosen = tasks.select(smoke=args.smoke, ids=[t.strip() for t in args.tasks.split(",") if t.strip()])
    plan = Plan(
        models=[ModelTier.parse(m) for m in args.model] or [ModelTier(model_id=MODEL_NAME)],
        configs=configs,
        task_ids=[t.id for t in chosen],
        repeats=args.repeats,
        offline=args.dry_run,
        limits=Limits(
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.run_tokens,
            max_llm_calls=args.run_calls,
            max_tool_calls=args.run_tools,
            max_seconds=args.run_seconds,
            concurrency=args.concurrency,
        ),
    )
    for tier in plan.models:
        plan.limits.spec(tier, offline=plan.offline)  # refuses limits out of range before anything starts
    print(
        f"{len(plan.models)} model(s) x {len(configs)} configuration(s) x {len(chosen)} task(s) x "
        f"{plan.repeats} repeat(s) = "
        f"{plan.runs} runs, at most {plan.most_tokens:,} tokens."
    )
    print(f"Benchmark: {tasks.version}, {tasks.split} ({len(tasks.tasks)} tasks, sha256 {tasks.sha256[:12]})")
    if tasks.split == "sealed_test":
        print(
            "These tasks are sealed: use them once, for a change that is finished. Prompts, conventions, rules and "
            "settings must not be tuned on their questions or results."
        )
    print("Configurations: " + ", ".join(c.name for c in configs))
    if not (args.live or args.dry_run):
        print("Nothing was run. Add --dry-run to rehearse without cost, or --live and --max-tokens to call the models.")
        return 0
    if args.live:
        web = sum(t.case.enable_web_search for t in chosen)
        print(
            f"This spends money: up to {args.max_tokens:,} tokens and {args.max_runs} runs. "
            f"{web} task(s) search the web, whose "
            "content changes from day to day."
        )
    root = repo_root(Path.cwd())
    if args.live:
        from dotenv import load_dotenv

        load_dotenv(root / ".env")
    folder = (args.runs_dir if args.runs_dir.is_absolute() else root / args.runs_dir) / check_id(
        args.run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + ("-dry" if args.dry_run else "")
    )
    manifests = build_manifests(plan, tasks, root, skills=args.skills)
    experiment = Experiment.open(folder, plan, manifests)
    if experiment.records:
        print(
            f"Continuing {folder.name}: {len(experiment.done())} of {plan.runs} runs are finished, "
            f"{experiment.spent():,} tokens spent."
        )
    code = manifests[0].harness_sha256
    finish = run_experiment(
        experiment,
        tasks,
        subprocess_execute(root, skills=args.skills, skills_user=args.skills_user),
        Caps(max_runs=args.max_runs, max_tokens=args.max_tokens or max(1, plan.most_tokens)),
        unchanged=lambda: harness_sha256(root) == code,
        log=lambda text: print(text, flush=True),
    )
    if experiment.records:
        card = scorecard([experiment])
        md, _ = write(card, folder)
        print("\n" + markdown(card))
        print(f"Written: {md}")
    if finish.left:
        print(
            f"{finish.left} of {plan.runs} runs are left ({finish.stopped}). "
            f"Continue with --run-id {folder.name} and the same "
            "options; the caps may be raised."
        )
    return 0


def _report(args: argparse.Namespace) -> int:
    from .report import markdown, scorecard, write
    from .runner import Experiment

    card = scorecard([Experiment.load(folder) for folder in args.runs], override=args.allow_benchmark_mismatch)
    md, js = write(card, args.out or args.runs[0])
    print(markdown(card))
    print(f"Written: {md} and {js}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from .report import compare_experiments, comparison_markdown
    from .runner import Experiment

    print(
        comparison_markdown(
            compare_experiments(
                Experiment.load(args.before), Experiment.load(args.after), override=args.allow_benchmark_mismatch
            )
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args(argv)
    try:
        return {"run": _run, "report": _report, "compare": _compare}[args.command](args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
