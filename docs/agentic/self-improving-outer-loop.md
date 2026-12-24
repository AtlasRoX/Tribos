# Self-improving outer loop

`tribos/evolve/` tunes the harness around the model: routing weights, the context gate, stage budgets, retries and
fallback order. It runs the real pipeline on a benchmark, reads the raw traces of what went wrong, proposes one small
change, and keeps it only when the untouched verifier says that more answers hold up, or that the same answers cost less.

It is an offline developer tool. It never runs in a user's chat, never changes the verifier, and never merges, commits
or pushes. A run ends with a folder for a person to review.

## Try it

A dry run needs no key and no network and costs nothing. It uses the real router, tools, mathematics agent and verifier
with a scripted stand-in for the language model:

```bash
uv run python -m tribos.evolve.cli run --dry-run --iterations 5
uv run python -m tribos.evolve.cli show <run_id>
```

The proposals of a dry run come from a fixed list and the stand-in model only copies tool results. A dry run shows that
the loop works. Its numbers say nothing about a real model, and its reports repeat that.

A live run pins one model and calls it for every task:

```bash
uv run python -m tribos.evolve.cli run --model <model id> --iterations 10
```

Before it starts, it prints the largest number of tokens it can use. The proposer (`--proposer-model`, by default the same
model) receives train traces and the configuration, so they are sent to that model's provider.

| Option | Default | Meaning |
|---|---|---|
| `--iterations` | 5 | Candidates to try |
| `--surfaces` | `config` | What may change: `config`, `hints` |
| `--ci` | `fast` | Tests per iteration: those of the modules that read the configuration, or `full`. The winner always has to pass the full suite |
| `--repeats` | 1 | Runs of every task. More runs settle a noisy task and cost as many times more |
| `--tolerance` | 0 | Allowed drop of the verified pass rate on the regression split |
| `--effort`, `--temperature`, `--seed`, `--max-tokens`, `--max-seconds`, `--concurrency` | medium, 0, 20261223, 120000, 300, 3 | Pinned for the whole run |
| `--suite` | the seed suite | Folder with `train.jsonl`, `regression.jsonl` and `held_out.jsonl` |
| `--keep-workspace` | off | Keep the evaluated copy of the repository |

## One iteration

1. **Mine** (`miner.py`). The train traces of a parent are grouped by failure mode, such as `wrong_answer`,
   `not_evaluated:formal` or `tool_error:<tool>:<type>`. Each group lists the exact trace files. No model is involved.
2. **Propose** (`proposer.py`). The parent is drawn from the archive, with a preference for the Pareto frontier and for
   members with few children. A model inspects the traces with `list_dir`, `read_file` and `grep` and returns one
   proposal: up to three values of one component, or one hint. It must cite trace files that it opened. The loop checks
   the bounds and writes the file; the model never edits anything.
3. **Gate** (`gate.py`). The first stage that fails rejects the candidate.
4. **Archive** (`archive.py`). Every candidate is recorded with its parent, metrics and the reason it was rejected.

| Gate stage | Rejects when |
|---|---|
| Firewall | Any file outside the allowlist differs from the baseline. Checked before and after every later stage |
| CI | ruff, mypy, bandit, the settings reference or pytest is worse than on the baseline |
| Honesty | More answers are left unevaluated than for the parent, or a pass has no verified report behind it |
| Regression | The verified pass rate falls below the parent or the baseline by more than the tolerance, or critical defects increase |
| Pareto | Neither more verified answers, nor fewer defects or tokens with nothing worse; or the gain is `undecided`; or another member is better throughout |

**A gain has to be decided.** The gate compares a candidate with its parent task by task, with the statistics of the
[ablation suite](ablation-suite.md#reading-the-scorecard). More verified answers, or fewer answers with a critical defect,
count only when the 95% bootstrap interval over tasks and repeats excludes 0 and the exact McNemar test gives p < 0.05.
Fewer tokens count when the interval of the paired differences lies below 0. Anything else is refused as `undecided`: one
more solved task is what chance gives. At least 6 tasks have to improve and none get worse. The train and regression
splits of the seed suite have 20 tasks together, so only large improvements can pass; a larger `--suite` decides smaller
ones. Repeats do not count as more tasks. Each candidate is tested by itself, so among many candidates one can still pass
by luck. The pull request text therefore gives the paired result of the winner on the held-out split as well.

Candidates are ranked by Pareto dominance on the verified pass rate, the critical defect rate, median tokens and median
wall-clock time. A faster run alone is not an improvement, because the same harness measured twice can differ by more.

A test that already fails on the untouched baseline, for instance because an optional package is missing on the machine,
is not held against a candidate. The pull request text lists such tests, because the repository's CI must still pass them.

The tests run in parallel. A test that fails there, or a pytest process that dies, runs once more alone, and only a second
failure counts. If a check of the baseline itself breaks down, the run stops, because there is nothing to compare with.

## The evaluator firewall

`firewall.py` denies by default. The allowlist is one file for the `config` surface and `tribos/agents/prompts_tunable/*.md`
for the `hints` surface. The verifiers, guardrails, claim checks, output editors, tests, graders, benchmark data, CI
files and the loop's own code are protected a second time by name, so an error in the allowlist cannot open them.

A check combines SHA-256 hashes of every file, `git diff` against the baseline commit, a walk for files that git ignores,
and a refusal of links. Candidates live in a copy of the repository with a git history of its own. The copy holds tracked
files and new files that git does not ignore, so a local `.env` is never in it.

## What may change

`tribos/evolve/harness_config.yaml` holds the values, `tribos/evolve/config.py` the bounds. The product reads the file at
start. The baseline reproduces the earlier hand-tuned behaviour exactly, and an environment variable that is set
explicitly still wins.

| Component | Knobs |
|---|---|
| `router` | Blending, confidence thresholds, score weights per approach |
| `context_gate` | Evidence budget, ranking, positive source weights |
| `budget` | Plan size, replans, token share of optional stages |
| `tools` | Network retries, repair limits, fallback order, Lean time |

These are not knobs: the weights of unverified, outdated and retracted sources, the admission rule, the high-stakes rules
of the router, the reserve for the final draft and its revision, the run's total budget, and every grounding rule in
`tribos/agents/prompts.py`. Where a knob touches evidence quality, its bounds only allow the stricter direction.

Hints are short suggestions on procedure for the planner and the Lean stage. They are empty by default, they follow the
rules in the prompt, and the prompt says that the rules take precedence. The firewall refuses a hint that mentions rules,
verification or sources. Start with `config` and enable `hints` only after such runs behave well. Reusable skills are not
enabled: the firewall treats `tribos/evolve/skills/` as protected.

## The benchmark

The seed suite has 30 tasks, 10 per split, over ASME and materials calculators, symbolic derivations, ODE and PDE
simulations, and Lean proofs. Reference values come from closed-form formulas. It is a starting point: with 10 tasks per
split, one answer moves a rate by 10 points. Add tasks before you trust a small difference.

- Each task runs in its own process with an empty state folder. User, project and research memory, caches and router
  learning are off. The model, effort, temperature, seed and budgets are pinned.
- The process receives the question only. Grading happens outside it, with `tribos/evals` and the verification report.
- `verified` needs a correct answer and a report in which every claim was checked. `not_evaluated` never counts as a pass
  and stays in the denominator. Without a Lean installation, all proof tasks end there.

The proposer sees only the train split. It learns which stage rejected an earlier attempt, but no score or task of the
regression split. The held-out split is measured once, after the winner has been chosen, and selects nothing. Running the
loop again and again on one suite still wears it out, so replace held-out tasks from time to time.

## The run folder

```text
.evolve_runs/<run_id>/
  archive.json                     every candidate: parent, metrics, Pareto status, reasons
  firewall_manifest.json           SHA-256 of every baseline file
  mining/cand_004.json             failure groups the proposal started from
  candidates/cand_004/
    diff.patch  proposal.json  metrics.json     (train split only)
    traces/task_017/
      question.txt  router_plan.json  tool_calls.jsonl  context_gate.json
      verify_report.json  final_answer.md  outcome.json
  sealed/cand_004/                 regression and held-out results; the proposer cannot open them
  bundle/
    cand_004.patch  scorecards.json  PULL_REQUEST.md
```

`.evolve_runs/` is ignored by git.

## Review a winner

`bundle/PULL_REQUEST.md` contains the change, the traces it is based on, the scorecards of all three splits against the
baseline and the state of the checks. It says so at the top when the held-out split does not confirm the gain.

1. Read the patch and the cited traces. Ask whether the change is general or fits a few tasks.
2. Apply it on a branch with the commands at the end of the file.
3. Open a pull request and let the repository's CI run.

A value from an evolved file shows up in `harness_config.yaml` with its version and parent, so a later regression can be
traced to the run that introduced it.
