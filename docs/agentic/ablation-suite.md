# Ablation suite

`tribos/eval/ablation/` measures whether an optional layer of the harness earns its cost on a given model. It runs the
real pipeline on pinned tasks, once with a layer and once without it, and compares verified answers, tokens and time on
the same tasks. There are 36 tasks in `v1` and 180 harder ones in `v2`. The second question it answers is transfer: a layer that helps one model may hurt another.

It is a developer tool. Product code never imports it, and the desktop package leaves it out.

## Try it

```bash
# Print the plan: how many runs, at most how many tokens. Nothing runs.
uv run python -m tribos.eval.ablation.cli run --model <model id> --smoke

# Rehearse with a stand-in model: no key, no network, no cost.
uv run python -m tribos.eval.ablation.cli run --dry-run --smoke --run-id rehearsal

# Measure. This spends money, so it needs a cap.
uv run python -m tribos.eval.ablation.cli run --live --model <model id> --smoke --max-tokens 2000000 --run-id first
```

A rehearsal shows that the suite works. Its numbers say nothing about a real model, and its report repeats that. It takes
about ten seconds per run.

Compare two models, or one model at two efforts. Each model runs in every configuration:

```bash
uv run python -m tribos.eval.ablation.cli run --live --model <model A>:medium --model <model B>:medium \
  --configs layers --max-tokens 30000000 --max-runs 300 --run-id swap
```

Or run them apart and put them together afterwards:

```bash
uv run python -m tribos.eval.ablation.cli report .ablation_runs/model-a .ablation_runs/model-b --out .ablation_runs/both
```

Compare the harness before and after a change:

```bash
uv run python -m tribos.eval.ablation.cli compare .ablation_runs/before .ablation_runs/after
```

| Option of `run` | Default | Meaning |
|---|---|---|
| `--configs` | `layers` | Configurations or sets of them, see below. `core` always takes part |
| `--benchmark` | `v1` | Version of the pinned tasks |
| `--split` | `dev` | For `v2`: `dev`, or `sealed_test` for the final decision |
| `--smoke`, `--tasks` | all | The 10-task subset, or named tasks |
| `--repeats` | 1 | Runs of every cell |
| `--max-tokens` | none; required with `--live` | The most tokens the whole experiment may spend |
| `--max-runs` | 100 | The most runs the whole experiment may start |
| `--run-tokens`, `--run-calls`, `--run-tools`, `--run-seconds` | 120000, 30, 30, 300 | Budget of one run, the same in every configuration |
| `--temperature`, `--seed` | 0, 20261223 | Pinned. The seed fixes the order of the runs and the local random numbers; it is not sent to the model |
| `--concurrency` | 1 | Runs at once. More is quicker and makes the measured times less reliable |
| `--skills`, `--skills-user` | none, `ablation` | Skill store for the layer `procedural_memory` |
| `--run-id` | the time | An existing experiment is continued |

A model id is passed on as it is, also in the form `provider:model`. Only a last part `:low`, `:medium` or `:high` is read
as the effort.

The manifest records the effort and the temperature that were asked for. Some providers ignore or refuse one of them, and
Tribos then does not send it: two efforts of such a model are the same model twice. Runs see the built-in providers only;
a provider added in the settings page lives in the state folder, which every run starts without.

There is no cap in money and no cost in the report: the suite does not know the providers' prices, and it says nothing
rather than count an unknown price as 0. Multiply the reported prompt and completion tokens by your provider's prices.

## Configurations

`core` is plan-execute with the tools, one draft and the deterministic verification, and nothing else. A configuration is
`core` plus layers, with an orchestration mode if it is another one: `core+gaps`, `core+gaps+nli`, `core@debate`. `full`
holds every layer but `procedural_memory`, and `full-nli` is `full` without NLI. Sets: `layers` (each layer added to core,
11 configurations with core), `leave-one-out` (`full` and `full` less one layer each, 12 with core) and `modes` (react,
supervisor and debate). Neither `core` nor `full` is what users get: by default the product runs all of these layers but
`llm_copy_edit`, `nli` as its own setting says, and `procedural_memory` only when it is switched on.

| Switch | How it reaches the pipeline |
|---|---|
| `counter_evidence` | The run option `enable_counter_evidence` and `TRIBOS_COUNTER_EVIDENCE` |
| `gaps` | The pipeline has no setting for it. The process of the run takes the phase out of the registry |
| `nli` | `TRIBOS_NLI`: `off`, or `llm`. Never `auto`, which depends on the models cached on the computer |
| `math_agent` | The run option `enable_math_agent` and `TRIBOS_MATH_AGENT` |
| `chem_agent` | The run option `enable_chem_agent` and `TRIBOS_CHEM_AGENT` |
| `codeact` | `TRIBOS_CODEACT`: the Python session before the draft |
| `best_of_n` | `TRIBOS_BEST_OF_N`: revising or redrafting a first draft with a false mathematical statement |
| `exact_facts` | `TRIBOS_EXACT_FACTS`: values that code computes before the draft, and certified critical points |
| `llm_copy_edit` | `TRIBOS_LLM_COPY_EDIT_ENABLED`: the model's rewrite of a badly presented answer |
| `revision` | `TRIBOS_REVISION`: the model's correction of an answer in which the verifier found a defect. The removal of contradicted statements by code stays on |
| `procedural_memory` | The run option and `TRIBOS_PROCEDURAL_MEMORY_ENABLED`, with a private copy of the store given by `--skills` |
| Mode | The `framework` of the run |

Verification is always on and memory is always off (`memory_mode: OFF`). Neither can be switched, because a result would
then no longer mean the same thing.

Every run is a process of its own with an empty state folder. Settings of the caller named `TRIBOS_*` do not reach it,
apart from where Lean and the sandbox are and how model calls are retried. After the run its own record is read: if any
part of a layer ran while it was switched off, the experiment stops with an error instead of reporting a number. A phase
that can no longer be switched off stops it as well. Agent phases are read from `agent_run.phases`. The stages of the
pipeline itself (`codeact`, `best_of_n`, `exact_facts`, `llm_copy_edit`, `revision`) sign `pipeline_layers` in the
execution artifacts, as `entered` or `worked`.

What cannot be enforced or separated:

- `react` is the classic pipeline (`authoritative-react-compiler`), a fixed workflow and not a ReAct agent. It runs no
  agent phase, so `core+gaps@react` is refused; the five stages of the pipeline can be switched there too. It has no Lean stage either, so formal tasks are
  `not_evaluated` there. Comparing it with `core` compares two pipelines, not one mechanism.
- The pipeline still decides by the question what applies. With `nli` on, its phase runs and may find no claim to ask
  about. The report counts in how many runs the phase of a layer ran, and says so when it never did.
- Most layers wait for an occasion: `chem_agent` for an organic-chemistry question, `best_of_n` for a false statement in
  the draft, `revision` for a defect, `llm_copy_edit` for a badly presented answer. Without one they cost and change
  nothing. Neither set of tasks has organic chemistry, so `chem_agent` cannot be measured with them.
- `counter_evidence` and `gaps` search the literature, and act only where a question calls for it. In a check with a
  scripted model they ran in all eight literature tasks and in three of the six open-ended ones, and in no other task.
  In a rehearsal, which has no network, they never run.
- `procedural_memory` is read where tool calls are planned and where analysis code is written. Questions that the
  pipeline computes directly pass neither. The same check found the planner in 22 of the 36 tasks.
- Without `--skills`, `procedural_memory` is refused: an empty store would measure nothing. The store has to be frozen
  before the experiment and must not hold skills learned from these tasks.

## Tasks of v1

| Bucket | Tasks | Reference | Can be `verified` |
|---|---|---|---|
| Analytical | 8 | Worked out by code | When the answer writes its equations with numbers |
| Numerical | 8 | Worked out by code | As above |
| Literature | 8 | A published paper, named in the task | When the cited sources were retrieved and support every figure |
| Formal | 6 | A theorem of core Lean 4 | When the Lean kernel accepts the proof. Without Lean always `not_evaluated` |
| Open-ended | 6 | Worked out by code | As for analytical, but over more claims |

A run passes only when its outcome is `verified_pass`: the answer agrees with the reference and the deterministic verifier
says `verified`, which means that it could check every claim and all held. A correct answer in prose alone is
`not_evaluated`. An answer of which only a part could be checked is `partially_verified`. Both are reported and neither is
a pass. Expect pass rates well below the share of correct answers, which the report lists next to them.

`tests/eval/test_tasks.py` works out every computed reference again by another route. The literature references were
written from the published papers; check a paper yourself when a result depends on it. The formal statements are textbook
theorems, tested on small numbers; their proofs were not compiled when the suite was written.

Literature and open-ended tasks search the web. What they find changes from day to day, so compare only runs that were
made next to each other. The suite runs all configurations of a task one after the other for this reason.

The tasks are pinned by the SHA-256 of their text with LF line ends. Runs with different hashes are not compared
(`--allow-benchmark-mismatch` overrides this for two files of the same version, and the report says so). Two versions, or
two splits of one version, are never compared. Never edit a published version: add a folder with its own `manifest.json`.
The 10-task subset is for trying things out. It is too small for most verdicts.

## Tasks of v2

`tasks/v2` has 180 tasks in two files, each pinned by its own SHA-256:

| Stratum | `dev` | `sealed_test` | Reference |
|---|---|---|---|
| Engineering: several dependent steps | 16 | 32 | Worked out by code |
| Simulation: no closed form in the question's terms | 12 | 24 | Worked out by code |
| Units: customary, metric and scientific units in one calculation | 12 | 24 | Worked out by code |
| Literature traps: a better-known or similar value lies next to the right one | 12 | 24 | A published paper, named in the reference |
| Formal: a theorem of core Lean 4 | 8 | 16 | The Lean kernel |

```bash
uv run python -m tribos.eval.ablation.cli run --model <model id> --benchmark v2 --smoke         # 10 dev tasks
uv run python -m tribos.eval.ablation.cli run --model <model id> --benchmark v2                 # all 60 dev tasks
uv run python -m tribos.eval.ablation.cli run --model <model id> --benchmark v2 --split sealed_test
uv run python -m tribos.eval.ablation.build_v2 --check    # the files are still what the code gives
```

**The rule for `sealed_test`: never tune on it.** Prompts, conventions, verification rules, thresholds, tool choices and
settings may be tuned on `dev` only. `sealed_test` decides about a change that is finished, and is run once for it. Do not
read its questions, traces or failures to improve the harness, and do not copy a question into a prompt, a test or the
suite of the outer loop. Whoever does has turned it into a second `dev`: build a new version with another seed then.

The code enforces what it can:

- The sealed split has to be named, the command says what it is for, and it has no smoke subset.
- Both files are checked against the manifest each time, whichever split is read.
- Loading stops when the splits share an id, a question or the numbers of a task, or when `dev` holds a task of one of the
  six families that belong to the sealed split alone (`leaks` in `config.py`). A rule tuned to the shape of a dev question
  cannot help on those.
- Two splits, and two versions, are never compared.

It cannot see who reads the file. The sealed tasks are in the repository in plain text, so the rule rests on discipline.

The computed tasks come from 26 families in `build_v2.py`, each a question with numbers drawn by a fixed seed.
`tests/eval/test_tasks_v2.py` works out all 120 references again by another route. The literature values were read in the
abstracts of the papers; the names of the traps are for the maintainer. The theorems were tested on small numbers and not
compiled, because no Lean was at hand.

The tasks were made to be harder than those of `v1`, but **no model has answered them yet**. Whether they leave a base
model room to improve is known only after a live run of `core` on `dev`. If `core` passes nearly all or nearly none of a
stratum, that stratum cannot tell layers apart. Tasks of one family resemble each other, so 180 tasks carry less
information than 180 unrelated questions, and the intervals, which treat tasks as independent, are somewhat too narrow.

## Reading the scorecard

`report` writes `scorecard.md` and `scorecard.json`. For each comparison it gives:

- **Difference**: the mean over tasks of the pass rate with the candidate less the pass rate with the baseline.
- **Interval**: a 95% paired bootstrap interval with a fixed seed. It draws tasks, and with repeats also the repeats
  within each task.
- **McNemar p**: the exact two-sided test over tasks. With repeats a task counts as passed when more than half passed.
- **Verdict**: `win` or `lose` only when the interval excludes 0 and p is below 0.05, in the same direction. Everything
  else is `undecided`. At least 6 tasks must change, all in one direction, so an effect on a few tasks stays undecided.
- **Holm p**: the p-value adjusted for all comparisons made for that model.

The verdict looks at one comparison at a time, so among several comparisons one can win by luck: rely on a `win` only when
its Holm p is below 0.05 too, or when a second experiment repeats it.

`undecided` does not mean that a layer does nothing. With the 36 tasks of `v1`, and with layers that act in only some of
them, only large effects can be decided. The outer loop (`tribos/evolve/gate.py`) accepts a change by the same tests.

Cost is reported as tokens (prompt and completion), model calls, tool calls and seconds, and as
`verified_accuracy_per_10k_tokens` and `verified_accuracy_per_sec`. A configuration is on the Pareto frontier when no other
is at least as good in accuracy, tokens and time and better in one; this compares measured means, not intervals. A layer
that measurably costs more and is not shown to pass more is listed as a candidate to turn off for that model. Nothing is
turned off automatically.

**Transfer** compares the same change on two models. `observed` means that the two differences have opposite signs, which
noise causes easily. `confirmed` means that the 95% interval of the difference between them excludes 0 as well.

A pair counts only when both sides have a result. Incomplete pairs are left out and counted. A run that the model service
cut off is `infrastructure`: it is no result, keeps its cost and runs again on resume. A run that used up its time before it
wrote an answer is a `timeout`: a result that counts as not passed. The notice such a run shows is never read as its answer.

## Cost and resuming

- The caps are checked before each run at the most the run may spend. No run starts whose budget
  could cross `--max-tokens`. Runs side by side hold their whole budget while they run.
- Inside a run every chat call of the OpenAI SDK passes a meter that refuses calls beyond the limits. That includes calls
  the pipeline's own budget does not see, such as the search planner's, which has no cap on its reply. It works the same
  way in every mode, also in the classic pipeline, which has no budget of its own. The SDK's other ways to generate text
  are closed.
- This holds for every provider that is reached through the OpenAI SDK. A model whose client uses another SDK could be
  neither measured nor capped: its first run is refused before it calls the model, and the experiment stops.
- Prompts are estimated at four characters per token before a call, so the last call of a run can go
  over its budget by the error of that estimate. A reply without reported usage is estimated and marked.
- For models that always think, Tribos adds output room to each call after the meter has set its limit (up to 8192 tokens).
  The tokens used are counted, so a run can go over its budget by that much on its last calls. Leave room in `--max-tokens`.
- A retry inside the client after a dropped connection is not visible; the provider may charge for it.
- After three failures of the service in a row the experiment stops.

`answers/` in the experiment folder holds one file per run, to find out why it was graded as it was: the answer, the whole
verifier report, the phases with their times, and a timeline of every model and tool call (start, length, time to the first
output, tokens, how the reply ended). A call without `seconds` was still running when the run ended. Answers to `sealed_test`
are not kept, because reading them would be tuning on them.

An experiment is a folder in `.ablation_runs/` with `manifests.json`, `results.jsonl` and `attempts.jsonl`. Use the same
command with its `--run-id` to continue it. A finished run is never repeated, and a run that never reported back is
charged with its whole budget. Resuming is refused when the code under `tribos/`, the tasks, the models or the limits have
changed. The caps may be raised.

Each manifest records the commit, a hash of the code, the version, the tasks with their hash, model, effort, temperature,
seed, budgets, layers, mode, whether Lean was there, the platform and the time.

## Files

| File | Holds |
|---|---|
| `config.py` | Switches, designs, tasks and the manifest |
| `runner.py`, `worker.py` | The experiment, its caps, and the process of one run |
| `metering.py` | Counting and limiting tokens, model calls and tool calls |
| `stats.py`, `report.py` | Paired statistics, transfer, the scorecard |
| `tasks/v1/`, `tasks/v2/` | The pinned tasks and their manifests |
| `build_v2.py`, `v2_curated.py` | The families of the computed v2 tasks, the literature traps and the theorems |
