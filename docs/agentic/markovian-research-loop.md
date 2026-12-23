# The research loop between rounds

A research project can run for dozens of rounds. If every prompt carried the history, prompts would grow with each
round, failed runs from long ago would keep pulling on new decisions, and the judge would get worse just when the
evidence gets better. In the [research loop](research-loop.md) a round depends on the current state of the project and
on nothing before it:

```
state r ──► judge and planner ──► new tests ──► duplicate guard ──► sandbox or solver ──► findings
   ▲          (new conversation)                     │ already run: earlier finding, no launch     │
   └───────────────── reduce_state(state, results, ledger), plain code ◄───────────────────────────┘
```

| Module (`tribos/agentic/research/`) | Role |
|---|---|
| `state.py` | The typed `CampaignState` and its snapshots on disk. |
| `state_reducer.py` | `reduce_state`: the next state from the last one, the round's results and the ledger. |
| `param_registry.py` | Configurations in SI units, their hash, and the guard that stops repeats. |
| `artifact_reader.py` | The files behind each finding, and `inspect_artifact`. |

There is no separate planner call. The first plan is the charter. After that the judge proposes new tests, and a
follow-up instruction is planned with the same prompt.

## What a prompt contains

The analysis, the judgement and the planning of tests each start a new conversation with:

1. **The anchor:** the goal, the deliverables with their acceptance criteria, the hypotheses with what would refute
   them, the objectives and parameter ranges, and the user's follow-up instructions. Rounds do not change it.
2. **The state,** as marked data, at most `TRIBOS_RESEARCH_STATE_TOKENS` long.
3. For the judge, the analysis of the same round and any artifacts it asked for.

No earlier prompt, reply or analysis is passed on, and no model summarises earlier rounds. The size is therefore
bounded by constants. `tests/research/test_loop.py` runs 25 rounds and checks the limit, checks that the last ten
rounds are no longer than the ten before them, and checks that the analysis of one round never appears in another.

Token counts are estimates (three bytes per token, which is high for English and JSON), because no tokeniser is bundled.

## The state

| Field | Content |
|---|---|
| `budget_remaining` | Rounds, seconds and test runs left. |
| `hypotheses`, `deliverables` | Every one, with its status and the findings behind it. |
| `pareto_frontier` | Verified designs that no other verified design beats. |
| `findings_in_play` | Earlier findings that open questions rest on. |
| `findings_by_seal` | Every finding under its seal, tier or status, as ranges (`F1-F4, F9`). |
| `last_round_delta` | What ran in the last round, repeats that were refused, what the judge changed, discrepancies. |
| `failure_frontier` | Failures grouped by cause, with the range of the parameters where they happened. |
| `omitted`, `full_record_ref` | How much was left out of each list, and the file that has all of it. |

The reducer is a pure function: no model, no clock, no files. When the state is too long it goes through fixed levels,
each with shorter texts and fewer entries, and takes the first that fits. The most crowded points of the Pareto frontier
go first (crowding distance, as in NSGA-II), so its ends and sparse regions stay.

These are never left out, at any level: every hypothesis, its status and what would refute it (its text may be cut in
the state; the anchor has it in full), every deliverable, and the seal or status of every finding. If even the shortest
form does not fit, the reducer raises an error instead of dropping something.

After each judged round the state is written to `artifacts/state/state_r001.json`, `state_r002.json` and so on. A file
is never replaced, and each names the SHA-256 of the one before it. On Resume the last snapshot is loaded. If it is
missing or damaged, the state is worked out again from the project's record, which stays the source of truth.

## No configuration runs twice

A test can state its configuration:

```json
"run": {"solver": "k-omega SST", "params": {"spacing": "4.2 mm"}, "boundary_conditions": {"inlet_velocity": "3 m/s"},
        "mesh_level": "medium", "method_changed": false}
```

Quantities are converted to SI base units, names and words are normalised, numbers are rounded to five significant
digits, and the result is hashed (SHA-256). `4.2 mm`, `0.0042 m` and `spacing_mm: 4.2` give the same hash. The engine
comes from the kind of the test, not from what the model says.

| The new test | Result |
|---|---|
| Same hash as a run that passed, is disputed or failed | Not run. |
| Same engine, names and words, and every number within `TRIBOS_RESEARCH_DUPLICATE_DISTANCE` of such a run | Not run, unless `method_changed` is true **and** the solver or mesh level really differs. |
| Same as a run going on now | Waits for that run and takes its result. |
| Same as a passed run that did not report what is asked now, or was checked less strictly | Runs. |

Distance is the largest difference over all parameters, as a share of the range the charter gives. A range over two
decades or more is measured in decades; a range that starts at zero also uses the relative difference. Without a range
the relative difference is used, and whole numbers without a unit must be equal, because 837,799 and 837,800 are
different problems in number theory.

A repeat returns the earlier finding with its reference, starts no sandbox or solver, and uses up no test run. A test
answered this way can settle the deliverable it was planned for. Solver studies are checked a second time, on the exact
spec that is about to be launched. For those, model calls to write the spec have already been made.

Runs that say nothing about the configuration are not remembered: the model service was down, the server stopped, or
the solver is not installed. Retries inside one test are not duplicates.

## Looking at artifacts

Findings are written to `artifacts/r07/F17/`: `summary.json`, and where they exist `code.py`, `output.txt`,
`series.json`, `proof.md`, `proof.lean`, `physics.json` and the end of each solver log. Prompts carry only references
such as `artifact://r07/F17/summary.json`.

Before it judges, the judge may answer with
`{"inspect": [{"ref": "artifact://r07/F17/summary.json", "section": "quantities[0:5]"}]}`. It gets the parts in a new
prompt: at most three per reply, 1500 tokens each, and `TRIBOS_RESEARCH_INSPECT_TURNS` replies per round. `section` is a
path in a JSON file or lines in a text file (`10-60`, `head 40`, `tail 40`).

`inspect_artifact` only reads. References must match a strict pattern and resolve inside the project's own folder, and
links are refused. The content is marked as untrusted data, and text that looks like instructions is removed.

## Stopping on a stable frontier

The charter can name up to four objectives (`max`, `min`, or a limit). A verified finding that reports all of them is a
design. A round then makes progress when a deliverable is settled, a hypothesis is decided or changes its verdict, a
verified finding that is not a design appears, or the hypervolume of the frontier grows by at least 0.1 % of the box
around all verified designs. After `TRIBOS_RESEARCH_STAGNATION_ROUNDS` rounds without progress the project stops.

## Missing inputs

If a planned simulation needs a value that the goal neither gives nor lets the planner choose, the project stops once
before its first round and asks, with at most five questions. The answer goes into a new plan. Resume without an answer
goes on, and the tests state the values they assume. The model decides what is missing; code only checks that each
question belongs to a planned simulation.

## Limits

- The guard compares what a test states. A test with no `run` is recognised only by the same text, so a reworded
  repeat of it is not caught. The check on solver specs does not have this gap, but parts or patches with other names
  make another spec.
- Two designs closer than the distance limit count as one. For a finer sweep, give the parameter a narrower range or
  lower `TRIBOS_RESEARCH_DUPLICATE_DISTANCE`.
- The thesis is written after the last round and reads the ledger, not the state. Its prompt has its own limit.
- The tests use scripted models. How a live model uses the shorter prompts and `inspect` has not been measured.

## Background

The design follows work on bounded context for long simulations (MarkovSim), budgeted design–build–test–learn campaigns
(Terminal-Bench-Science), and studies of context rot, compaction and observation masking. Their shared lesson here: keep
raw outputs outside the prompt behind stable references, and do not let a model rewrite the project's memory.
