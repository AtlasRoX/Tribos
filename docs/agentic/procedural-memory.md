# Procedural memory

Project memory keeps facts. Procedural memory keeps methods: how to set up a stiff kinetics problem and check its
invariant, how to lay out a convergence study, which change repaired a Lean proof. A method is stored only when it comes
from a finding with a passing verification seal, and it is only ever offered as a template. Whatever is computed with it
goes through the same checks as everything else.

The code is in `tribos/memory/procedural/`, the connection to runs in `tribos/agentic/procedural_memory.py`.

## Switch it on

It is off by default. Set `TRIBOS_PROCEDURAL_MEMORY_ENABLED=1` and restart the server. Each sealed finding then costs one
or two extra model calls in the background, with the model of the run.

## What gets in

A proposal passes four gates in `admission.py`. All of them are deterministic.

1. **Seal.** The seal is worked out again from the finding's own record. A label is never enough.

   | Seal | What the record must show |
   |---|---|
   | `Lean-verified` | Lean status `verified`, a passed check, and code without `sorry`, new axioms or other escapes |
   | `certified_exact` | a second implementation agrees and every compared quantity is the same exact integer |
   | `replicated` | a second implementation agrees on every quantity |
   | `converged_simulation` | a mesh-convergence study that converged, an error estimate within the solver's limit, no warnings, and a run whose answer was verified |

   Prose, cited statements, single computations, disputed results and runs that were not evaluated have no seal.
2. **Lineage.** The template must be built from the code that earned the seal. It may import only modules that code
   imported, and at least 60% of the routines, options and names it uses must appear there.
3. **Duplicates.** The same procedure is merged and its new source recorded. A close variant becomes a new version. A new
   version keeps every precondition and limit of the old one, and regimes can only become narrower. A procedure that was
   quarantined or rejected does not come back by being proposed again.
4. **Smoke test.** The template and its test run in the hardened sandbox: no network, at most 5 seconds, no `eval`. The
   test must assert something about the template. A failure or a timeout quarantines the version. If the sandbox cannot
   run, the skill stays a candidate and nothing is assumed.

Text that contains instructions to a model is refused as well.

Lean templates cannot run in the Python sandbox. They go to the Lean checker with the same 5 second limit, and code that
could execute commands while Lean reads it (`#eval`, `run_cmd`, `IO`, macros, `set_option`) is refused first.

## The record

There are three kinds with one schema (`models.py`): `atomic_skill`, `workflow_dag` (steps with dependencies) and
`pitfall_card` (a recorded failure and the change that avoided it). `engines`, `preconditions` and
`validity_envelope.not_applicable_when` are required. The envelope can also state regimes of dimensionless groups, units
and assumptions.

Versions are written once, to `procedural.db` beside the projects store. Status changes are logged with their reason:

- `candidate` becomes `verified`, `quarantined` or `deprecated`.
- `verified` becomes `quarantined` or `deprecated`. Verifying a new version deprecates the one it replaces.
- `quarantined` becomes `candidate` again through a new smoke test, or `deprecated`.

No skill is deleted by maintenance or review. Deleting a project erases its skills, and `DELETE /api/memory/clear` erases
the caller's own.

## How skills are written

`distiller.py` runs in the background after a sealed finding, so it never delays an answer. An unsealed finding costs no
model call. The model sees the verified code as marked data, without paths or addresses, and proposes a general version.
Code then refuses a proposal that still holds a path, an address, one of the finding's results or a constant of the
original problem that is not a named argument. One round of corrections is allowed.

A pitfall card is accepted only when its failure matches a recorded error: a failed earlier attempt at the same test, a
failed cell, or Lean code that was rejected before the repair.

Sources today are research findings (compute, simulate, estimate, prove), Lean proofs in a chat, and converged
`dynamis_solve_pde` runs in a chat. For a PDE run the template is the tool call, because no other code ran.

## How skills are used

`retriever.py` filters first: `verified` only, readable by the caller, for an engine about to be used, not excluded by the
question or by a stated value outside a regime, and matching a domain tag or a precondition. What is left is ranked by
BM25 and by similarity (the embedding model in `TRIBOS_TOOL_EMBEDDINGS` if one is set, else character trigrams). At most
3 skills and 6000 characters reach a prompt, whatever the caller asks for. A skill that does not fit is left out whole.

They arrive as `<procedural_reference>` data in the user message, never in the system prompt, escaped and with
instruction-like text removed.

| Sees recalled skills | Does not |
|---|---|
| the planner, when it writes tool calls | the writer of the answer, so a method cannot be cited |
| the analyst, when it writes code for attached data | the verifier |
| the first run of a research test, and the author of a Lean proof | the replication of a research test |

The replication is left out on purpose. Two implementations that start from one template are not independent, and the
`replicated` seal would mean less.

## Health

Each run counts once for every skill it recalled: verified, failed, or no verdict. After 4 runs with a verdict, a pass
rate below 50% quarantines the skill. A failure of the model service is not counted.

The periodic sweep (`TRIBOS_MAINTENANCE_INTERVAL_H`) repeats a smoke test after 7 days, or at once when NumPy, SciPy,
SymPy or Pint changed version. A skill quarantined by its smoke test can be checked again. One quarantined for its results
needs a new version from a new sealed finding.

## Projects and review

A finding made in a project goes to the project and waits for an owner or editor. Approval runs the smoke test again and
cannot replace it. Viewers can read, and a non-member gets 404.

| Route | Purpose |
|---|---|
| `GET /api/projects/{id}/skills?status=&review_status=` | list |
| `GET /api/projects/{id}/skills/{skill_id}/history` | versions and events |
| `POST /api/projects/{id}/skills/{skill_id}/review` | `{version, decision: approve or reject, note?}` |
| `POST /api/projects/{id}/skills/{skill_id}/retire`, `.../recheck` | `{version}` |

The same routes without the review exist for the caller's own skills under `/api/skills`. No route creates or edits a
skill: edited code would no longer be the code that was verified. The web interface has no page for skills yet.

## Evaluations and reruns

Reruns and evaluations never recall or store skills, even when the setting is on. The outer loop
([self-improving-outer-loop.md](self-improving-outer-loop.md)) forces it off. To measure what the memory adds, run the
same suite twice and compare tokens and verified answers:

```bash
export TRIBOS_PROCEDURAL_MEMORY_ENABLED=1
uv run python -m tribos.evals run --suite <suite> --level answer --procedural-memory off
uv run python -m tribos.evals run --suite <suite> --level answer --procedural-memory on
uv run python -m tribos.evals compare <first run folder> <second run folder>
```

An evaluation run reads the skills of the evaluation user (`EVAL_USER` in `tribos/evals/runner.py`), and it writes none.
That library has to be filled first. **No such comparison has been run yet**, so there is no evidence so far that the
memory saves tokens or raises the share of verified answers. That is why it is off by default.

## Limits

- The seal covers the finding, not the generalisation. The smoke test is a small example written by a model.
- The 5 second limit includes the start of the sandbox. On a Windows laptop a template that imports SciPy took about 4
  seconds, so a busy machine can time out a sound skill. `recheck` gives it another run.
- Preconditions and exclusions are matched by words. A question that describes a situation in other words can pass.
- The 60%, 85% (duplicate) and 50% thresholds are choices, not measured optima.
