# AGENTS.md: guide for AI coding agents working on Tribos

Tribos is a multi-agent research assistant for engineering, physics and mathematics:

- **Backend:** a FastAPI app in `app/backend`.
- **Agent pipeline:** `tribos/`, written in Python 3.12.
- **Frontend:** Next.js 16 / React 19 in `web/`. Read [web/AGENTS.md](web/AGENTS.md) before any web work, because this Next.js version differs from older ones.
- **Windows app:** a Tauri 2 shell in `desktop/` around the same frontend and backend. See [desktop/README.md](desktop/README.md).

Work to pick up next is in [docs/FEATURE_ROADMAP.md](docs/FEATURE_ROADMAP.md). The audit of version 1.49.1 and its remediation log are in [the internal notes](the internal notes); earlier audits and repair reports are in [docs/history/](docs/history/).

## Setup and commands

```bash
uv sync --extra dev                      # Python deps (.venv); on Windows the interpreter is .venv/Scripts/python.exe
uv run pytest -q -p no:cacheprovider     # full suite; baseline 9047 passed, 51 skipped, 0 failed
uv run ruff check tribos app tests scripts --select F,E9   # blocking CI gate
uv run bandit -c pyproject.toml -r tribos app --severity-level high   # blocking CI gate
uv run python scripts/gen_env_reference.py   # regenerate docs/configuration.md + .env.example after adding settings
uv run python scripts/gen_env_reference.py --check   # CI gate
uvicorn app.backend.main:app --reload    # API on :8000 (TRIBOS_AUTH_MODE=disabled for local dev)

cd web && npm ci
npm run typecheck && npx eslint src && npm test && npx next build   # all must pass (eslint: 0 errors)
npm run dev                              # UI on :3000
```

Never commit `.env`. Tests must not need the network: use the fakes in `tests/fakes.py` and `tests/agentic_fakes.py`.

## Architecture map

- **Tools.** Each extension module in `tribos/extensions/<name>.py` calls `registry.register(...)` (see `dynamis.py`, `axiom.py`, `physis.py`).
  - New modules must be listed in `EXTENSION_MODULES` in `tribos/extensions/__init__.py`.
  - Give a new tool an existing domain so the agentic planner and specialists route it with no extra wiring:

    | Domain | Use it for |
    | :--- | :--- |
    | `dynamis` | numerical work and simulation |
    | `physis` | constants, units, materials, engineering reference |
    | `axiom` | symbolic work and proofs |
    | `archivon` | literature and papers |
    | `analysis` | code execution |

  - Write a precise tool description: the planner and `tribos/agentic/tool_retrieval.py` select tools from it.
- **Specialist engines.**

  | Engine | Package | Built on |
  | :--- | :--- | :--- |
  | Axiom (symbolic) | `tribos/axiom` | SymPy |
  | Dynamis (numerical, ODE) | `tribos/dynamis` | SciPy |
  | Physis (constants, units) | `tribos/physis` | CODATA, Pint |
  | Archivon (literature) | `tribos/archivon` | |
  | Calcula (sandboxed Python) | `tribos/agentic/sandbox` | |

- **Parsing user or model maths.** Always use `tribos/axiom/safe_expr.py` (`parse_math`) or `tribos.axiom.engine.safe_parse_expr`. Never call `eval`, `sympify` or `parse_expr` directly on untrusted strings.
- **Evidence for the answer-writing model.** `tribos/agents/stem_evidence.py` renders STEM tool results into the evidence block, and `tribos/agents/prompts.py` builds the prompts.
  - A tool without an entry in `TOOL_RENDERERS` is shown as generic JSON, cut at 3,000 characters: enough for a short
    result, but a longer one loses whatever comes last. Give such a tool a renderer. Every `axiom_*` tool has one.
  - A renderer must show every value an answer may need, with enough digits to state it precisely.
- **Response layer.** `tribos/writer/` turns checked results into a readable answer (wired in `tribos/agents/orchestration/presentation.py`):
  - `facts.py` computes requested values by code before drafting (initial-value problems: exact solution checked by substitution, oscillator parameters, values at requested points, RK4 comparison), rendered as `<computed_results>`;
  - `outline.py` reads the user's own numbered tasks, so answers follow the user's numbering;
  - `lint.py` and `editor.py` keep internal ids (q1, req-2), pipeline jargon and raw computer-algebra syntax out of answers. The copy edit is accepted only if it adds no number and drops no citation.
  - Never put internal ids or tool names into writer-facing instructions as heading examples.
- **Result keys.** Result-key constants live in `tribos/agents/result_keys.py`. Evidence keys (arXiv, DOI, zbMATH, MR, ADS) are normalised only through `tribos/sources/keys.py`.
- **Result cards in the UI.**
  - A tool result reaches the browser as `execution_artifacts[<key>]`.
  - Classic path: `tribos.extensions.hooks.register_artifact_builder`. Agentic phases write `execution_artifacts` directly.
  - Web cards go in `web/src/components/artifacts/<Card>.tsx`, with one entry added to `web/src/components/artifacts/registry.tsx` (`{ key, Component }`). `MessageArtifacts.tsx` renders every registered card automatically.
- **Verification.**
  - `tribos/verify/verifier.py` grounds citations and checks claims.
  - `tribos/verify/math_claims.py` re-evaluates the answer's equations; `stated_units.py` calculates with units and tells
    a converted value from a contradiction; `quantity_names.py` finds names such as NTU and Re; `given_values.py` reads
    values that only the question states (they confirm an equation, never contradict one); `second_values.py` tells a size
    that is chosen after the calculation, or the value of another case, from a contradiction.
  - The math agent (`tribos/axiom/agent.py`) has a zero-false-accept gate in `tests/test_math_agent.py`, which must stay green.
  - The chemistry agent Chemeia (`tribos/agentic/chem_agent.py`, `TRIBOS_CHEM_AGENT`) runs on organic-chemistry
    questions:
    - the model writes each intermediate and the target compound as SMILES;
    - RDKit checks every structure and matches the target to the answer options (`tribos/physis/chemistry.py`,
      `tribos/physis/names.py`, then OPSIN in `tribos/physis/opsin.py` when Java is installed);
    - for "which starting materials give X" it counts the atoms of each option against X;
    - a mismatch gets one repair round.

    Its evidence says that code checked the structures, not the chemistry.
  - Majority voting over several drafts for choose-one questions is opt-in (`TRIBOS_MC_VOTES`,
    `tribos/agents/orchestration/mc_vote.py`). An independent cross-check of the answer was removed:
    measured, it only turned right answers wrong. Do not add it back without a benchmark that shows a gain.
- **Public mirror.** github.com/AtlasRoX/Tribos is built from `main` by `scripts/sync_public.py`.
  - The script leaves out internal material: audit reports, history, plans, the benchmark records, CLAUDE.md and the
    agent rules.
  - Mark any private passage inside a public file with `<!-- private -->` ... `<!-- /private -->`.
  - Never push `main` to the public remote directly.
- **Sandbox.** `tribos/agentic/sandbox/runner.py` and `policy.py` provide a runtime IO guard, SymPy parser hardening and resource limits. Any tool that executes code must be:
  - classified `executes_code` in `tribos/agentic/plan_graph.tool_capabilities`;
  - refused for replay in `tribos/provenance/rerun.py` (`UNSAFE_TOOL_RE`).
- **Settings.** Every `TRIBOS_*` env var must be a `Setting(...)` in `tribos/config/settings.py`. Then regenerate the docs with `gen_env_reference.py`; CI checks that they match.
- **API routers.** Optional routers go in the router list in `app/backend/main.py` (around line 125). Use `get_current_user` for auth and the per-user limits in `app/backend/limits.py`.
- **Lean labels.** "Lean-verified" says only that Lean accepted one statement, which may be weaker than the claim. Wherever
  the label is shown, show the statement beside it (`lean_statement` in `tribos/verify/formal/prove.py`).
- **Windows app.** `desktop/src-tauri` bundles the web UI as a static export (`TRIBOS_DESKTOP=1 npx next build`) and
  starts the engine, `app/backend/desktop.py`, with the bundled Python.
  - Shell and engine exchange JSON lines over stdin/stdout; the module docstring of `desktop.py` is the protocol. Never
    print to the real stdout there, and never put a key or token on a command line.
  - The engine's port and token change on every launch. Browser storage must be filed under `DESKTOP_HISTORY_KEY`
    (`web/src/lib/desktop.ts`), never under the address.
  - The page may call only the commands listed in `build.rs` and granted in `capabilities/main.json`.
  - Save files with `saveFile` (`web/src/lib/saveFile.ts`) and copy with `copyText` (`web/src/lib/clipboard.ts`): they
    tell the user what happened. For any other short message use `pushAlert` (`web/src/lib/alerts.ts`).
  - Keep `import app.backend.main` light: heavy packages are imported on first use and warmed up after start.
- **Research projects.** `tribos/agentic/campaign.py` stores and drives them. Loop mode (the default in the app) is `tribos/agentic/research/`: charter, parallel tests with independent replication, findings ledger, a judge with deterministic evidence rules, adaptive stopping, time estimate and a thesis. Thesis exports (Chromium PDF, DOCX, bundle) are `tribos/export/thesis.py`; the web view is `web/src/components/campaigns/ResearchLab.tsx`. See [docs/agentic/research-loop.md](docs/agentic/research-loop.md).
  - Between rounds only the `CampaignState` travels, worked out by `state_reducer.reduce_state` (pure code, fixed token ceiling). Never pass a transcript, an earlier analysis or a model-written summary to the judge or the planner.
  - Every run passes the duplicate guard (`param_registry.RunClaims`) before it starts. Snapshots in `artifacts/state/` are only ever added. See [docs/agentic/markovian-research-loop.md](docs/agentic/markovian-research-loop.md).
- **Harness tuning.** Routing weights, context-gate, budget and retry values are read from `tribos/evolve/harness_config.yaml` (schema and bounds: `tribos/evolve/config.py`); change a value there, not in the module. `tribos/evolve/` also holds the offline outer loop that proposes such changes behind an evaluator firewall. It is a developer tool: product code may import `tribos.evolve.config` only. See [docs/agentic/self-improving-outer-loop.md](docs/agentic/self-improving-outer-loop.md).
- **AI providers.** Tribos favours no provider. `tribos/utils/llm/providers.py` lists them and resolves a model name; get a model with `get_llm`, never by building a client. Never name a model or provider as a default in code: use `default_model()`. The one exception is `FALLBACK_MODEL` in `llm_factory.py`, which is off unless `TRIBOS_LLM_FALLBACK` is set. A key goes only to its own provider (`bind_key`), and a field a provider refuses is corrected in `compat.py`, not at the call site. See [docs/ai-providers.md](docs/ai-providers.md).
- **Web pages.** `tribos/tools/web_search.py` searches and reads pages; `tribos/tools/browser.py` renders pages that need JavaScript. Every address goes through the public-address checks there: never fetch a user's or a page's URL another way. Never try to get past a bot check, and never render a page that refused the plain request. Page text is untrusted data in every prompt. See [docs/web-search.md](docs/web-search.md).
- **Ablations.** `tribos/eval/ablation/` measures on live models whether an optional layer earns its cost (`python -m tribos.eval.ablation.cli`). It is the second developer tool: it uses the outer loop's benchmark and `tribos/evals`, product code never imports it, and the desktop package leaves it out. A pinned task file is never edited: add a version. Never tune prompts, conventions, rules or settings on the `sealed_test` split of `tasks/v2`; `dev` is for that. Every optional layer has a switch in `LayerToggleConfig`, and a new one needs its own. Only `verified` counts as a pass. See [docs/agentic/ablation-suite.md](docs/agentic/ablation-suite.md).
- **PLE benchmark.** `tribos/eval/ple/` runs Tribos as an agent on the engineering tasks of google-research/ple (`python -m tribos.eval.ple.entry` makes the entry folder). It is a developer tool too. Never commit task files of the dataset: its terms forbid reposting them. See [docs/agentic/ple-benchmark.md](docs/agentic/ple-benchmark.md).
- **Projects.** The store is `tribos/utils/memory/project_store.py` (SQLite) and the API is `app/backend/routers/projects.py`. Facts extracted from runs come from `tribos/agentic/project_memory.py`. In the browser, chats live in localStorage (`web/src/services/localStorageService.ts`).
- **Procedural memory.** `tribos/memory/procedural/` keeps methods, not facts, and is off by default (`TRIBOS_PROCEDURAL_MEMORY_ENABLED`). Skills enter only through `AdmissionGate.admit`, which works out the verification seal from the finding itself; add no other way in. Recalled skills are data for the stages that write code or plans: never pass them to the answer writer, the verifier or a replication run. Evaluations and reruns keep it off. See [docs/agentic/procedural-memory.md](docs/agentic/procedural-memory.md).
- **Continuum solvers.** `tribos/continuum/` runs CAD, meshing, CalculiX, OpenFOAM and ngspice in an optional container image; `tribos/verify/physical.py` holds the gates. A model writes typed specs only, never scripts, decks or netlists. A seal is always worked out from the checks (`studies.holds`), never read from a stored verdict. A missing solver is `solver_unavailable`, never an estimate. Keep the solver packages out of `pyproject.toml`. See [docs/agentic/continuum-solvers.md](docs/agentic/continuum-solvers.md).

## Conventions

- Match the surrounding code: comment density, naming, idiom, and a line length of 120.
- Python uses type hints and `from __future__ import annotations`. TypeScript has no new `any`.
- Every fix or feature gets a test, in a new file `tests/test_feat_<name>.py` or `web/tests/feat<Name>.test.mts`. Verify numerics against analytic results.
- Avoid new dependencies. Available already: numpy, scipy, sympy, pint, pandas, matplotlib, pypdf, python-docx, fpdf2, h5py.
- The product is STEM only. Biomedical leftovers are guarded by `tests/test_no_biomedical_leftovers.py`; don't reintroduce any.
- A SQLite store wraps its connection in `replacing_damaged` (`tribos/utils/storage.py`): a file whose tables cannot be listed is put aside under a new name and reported by `/api/health`, never deleted or written over; in a file that opens, a query that meets a damaged page fails alone. A failed read must never count as "empty" when the result is saved again.
- Be honest by design: report results as unverified, partial or unavailable rather than guessing or claiming success.
