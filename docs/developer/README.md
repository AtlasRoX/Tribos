# Tribos Developer Guide

> **Tribos**: Engineering & Scientific R&D Assistant  
> **Made by ChronoStrider Engineering**

This guide helps a new contributor set up Tribos, find the right part of the code, and get a change through the checks.
The rules for each part of the code (what to register where, what must never be done) are in
[AGENTS.md](https://github.com/AtlasRoX/Tribos/blob/main/AGENTS.md). Read it before your first change.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Development Environment](#development-environment)
3. [Project Structure](#project-structure)
4. [Main Subsystems](#main-subsystems)
5. [Code Quality and Security Tools](#code-quality-and-security-tools)
6. [Dependency Management](#dependency-management)
7. [Testing](#testing)
8. [Developer Tools for Measuring Tribos](#developer-tools-for-measuring-tribos)
9. [CI/CD Pipeline](#cicd-pipeline)
10. [Docker and Packaging](#docker-and-packaging)
11. [Security Practices](#security-practices)
12. [Common Development Tasks](#common-development-tasks)
13. [Troubleshooting](#troubleshooting)
14. [Contributing](#contributing)

---

## Quick Start

### Prerequisites

- Python 3.12 (CI uses 3.12; `uv` can install it: `uv python install 3.12`)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), the Python package manager
- Node.js 22 with npm, for the web app
- Git
- Optional: Docker or Podman, for the container sandbox and the continuum solvers
- Optional: Rust and PowerShell 7, only to build the Windows app

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/AtlasRoX/Tribos
cd Tribos

# 2. Install the Python dependencies (creates .venv)
uv sync --extra dev --frozen

# 3. Install the web dependencies
npm --prefix web ci

# 4. Optional: the git hooks
uv run pre-commit install

# 5. Check the installation
uv run python -c "import tribos; print('OK')"
```

### Configuration

Copy `.env.example` to `.env` in the repository root. The API reads it at startup, and git ignores it. For local work
two lines are enough:

```bash
TRIBOS_AUTH_MODE=disabled      # one local user, no login; for development only
OPENAI_API_KEY=...             # or the key of any other provider
```

Tribos favours no AI provider. [AI providers](../ai-providers.md) lists the built-in ones with their key variables, and
shows how to use a model on your own computer without a key. Every other variable is in the
[configuration reference](../configuration.md).

### Run it

```bash
# Terminal 1: the API on http://localhost:8000
uv run uvicorn app.backend.main:app --reload

# Terminal 2: the web app on http://localhost:3000
npm --prefix web run dev
```

`http://localhost:8000/api/health` shows whether the API is up and lists any router that failed to load. If the API runs
at another address, set `NEXT_PUBLIC_API_URL` for the web app.

---

## Development Environment

- **uv** installs the packages and manages the virtual environment. On Windows the interpreter is
  `.venv/Scripts/python.exe`, elsewhere `.venv/bin/python`.
- **pyproject.toml** holds the dependencies and the settings of pytest, ruff, mypy, pylint, bandit and coverage.
- **uv.lock** pins every package. `--frozen` installs exactly these versions.
- **hatchling** builds the Python package.
- **Next.js 16 and React 19** run the web app. This Next.js version differs from older ones: read `web/AGENTS.md` before
  you change anything in `web/`.

---

## Project Structure

```
Tribos/
├── tribos/                   # The research engine (Python package)
│   ├── agents/               # Orchestrator, query planning, prompts, citations
│   │   └── orchestration/    # The stages of one run: plan, gather, draft, verify, finalize
│   ├── agentic/              # Auto router, frameworks, plan graph, specialists, background jobs
│   │   ├── research/         # The research loop: charter, tests, ledger, judge, thesis
│   │   └── sandbox/          # Calcula: isolated execution of model-written Python
│   ├── extensions/           # Registers the tools, sources and hooks of each feature
│   ├── tools/                # Tool registry, web search, page reading, MCP client
│   ├── axiom/                # Symbolic mathematics and the verified mathematics agent
│   ├── dynamis/              # Numerical simulation, ODEs, PDEs, fitting
│   ├── physis/               # Constants, units, fluids, chemistry
│   ├── archivon/             # Literature search and evidence grading
│   ├── engcalc/              # Engineering calculators
│   ├── scientific/           # Contracts for fully specified computations
│   ├── substrate/            # Geometry inspection, materials, engineering standards
│   ├── continuum/            # 3D geometry, stress, flow and circuit studies
│   ├── verify/               # Checks of the finished answer
│   ├── writer/               # Facts computed before drafting, outline, copy edit
│   ├── memory/               # Threads, answer revisions, materials data and procedural memory
│   ├── utils/llm/            # AI providers and the model factory
│   ├── utils/memory/         # Research memory and the project store
│   ├── sources/              # Evidence sources and their keys (arXiv, DOI, ...)
│   ├── datasets/, papers/    # Uploaded data and papers
│   ├── vision/               # Questions given as photos or scans
│   ├── skills/               # Short procedures added to the drafting prompt
│   ├── files/, export/       # Files made from an answer; report and thesis export
│   ├── provenance/           # Run manifests and re-runs
│   ├── harness/              # Preflight checks and sign-off of artifacts
│   ├── config/               # Registry of every TRIBOS_* setting
│   ├── evals/                # Evaluation harness (developer tool)
│   ├── eval/ablation/        # Ablation suite (developer tool)
│   └── evolve/               # Harness configuration and the offline tuning loop
├── app/backend/              # FastAPI API: main.py, routers/, desktop.py (engine of the Windows app)
├── web/                      # Next.js web app
├── desktop/                  # Tauri shell and build scripts of the Windows app
├── docker/                   # Dockerfiles (API, web, sandbox, solvers) and compose.yml
├── scripts/                  # Maintenance scripts, e.g. gen_env_reference.py
├── tests/                    # Python tests; the web tests are in web/tests/
├── website/                  # Homepage, published with the documentation
├── docs/                     # Documentation (MkDocs)
├── pyproject.toml            # Dependencies and tool settings
├── uv.lock                   # Pinned versions
└── .pre-commit-config.yaml   # Git hooks
```

`tribos/evals` and `tribos/eval` are different packages. `evals` holds the test cases and their scoring. `eval/ablation`
runs experiments on the harness itself.

---

## Main Subsystems

### How a question is answered

`tribos/agents/authoritative_orchestrator.py` runs the stages in `tribos/agents/orchestration/` one after another:

1. **Plan:** read the question and choose the sources.
2. **Gather:** search the literature and run tools.
3. **Draft:** write the answer from the evidence. `tribos/writer/` computes requested values by code first.
4. **Verify:** check citations, equations and numbers against what the run observed.
5. **Finalize:** save the result and its record.

The phases in `tribos/agentic/` add to this: splitting a question into parts, planning tool calls, several specialists,
clarifying questions. [Auto routing](../agentic/auto-routing.md) decides which framework a question gets. The
[agentic system overview](../agentic/README.md) describes the design.

### Where to read more

| Package | What it does | Details |
| :--- | :--- | :--- |
| `tribos/agentic/research` | Works on one goal over many rounds. A test is replicated independently, and a judge applies fixed evidence rules. | [Research loop](../agentic/research-loop.md), [state between rounds](../agentic/markovian-research-loop.md) |
| `tribos/agentic/sandbox` | Runs model-written code in a container or, on Windows, an AppContainer. | [Security](../agentic/sandbox-security.md), [operations](../agentic/sandbox-operations.md) |
| `tribos/continuum` | Runs CAD, meshing, CalculiX, OpenFOAM and ngspice in an optional container image. The model writes typed specifications only. | [Continuum solvers](../agentic/continuum-solvers.md) |
| `tribos/utils/llm` | Lists the AI providers, resolves a model name and builds the client. Always get a model with `get_llm`. | [AI providers](../ai-providers.md) |
| `tribos/tools/web_search.py`, `browser.py` | Search the web and read pages. Every address passes a public-address check. | [Web search](../web-search.md) |
| `tribos/memory/procedural` | Keeps methods taken from verified findings. Off by default. | [Procedural memory](../agentic/procedural-memory.md) |
| `tribos/evolve` | Holds the harness configuration (`harness_config.yaml`) and an offline loop that proposes changes to it. | [Outer loop](../agentic/self-improving-outer-loop.md) |
| `tribos/vision` | Reads questions from images with OCR and vision models. | [Image reading](../agentic/image-reading.md) |

Facts about a project are kept separately from methods: the store is `tribos/utils/memory/project_store.py`, and
`tribos/agentic/project_memory.py` extracts the facts from runs.

### Verification

`tribos/verify/` checks the finished answer. The checks are written to leave a statement undecided rather than guess.

| Module | Job |
| :--- | :--- |
| `verifier.py` | Checks that citations and claims are supported by what the run observed |
| `math_claims.py` | Evaluates the equations in the answer again |
| `latex_math.py` | Reads LaTeX into SymPy without `eval` |
| `stated_units.py` | Calculates with units, and tells a converted value from a contradiction |
| `quantity_names.py` | Reads names with several letters, such as NTU and Re, as one quantity |
| `given_values.py` | Uses values that only the question states. It can confirm an equation, never contradict one |
| `units_audit.py` | Checks statements about units |
| `result_record.py` | The typed record of what a run computed |
| `physical.py` | Gates for geometry, meshes, simulations and circuits |
| `formal/` | Optional proof checking with Lean 4 |

### Windows app

`desktop/` is a Tauri 2 window around the exported web app. It starts the engine, `app/backend/desktop.py`, as a child
process. See [desktop/README.md](https://github.com/AtlasRoX/Tribos/blob/main/desktop/README.md) for building the
installer.

---

## Code Quality and Security Tools

The tools are configured in `pyproject.toml`. The last column says whether a finding fails CI.

| Tool | Command | In CI |
| :--- | :--- | :--- |
| Ruff, errors | `uv run ruff check tribos app tests scripts --select F,E9` | blocks |
| Ruff, all rules | `uv run ruff check tribos app` | report only |
| Bandit, high severity | `uv run bandit -c pyproject.toml -r tribos app --severity-level high` | blocks |
| Settings reference | `uv run python scripts/gen_env_reference.py --check` | blocks |
| Mypy, strict | see below | blocks for the listed modules |
| pip-audit | `uv run pip-audit` | blocks when the dependencies change, and weekly |
| Pylint | `uv run pylint tribos app` | report only |

Mypy is enforced only on modules that already pass it. The list is in
`.github/workflows/tests_scientific_validation.yml`. To check one of them:

```bash
uv run mypy --follow-imports=silent tribos/continuum tribos/verify/physical.py
```

Older code still has findings under the full rule sets. Fix the findings in the lines you change, and do not run
`ruff check --fix .` or `ruff format .` on the whole repository: the diff would hide your change.

### Pre-commit hooks

After `uv run pre-commit install`, these hooks run on the files of each commit:

1. **General checks:** large files, private keys, merge conflict markers, the newline at the end of a file
2. **Ruff**, with automatic fixes
3. **Bandit**, except on tests
4. **Web type check**, when TypeScript files in `web/` changed

Mypy, pip-audit and the tests are not part of the hooks. The format check is manual:

```bash
uv run pre-commit run ruff                                             # one hook, on the staged files
uv run pre-commit run --hook-stage manual ruff-format-check --files <file>
```

---

## Dependency Management

Avoid new dependencies. Look first at what `pyproject.toml` already has.

```bash
uv add "package==1.2.3"                    # runtime dependency
uv add --optional dev "package==1.2.3"     # development tool (the dev extra)
uv lock --upgrade-package package          # update one package in the lock file
uv sync --extra dev --frozen               # install what the lock file says
```

Commit `pyproject.toml` and `uv.lock` together. Some versions are pinned for a reason, for example NumPy 1.26; the
comments in `pyproject.toml` say why.

| Extra | Contents |
| :--- | :--- |
| none | What Tribos needs to run |
| `dev` | Tests, linters, security scanners, build tools |
| `vision` | OCR for questions given as images |
| `docs` | MkDocs and its plugins |

A runtime dependency must also be added to `desktop/check_runtime.py`, so that the Windows build tests it. The solvers in
`docker/continuum-requirements.txt` stay out of `pyproject.toml`.

---

## Testing

```bash
# The whole Python suite (several minutes)
uv run pytest -q -p no:cacheprovider

# One file, or the tests whose name matches
uv run pytest -q tests/test_datasets.py
uv run pytest -q -k "stated_units"

# With coverage, as CI does
uv run coverage run --source=tribos,app --omit="*/tests/*" -m pytest tests/ && uv run coverage report

# The web app
cd web
npm run typecheck && npx eslint src && npm test && npx next build
```

### Rules

- Tests run offline. `tests/conftest.py` removes keys, blocks every connection except to this computer, and uses a
  temporary data folder. Use the fakes in `tests/fakes.py` and `tests/agentic_fakes.py` instead of a real model.
- Every fix or feature gets a test, in a new file `tests/test_feat_<name>.py` or `web/tests/feat<Name>.test.mts`.
- Compare numerical results with an analytic solution where there is one.
- `tests/test_math_agent.py` checks that the mathematics agent never accepts a wrong answer. It must stay green.

### Markers

| Marker | Meaning |
| :--- | :--- |
| `network` | Needs the internet or a real model. Skipped unless `TRIBOS_LIVE_TESTS=1`, which uses your keys and may cost money |
| `integration` | Works across components, for example with the real solvers |
| `slow` | Takes more than a few seconds; leave out with `-m "not slow"` |
| `unit_mock` | Fully mocked |
| `live` | End to end against a running backend or a real model; only on demand |

The tests with real solvers need the solver image:

```bash
docker build -f docker/Dockerfile.continuum -t tribos-continuum:local .
uv run pytest -q -m integration tests/continuum -rs
```

---

## Developer Tools for Measuring Tribos

Tests show that the code works. These tools measure how good the answers are. Runs with a real model cost money.

| Tool | Question it answers | Start without a model | Guide |
| :--- | :--- | :--- | :--- |
| `tribos/evals` | How many cases does Tribos plan, retrieve and answer correctly? | `uv run python -m tribos.evals list` | [Evaluation harness](../evals.md) |
| `tribos/eval/ablation` | Does an optional layer earn its tokens and time? | `uv run python -m tribos.eval.ablation.cli run --dry-run --smoke --run-id rehearsal` | [Ablation suite](../agentic/ablation-suite.md) |
| `tribos/evolve` | Which small configuration change gives more verified answers, or the same for less? | `uv run python -m tribos.evolve.cli run --dry-run --iterations 5` | [Outer loop](../agentic/self-improving-outer-loop.md) |

- The numbers of a dry run come from a stand-in model and say nothing about a real one.
- Product code never imports the ablation suite, and imports only `tribos.evolve.config` from `tribos/evolve`.
- Never tune anything on the `sealed_test` split of the ablation tasks. Use `dev`.

---

## CI/CD Pipeline

The workflows are in `.github/workflows/`. Most run only when files they cover have changed.

| Workflow | What it does |
| :--- | :--- |
| `tests_tribos.yml` | Quality checks, the sandbox boundary, and the Python tests on Linux, macOS and Windows with a coverage gate of 75% |
| `tests_scientific_validation.yml` | The tests again with a coverage gate of 76%, ruff, and strict mypy on the listed modules |
| `tests_web.yml` | npm audit, lint, type check, tests and build of the web app |
| `tests_desktop.yml` | Exports the web app, then runs format check, clippy and tests of the Tauri shell |
| `continuum.yml` | Builds the solver image and runs the tests with real solvers |
| `evals.yml` | Offline evaluation on changes; live runs weekly and on demand |
| `security_audit.yml` | pip-audit on the locked versions, weekly and when dependencies change |
| `sonarcloud.yml` | Coverage, pylint and bandit reports for SonarCloud |
| `package_build.yml` | Builds the Python package and installs it on three systems |
| `docker_build.yml` | Builds and pushes the images for a version tag |
| `release.yml` | On `main`: version, changelog, package and images |
| `mkdocs_deploy.yml` | Publishes the homepage and this documentation |
| `pr-automation.yml` | Assigns and labels pull requests |

More detail is in [Workflows and CI](WORKFLOWS.md).

Releases are made by python-semantic-release from the commit messages: `feat:` raises the minor version, `fix:` and
`perf:` the patch version. It writes the version to `pyproject.toml` and `web/package.json`; do not change it by hand.

---

## Docker and Packaging

```bash
# API, web app and sandbox image, with a data volume; the ports are open to this computer only
docker compose -f docker/compose.yml up --build

# One image at a time
docker build -f docker/backend.Dockerfile -t tribos-backend .
docker build -f docker/web.Dockerfile --build-arg NEXT_PUBLIC_API_URL=http://localhost:8000 -t tribos-web web
docker build -f docker/sandbox.Dockerfile -t tribos-sandbox:local .
```

`NEXT_PUBLIC_API_URL` is fixed when the web image is built. It must be the address the browser uses for the API.

With this compose file the API container refuses to run model-written code, because it holds the keys and has no container
runtime. [Sandbox operations](../agentic/sandbox-operations.md) explains how to enable it.

```bash
uv build                              # Python package in dist/
uv run --extra docs mkdocs serve      # preview of the documentation
```

The Python package contains `tribos/` only, not the API or the web app.

---

## Security Practices

### Keys

- Keep keys in `.env` or in the environment. Never commit `.env`, and never put a key in a test, a log or a command line.
- A key goes only to its own provider. Do not build a model client yourself; use `get_llm`.

### Untrusted input

- Read mathematics from a user or a model with `parse_math` (`tribos/axiom/safe_expr.py`). Never call `eval`, `sympify`
  or `parse_expr` on it.
- Model-written code runs only in the sandbox. Without an isolated backend it is refused.
  `TRIBOS_SANDBOX_ALLOW_UNISOLATED=1` allows a guarded subprocess for local development; it is not an isolation boundary.
- Text from web pages and papers is data, never an instruction.

### Upload Security

Uploads go to the API: `POST /api/datasets` (`app/backend/routers/datasets.py`, `tribos/datasets/`) and
`POST /api/vision/read` (`app/backend/routers/vision.py`). Both:

- authenticate before the body is parsed;
- require a `Content-Length` and refuse one over the limit with 413;
- accept only listed file or image types, and check the content.

Datasets are stored under names the server generates; the uploader's file name is only shown. `GET /api/datasets/limits`
returns the accepted extensions and the limits (`TRIBOS_UPLOAD_MAX_MB_*`). The limit for images is
`TRIBOS_VISION_MAX_MB`.

### Vulnerable dependencies

`security_audit.yml` fails on any known vulnerability in `uv.lock`. A finding that was reviewed and accepted goes into
`PIP_AUDIT_IGNORE` in that file, with a comment. Dependabot version updates are switched off, so updates are made by hand.

---

## Common Development Tasks

### Before you commit

```bash
uv run ruff check tribos app tests scripts --select F,E9
uv run bandit -c pyproject.toml -r tribos app --severity-level high
uv run python scripts/gen_env_reference.py --check
uv run pytest -q -p no:cacheprovider
```

Run the web checks from [Testing](#testing) too if you changed `web/`. Stage the files you mean to commit by name.

### Add a setting

1. Add a `Setting(...)` to `tribos/config/settings.py`.
2. Read it with `get_bool`, `get_int`, `get_str` or another accessor of that module.
3. Run `uv run python scripts/gen_env_reference.py`. It writes `docs/configuration.md` and `.env.example`; do not edit
   them by hand.

### Add a tool

1. Register it with `registry.register(...)` in a module of `tribos/extensions/`. `physis.py` is a good example. List a
   new module in `EXTENSION_MODULES` in `tribos/extensions/__init__.py`.
2. Give it an existing domain, so that the planner and the specialists find it: `axiom`, `dynamis`, `physis`, `archivon`
   or `analysis`.
3. Write a precise description. Tools are selected by it.
4. Add a renderer in `tribos/agents/stem_evidence.py`. Without one, the model that writes the answer never sees the
   result.
5. Add a test with known answers.

To show the result as a card in the web app, add a component in `web/src/components/artifacts/` and an entry in its
`registry.tsx`.

### Add an API route

Put a router in `app/backend/routers/` and its module name in the router list in `app/backend/main.py`. Use
`get_current_user` for authentication and the limits in `app/backend/limits.py`.

### Add an AI provider

A user can add any provider with an OpenAI-compatible API in the settings page, without code. A built-in one is an entry
in `tribos/utils/llm/providers.py`. See [AI providers](../ai-providers.md).

---

## Troubleshooting

#### The API answers 401 or 503 to every request

Authentication is on by default. For local work set `TRIBOS_AUTH_MODE=disabled` in `.env` and restart the API.

#### The web app does not reach the API

Check `http://localhost:8000/api/health`. The API accepts the web app only from the addresses in `TRIBOS_CORS_ORIGINS`,
by default port 3000 on `localhost` and `127.0.0.1`.

#### Model-written code is refused

No isolated sandbox is available. Start Docker or Podman and build the sandbox image, or see
[Sandbox operations](../agentic/sandbox-operations.md).

#### A result says `solver_unavailable`

The continuum solvers are optional. Build their image as described in
[Continuum solvers](../agentic/continuum-solvers.md).

#### A test fails because of a blocked connection

The test tried to reach the network. Use a fake, or mark it `@pytest.mark.network` if it really needs the internet.

#### CI says the settings reference does not match

Run `uv run python scripts/gen_env_reference.py` and commit the two files it writes.

#### The Python environment is broken

Delete `.venv` and run `uv sync --extra dev --frozen`. Keep `uv.lock`: without it you get other versions than CI.

---

## Contributing

1. Read [Contributing](../CONTRIBUTING.md). For a larger change, open an issue first.
2. Create a branch from the latest `main`.
3. Make the change with its test, and run the checks above.
4. Write the commit message in the [Conventional Commits](https://www.conventionalcommits.org/) form, for example
   `fix(verify): ...`.
5. Open a pull request.

Planned work is in the [feature roadmap](../FEATURE_ROADMAP.md).

### Tool documentation

- [uv](https://docs.astral.sh/uv/), [Ruff rules](https://docs.astral.sh/ruff/rules/),
  [mypy](https://mypy.readthedocs.io/en/stable/config_file.html), [pre-commit](https://pre-commit.com/)
- [Bandit](https://bandit.readthedocs.io/), [pip-audit](https://pypi.org/project/pip-audit/)
- [SonarCloud setup for this project](SONARCLOUD_SETUP.md)
