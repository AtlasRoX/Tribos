<p align="center">
  <img src="docs/assets/readme/banner.jpg" alt="Tribos: your research partner for engineering and science" width="100%">
</p>

<p align="center">
  <a href="#see-it-work"><b>Demo</b></a> &nbsp;·&nbsp;
  <a href="#what-tribos-does"><b>Features</b></a> &nbsp;·&nbsp;
  <a href="#the-model-behind-tribos"><b>Model</b></a> &nbsp;·&nbsp;
  <a href="#how-tribos-keeps-answers-honest"><b>Anti-hallucination</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#tribos-for-windows"><b>Windows app</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="docs/index.md"><b>Docs</b></a>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js 16" src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white">
  <img alt="Windows app built with Tauri 2" src="https://img.shields.io/badge/Windows%20app-Tauri%202-24C8DB?logo=tauri&logoColor=white">
  <img alt="Lean 4" src="https://img.shields.io/badge/Lean-4-3949AB">
  <img alt="SymPy and SciPy" src="https://img.shields.io/badge/SymPy%20%C2%B7%20SciPy-exact%20%2B%20numeric-8CAAE6?logo=scipy&logoColor=white">
</p>

---

**Tribos** (*τρίβος*, "a worn path, diligent inquiry") is a research partner for engineering, physics and
mathematics. Ask a question in plain language, or show it a photo of a problem. Tribos plans the work, runs real
tools (computer algebra, numerical solvers, a Python sandbox, physical constants, the literature and a Lean 4 proof
checker), writes the answer with every formula on the page, and tells you **which claims were checked, and how**.

For questions that need more than one answer, Tribos runs a **research project**: round after round of computations,
simulations and proofs until it reaches a conclusion, then writes the result up as a **thesis** you can export.

Use it as a [**Windows app**](#tribos-for-windows) that needs no Python, Node.js or Docker, or run it as a
[web app](#quick-start) on your own machine or server.

## See it work

<p align="center">
  <a href="https://youtu.be/yac5XH8Yyl8">
    <img src="docs/assets/readme/demo-thumbnail.jpg" alt="Watch the 3-minute Tribos demo on YouTube" width="88%">
  </a>
  <br>
  <a href="https://youtu.be/yac5XH8Yyl8">
    <img alt="Watch on YouTube" src="https://img.shields.io/badge/Watch%20on-YouTube-FF0000?logo=youtube&logoColor=white&style=for-the-badge">
  </a>
  <br>
  <sub>Three minutes, recorded from the running app: an engineering question, a problem read from a photo, a research
  project with a Lean-verified theorem and its thesis, and a simulation you can explore.</sub>
</p>

## What Tribos does

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/readme/s1-formulas.jpg" alt="An engineering answer with every formula worked out">
</td>
<td width="50%" valign="top">

### Ask anything

Type an engineering, physics or mathematics question. Tribos routes it, plans the steps and calls the tools that do
the arithmetic, so the answer is **derived, not guessed**:

- every formula and every intermediate number on the page, rendered with KaTeX;
- engineering calculators for beams, columns, pressure vessels (ASME VIII-1), shafts, bolts, fatigue, pipe flow and
  heat exchangers, each with its reference and validity limits;
- unit and dimension checks on the written answer, its equations re-evaluated, and its stated result compared with
  them before you see it. What could not be checked is reported as not checked: most claims in words are in that group;
- organic-chemistry questions worked by a chemistry agent, with every structure checked by code (formula,
  stereodescriptors, NMR environments) and matched to the answer options;
- a plan panel that shows each step and how it was checked;
- web search and page reading without a key: put a link to a page or PDF in the question and it is read as a source.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Read a problem from a photo

Attach a picture of a problem. Before anything is solved, Tribos reads it **four ways**: two text recognizers
(Tesseract and Indra OCR) and two separate readings by a vision model. The readings are compared as canonical
LaTeX; when they disagree, a review pass settles the differences and repairs the transcription.

You see the result rendered as math, side by side with the image, with a status line such as *"read by two text
recognizers; two separate vision readings agreed"*, and you can edit it before sending.

</td>
<td width="50%" valign="top">
<img src="docs/assets/readme/s2-read.jpg" alt="A photographed olympiad problem transcribed to LaTeX">
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/readme/s3-overview.jpg" alt="A research project: the loop orbit, status and where the research stands">
</td>
<td width="50%" valign="top">

### Run a research project

Give Tribos an open question and it works like a lab:

1. **Charter**: deliverables, hypotheses with falsification criteria, and a graph of tests.
2. **Rounds**: tests run in parallel (compute, simulate, prove, literature); failures retry with a different method.
3. **Findings ledger**: every result keeps its numbers, code, plots and a **verification seal**.
4. **Judge**: decides what is done, refuted or still open, under deterministic evidence rules: nothing is marked
   done without a passing finding behind it.
5. **Adaptive stopping**: it stops on a conclusion, on stagnation or at a safety ceiling, and says which.

Between rounds only a compact state of fixed maximum size is passed on, so prompts do not grow with the project, and a
repeat of a finished test reuses the earlier finding.

A live time estimate shows how long the work has left.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Proofs you can trust

Theorems are formalised in **Lean 4** and repaired until they compile. A result is labelled *Lean-verified* only on a
clean compile with no `sorry`, after an axiom audit (`#print axioms`) that rejects anything beyond Lean's standard
axioms. Everything else is labelled with what it really is: certified by interval or exact arithmetic, replicated by two
independent implementations, computed once, sourced from the literature, or reasoned.

</td>
<td width="50%" valign="top">
<img src="docs/assets/readme/s3-proof.jpg" alt="A Lean-verified theorem with its proof">
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/readme/s3-thesis.jpg" alt="The thesis reader with contents, figures and export buttons">
</td>
<td width="50%" valign="top">

### From findings to a thesis

When the work is done, Tribos writes it up chapter by chapter: abstract, background with citations, research design,
methods, results with numbered figures and tables, theorems and proofs, discussion, conclusion with a verdict per
hypothesis, and appendices with the code of every finding.

Every number in the thesis is checked against the findings ledger. Export it as **PDF, Word, Markdown, HTML** or a
**reproducibility bundle** with the code and data.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Compute and simulate

Describe a simulation and Tribos writes the Python, runs it in a **sandbox** (NumPy, SciPy, SymPy, Pandas, Pint,
Matplotlib) and brings back the plot. The code behind every chart is one click away.

- ODE and PDE solvers with convergence studies and conservation checks;
- an **Explore** panel: trajectories, phase portraits, bifurcation sweeps and parameter changes, live;
- fit models to your own CSV, Excel, HDF5 or MAT data;
- uncertainty propagation (GUM and Monte Carlo) with CODATA constants and units;
- optional [3D geometry, stress, flow and circuit studies](docs/agentic/continuum-solvers.md) with CadQuery, CalculiX,
  OpenFOAM and ngspice, in a container image of their own.

</td>
<td width="50%" valign="top">
<img src="docs/assets/readme/s4-plot.jpg" alt="A damped oscillator simulated in the sandbox and plotted">
<br><br>
<img src="docs/assets/readme/s4-phase.jpg" alt="The phase portrait of the oscillator in the Explore panel">
</td>
</tr>
</table>

<p align="center">
  <img src="docs/assets/readme/s3-findings.jpg" alt="The findings wall with replicated results, checked numbers and charts" width="88%">
  <br>
  <sub>The findings wall: each result with its checked numbers, charts and verification seal.</sub>
</p>

## The model behind Tribos

Use the AI provider you prefer. **OpenAI (GPT), Anthropic (Claude), Google (Gemini), Meta, xAI, DeepSeek, Mistral,
OpenRouter, Groq, Together AI and NVIDIA** need only a key; **Ollama** and **LM Studio** run models on your own computer.
You can add any other service with an OpenAI-compatible API by its address. Set up several and pick a model per question.

The model does the reasoning; deterministic tools do the arithmetic, and independent checkers decide what counts as
verified. That holds whichever model you choose.

| Role | What the model does |
| :--- | :--- |
| **Routing and planning** | Reads the question, picks the architecture, and plans a graph of tool calls that run concurrently. |
| **Specialist agents** | Drives the five domain agents and the supervisor, swarm and debate frameworks through tool calls. |
| **Mathematics agent** | Takes over when the deterministic strategy ladder finds no checked answer, and repairs failed steps. |
| **Vision** | Two separate readings of a photographed problem, then review and repair when they disagree. |
| **Formal proofs** | Formalises statements in Lean 4 and repairs them from the compiler's errors. |
| **Research loop** | Writes the charter, analyses each round, judges the evidence and writes the thesis chapter by chapter. |
| **Writing** | Turns checked results into a derivation-first answer, and optionally a copy edit that may not add or change a number. |

Tribos maps its effort levels (*low*, *medium*, *high* and *ultra*) onto the levels each provider has, so quick lookups
stay fast and research work gets deep reasoning. Claude decides itself how long to think. A key is sent only to the
provider it belongs to. Setup, and how providers differ: [docs/ai-providers.md](docs/ai-providers.md).

## How Tribos keeps answers honest

Tribos treats the model's draft as a set of claims to check, not as the answer. Verification is **deterministic first**:
every identifier, figure and equation in the draft is checked against what *this run* actually retrieved or computed.
Model judges may only downgrade a verdict, never upgrade one, and a check that evaluated nothing never counts as a pass.

```mermaid
flowchart LR
    D["Draft<br/>cleaned up by code"] --> CA["Claim audit<br/>citations · figures · units"]
    D --> MA["Math audit<br/>equations re-evaluated with SymPy"]
    CA --> P{"Passes?"}
    MA --> P
    P -- "no" --> R["One bounded revision<br/>from the defect list, no new facts"]
    R --> RV["Re-verified; kept only if better"]
    RV --> X["Contradicted sentences removed<br/>a failing answer carries a notice"]
    X --> A
    P -- "yes" --> A["Answer with its status:<br/>verified · checked · failed · not evaluated"]
```

### Anti-hallucination, layer by layer

| Layer | What it does | Where |
| :--- | :--- | :--- |
| **Grounding rules** | The writer may cite only identifiers that appear in this run's evidence, may describe a check only if it passed, and states plainly what could not be found ("negative knowledge") instead of filling the gap. | `tribos/agents/prompts.py` |
| **Claim audit** | Every cited DOI, arXiv, zbMATH or MR id must come from this run's tool output or retrieved passages, or it is a critical defect; retracted papers are vetoed. Each sentence that cites a source or reports a figure must be grounded in one passage: same numbers, same units, no opposite polarity. Simulated values must lie on the computed trajectory. | `tribos/verify/verifier.py` |
| **Math audit** | Parses the answer's LaTeX and tables, binds the question's own values, and re-checks equations and derivatives with SymPy; numbers in a table must round from the computed values. It calculates with units inside a formula, tells a converted value from a contradiction, and can use values the question gives only in words. | `tribos/verify/math_claims.py`, `tribos/verify/stated_units.py` |
| **Bounded revision** | A failing draft gets one revision, fed the structured defect list and forbidden to add facts, citations or numbers. It is re-verified and kept only if it scores at least as well; contradicted sentences are then removed, and an answer that still fails shows a verification notice. | `tribos/agents/orchestration/verify.py` |
| **Honest status** | *Verified* only when every material claim was checked and supported; *checked*, *failed* and *not evaluated* are kept apart. The mathematics agent reports `verified`, `partially_verified`, `unverified` or `failed`, re-deriving each check from the original question, never from its own arguments. | `tribos/verify/`, `tribos/axiom/verifier.py` |
| **Counter-evidence** | Before drafting, searches for limitations and counterexamples and makes the writer address any conflict; afterwards, rechecks the answer's claims against them. | `tribos/agentic/counter_evidence.py` |
| **Gap-driven re-retrieval** | Hedged or unsupported sentences become new searches; the answer is rewritten only if new, on-topic evidence arrives. | `tribos/agentic/gaps.py` |
| **NLI judge** | A semantic entailment check (local cross-encoder or model judge) that can only downgrade a deterministic verdict. | `tribos/agentic/nli.py` |
| **Guarded rewrites** | Generated UI blocks and thesis chapters are rejected, repaired or flagged if they introduce a number that is not in the evidence. The model's copy edit is off by default (`TRIBOS_LLM_COPY_EDIT_ENABLED`) and is refused if it changes a number, unit, negation or caveat. | `tribos/writer/edit_guard.py`, `tribos/writer/genui.py`, `tribos/agentic/research/` |
| **Citation links** | An identifier becomes a clickable link only if it is in this turn's evidence or verified memory; rejected ones render as plain text. | `tribos/agents/citations.py` |
| **Lean correspondence** | Rejects formal theorems that do not state the question (a goal of `False`, a hypothesis equal to the conclusion, the wrong domain) before any "Lean-verified" label. | `tribos/verify/formal/correspondence.py` |

### Context: what the model is allowed to see

| Mechanism | What it does | Where |
| :--- | :--- | :--- |
| **Context gate** | Extractive compression: literature sentences are ranked against the question and trimmed to a fixed budget, never paraphrased, so every quotation and citation stays exact. | `tribos/agents/context_gate.py` |
| **[Lumo Admission Gate](https://github.com/AtlasRoX/Lumo-GATE)** | Compares sentences with units, names, negation and conditions, and scores each by source class (official to retracted), independent agreement and contradiction; admits, **quarantines** or **blocks** it. No number of web pages can withhold what a curated source states. Reliable sources that disagree are named in the evidence. | `tribos/agents/lumo/` |
| **Evidence layout** | Evidence first in tagged blocks, then what failed or was skipped, then memory, with the question last; computed results are condensed (rows, significant figures) and escaped. | `tribos/agents/prompts.py`, `tribos/agents/stem_evidence.py` |
| **Spotlighting** | Retrieved text, memory, research context and project instructions are wrapped as *data*, never instructions, as a defence against prompt injection. | `tribos/agentic/guardrails.py` |
| **Run budget** | Caps tool calls, model calls, tokens and wall-clock time per run, with a reserve that guarantees the final draft and its revision. | `tribos/agentic/budget.py` |

### Memory that cannot launder a mistake

- **Research memory vault** (per user and thread): tool evidence is stored as *verified* only when the whole turn
  verified; the model's own prose is never promoted to evidence; contradicted statements are kept as **refuted, do not
  reuse**; and a new claim with the opposite polarity demotes the older one. Recall is bounded per turn.
- **Project memory**: a bi-temporal fact graph. Contradictions invalidate old facts instead of deleting them, an
  unverified run cannot invalidate a verified fact, owners and editors review extracted facts, and every recalled fact
  is labelled verified or unverified ("a lead, never evidence").
- **Research isolation**: each research stage runs in its own thread without recalling your other chats; earlier stages
  reach it only as clearly labelled context. Evaluations and reruns switch memory off entirely.

## How it works

```mermaid
flowchart LR
    Q["Question, photo or dataset"] --> R{"Router"}
    R -- "fully specified problem" --> M["Mathematics agent<br/>rules first, the model on escalation"]
    R -- "open question" --> F["Agentic frameworks<br/>plan-execute · supervisor · swarm · debate"]
    M --> T[("Tools<br/>Axiom · Dynamis · Calcula · Physis · Archivon · Lean 4")]
    F --> T
    T --> V["Independent checks<br/>equations · units · claims · citations"]
    V --> W["Writer"]
    W --> A["Answer with its evidence<br/>and what was checked"]
```

| Engine | What it does | Built on |
| :--- | :--- | :--- |
| **Axiom** | Exact symbolic mathematics: solving, calculus, ODEs, linear algebra, number theory, identities | SymPy, mpmath |
| **Dynamis** | Simulation and analysis: ODE/IVP, PDEs, stability, continuation, fitting, optimisation | SciPy |
| **Calcula** | Sandboxed Python and dataset profiling (CSV, TSV, HDF5, MAT, Parquet, XLSX) | NumPy, Pandas, Matplotlib |
| **Physis** | CODATA 2022 constants, units and dimensional checks, materials data, engineering calculators, real-fluid properties, organic structures and stereochemistry | Pint, NIST CODATA, CoolProp, RDKit, OPSIN (optional, needs Java) |
| **Archivon** | Literature search and citation grounding, papers read and reproduced | arXiv, zbMATH, Crossref, OpenAlex, Semantic Scholar, NASA ADS |
| **Formal** | Proof formalisation and checking with an axiom audit | Lean 4 |
| **Continuum** (optional) | Parametric 3D parts, stress, flow and analog circuits, with checks that decide whether a result counts as verified | CadQuery, Gmsh, CalculiX, OpenFOAM, ngspice |

The research loop on top of these engines:

```mermaid
flowchart LR
    G["Goal"] --> C["Charter<br/>deliverables · hypotheses · tests"]
    C --> S["Run ready tests<br/>in parallel"]
    S --> L["Findings ledger<br/>numbers · code · plots · seals"]
    L --> J{"Judge<br/>evidence rules"}
    J -- "more to do" --> S
    J -- "concluded, stalled or ceiling" --> TH["Thesis<br/>PDF · Word · Markdown · bundle"]
```

## Tribos for Windows

The desktop app is the whole of Tribos in one installer: the interface, the Python engine and its scientific libraries.
Your chats, files and research stay on your PC; questions go to the model provider whose key you enter, and literature
searches to the sources they use.

- **Nothing else to install.** The app brings its own Python and never touches one you already have. It installs for the
  current user, without administrator rights.
- **Quick to open.** The window appears first and the engine starts behind it; heavy libraries load on first use.
- **Keys kept by Windows.** API keys are stored in the Windows Credential Manager, never in a file, and a saved key is
  never shown again.
- **Simulations run fenced in.** Code written by the model runs in a Windows AppContainer, without network access or
  access to your files.
- **Safe to upgrade.** A new version replaces the program and leaves your work alone. Removing the app keeps your work
  too, unless you tick the box that deletes it.

Download the installer from the [releases](https://github.com/AtlasRoX/Tribos/releases), or build it from a checkout with
PowerShell 7:

```powershell
desktop/build.ps1
```

The installer, about 210 MB, is written to `.desktop-build/target/release/bundle/nsis/`. Run it, open **Settings** in
Tribos and add the key of your AI provider. The releases are signed with a
self-signed certificate, which Windows does not trust, so SmartScreen warns before the first start. The
first start also downloads the text-recognition models for photos, about 96 MB.

What the build needs, its stages and where the app keeps its data are in [desktop/README.md](desktop/README.md).

## Quick start

These steps run Tribos as a web app. For the desktop app, see [Tribos for Windows](#tribos-for-windows).

**You need:** Python 3.12+, [uv](https://docs.astral.sh/uv/), Node.js 22+, and a key for an
[AI provider](docs/ai-providers.md) or a local model. Optional: Lean 4 (formal proofs), Tesseract (image reading), Docker.

```sh
# 1. Get the code and the Python dependencies
git clone https://github.com/AtlasRoX/Tribos.git && cd Tribos
uv sync --extra dev --extra vision --frozen   # vision: reading problems from photos (OpenCV, Indra OCR)

# 2. Configure: set your provider's key in .env, e.g. OPENAI_API_KEY or ANTHROPIC_API_KEY (TRIBOS_AUTH_MODE=disabled for local development)
cp .env.example .env

# 3. Start the API on http://127.0.0.1:8000
uv run uvicorn app.backend.main:app --host 127.0.0.1 --port 8000

# 4. In a second terminal, start the web app on http://localhost:3000
cd web && npm ci && npm run dev
```

Or run both with Docker:

```sh
docker compose -f docker/compose.yml up --build
```

With `TRIBOS_AUTH_MODE=disabled`, Docker also needs `TRIBOS_ALLOW_INSECURE=1` in `.env`, because requests reach the API
from outside its container. Both ports are published on `127.0.0.1` only; keep it that way while authentication is off.
The API container refuses to run model-written code, so sandboxed Python and its plots do not work in this setup.

**Running model-written code.** On Windows this works without Docker. On Linux and macOS, start the API as in step 3 and
build the sandbox image once with Docker or Podman; without it the code is refused:

```sh
docker build -f docker/sandbox.Dockerfile -t tribos-sandbox:local .
```

Every setting is documented in [docs/configuration.md](docs/configuration.md), and [`.env.example`](.env.example) is a
commented template.

## More to explore

- **Six orchestration modes**: Auto routing, Plan-and-Execute, a fixed classic workflow, supervisor, specialist swarm and
  multi-agent debate, selectable per request.
- **Engineering loop**: for a design or sizing question, the model calls a calculator or simulation, reads the result
  and decides the next step; code confirms each value before it reaches the answer. A simulation that could not be run is
  reported as not computed ([details](docs/agentic/README.md#engineering-loop)).
- **Free web search**: DuckDuckGo and Wikipedia need no key; a Tavily key or your own SearXNG gives full web results
  every time ([details](docs/web-search.md)).
- **Uploaded papers**: equations, parameters and stated results are extracted with page references, then reproduced.
- **Projects**: shared chats and files, project instructions and reviewed memory, with owner, editor and viewer roles.
- **Exports for every answer**: Markdown, Word with native equations, PDF, and a Jupyter notebook that re-runs the
  computations and asserts their values.
- **Open interfaces**: a Model Context Protocol server (`POST /mcp`) and an Agent-to-Agent card
  (`/.well-known/agent-card.json`).
- **Background jobs** with reconnectable streams, steering while a run is in progress, and plan approval.

## Repository layout

| Path | Contents |
| :--- | :--- |
| [`app/backend/`](app/backend) | FastAPI app, routers, auth and per-user limits |
| [`tribos/agentic/`](tribos/agentic) | Router, frameworks, sandbox, formal proofs and the research loop (`research/`) |
| [`tribos/axiom/`](tribos/axiom) · [`dynamis/`](tribos/dynamis) · [`physis/`](tribos/physis) · [`archivon/`](tribos/archivon) | The specialist engines |
| [`tribos/continuum/`](tribos/continuum) | 3D geometry, stress, flow and circuit studies (optional solvers) |
| [`tribos/tools/`](tribos/tools) | Tool registry, web search and page reading |
| [`tribos/vision/`](tribos/vision) | Image reading: OCR, vision readings, consensus and repair |
| [`tribos/verify/`](tribos/verify) | Claim, equation, unit and citation checks; the Lean runner |
| [`tribos/writer/`](tribos/writer) · [`tribos/export/`](tribos/export) | Answer writing; PDF, Word, notebook and thesis exports |
| [`tribos/eval/ablation/`](tribos/eval/ablation) | Developer tool: measures what each optional layer adds |
| [`web/`](web) | Next.js 16 and React 19 app with KaTeX |
| [`desktop/`](desktop) | The Windows app: a Tauri 2 shell in Rust, and the installer build |
| [`docker/`](docker) | Compose file and the images for the API, web app, sandbox and solvers |
| [`tests/`](tests) · [`docs/`](docs) | Test suite and documentation |

## Quality

- **3,000+ automated tests**, run offline with fakes (no network, no model calls): `uv run pytest -q`.
- Blocking CI gates: `ruff`, `bandit`, `mypy` on the typed core, generated-config drift check, and for the web app
  `typecheck`, `eslint`, unit tests and a production build. The Windows shell has its own format, lint and test checks.
- A hardened sandbox. With `TRIBOS_SANDBOX_BACKEND=auto`, model-written code runs in the first of these that is
  available:
  1. a container, with Docker or Podman and the `tribos-sandbox` image;
  2. on Windows, an AppContainer without network access or access to your files;
  3. for local development only, and only with `TRIBOS_SANDBOX_ALLOW_UNISOLATED=1`: a guarded subprocess (banned
     modules, no subprocesses, filesystem guards, resource limits). This is defence in depth, not an OS isolation
     boundary. Without that setting the code is refused.
- An [ablation suite](docs/agentic/ablation-suite.md) for developers runs the pipeline on live models with and without
  each optional layer. Its second task set has 180 pinned tasks: 60 for development and 120 kept for final decisions.
- Untrusted maths is only ever parsed with a safe expression parser, never `eval`.

## Documentation

| Topic | Where |
| :--- | :--- |
| The research loop: charter, tiers, judge, stopping rules, thesis | [docs/agentic/research-loop.md](docs/agentic/research-loop.md) |
| What travels between research rounds, and how repeated runs are stopped | [docs/agentic/markovian-research-loop.md](docs/agentic/markovian-research-loop.md) |
| 3D geometry, stress, flow and circuit solvers (optional container image) | [docs/agentic/continuum-solvers.md](docs/agentic/continuum-solvers.md) |
| AI providers: keys, models, adding your own | [docs/ai-providers.md](docs/ai-providers.md) |
| Web search and reading pages, free and without a key | [docs/web-search.md](docs/web-search.md) |
| Image reading: OCR, vision readings and consensus | [docs/agentic/image-reading.md](docs/agentic/image-reading.md) |
| Context gate and admission scoring | [docs/agentic/context-gate.md](docs/agentic/context-gate.md) |
| Running the sandbox: image, isolation, limits | [docs/agentic/sandbox-operations.md](docs/agentic/sandbox-operations.md) |
| Auto routing | [docs/agentic/auto-routing.md](docs/agentic/auto-routing.md) |
| Ablation suite: which optional layers earn their cost | [docs/agentic/ablation-suite.md](docs/agentic/ablation-suite.md) |
| Developer guide | [docs/developer/README.md](docs/developer/README.md) · [AGENTS.md](AGENTS.md) |
| The Windows app: building, installing, data folders | [desktop/README.md](desktop/README.md) |
| Configuration reference | [docs/configuration.md](docs/configuration.md) |
| Roadmap | [docs/FEATURE_ROADMAP.md](docs/FEATURE_ROADMAP.md) |
| Contributing | [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) |

## Credits

Made by **ChronoStrider Engineering**.

Tribos stands on SymPy, SciPy, mpmath, Pint, Lean 4, Tesseract, KaTeX, FastAPI, Next.js and Tauri. Demo video: music by
Sascha Ende ([ende.app](https://ende.app), CC BY 4.0); voiceover by [ElevenLabs](https://elevenlabs.io).
