<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/assets/readme/hero-phone-dark.svg">
    <source media="(max-width: 600px)" srcset="docs/assets/readme/hero-phone-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/hero-dark.svg">
    <img src="docs/assets/readme/hero-light.svg" width="100%" alt="Tribos: answers that say how they were checked. Three paths, look up, compute and prove, run through the gaps of the Tribos mark and meet at a green point.">
  </picture>
</p>

<p align="center">
  <a href="#install-the-windows-app"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/button-windows-dark.svg"><img src="docs/assets/readme/button-windows-light.svg" height="40" alt="Get the Windows app"></picture></a>
  <a href="#run-it-from-source"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/button-source-dark.svg"><img src="docs/assets/readme/button-source-light.svg" height="40" alt="Run Tribos from source"></picture></a>
  <a href="docs/index.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/button-docs-dark.svg"><img src="docs/assets/readme/button-docs-light.svg" height="40" alt="Read the documentation"></picture></a>
</p>

**Tribos** is a research partner for engineering, physics and mathematics. Ask in plain language or attach a photo of a
problem. Tribos plans the work and runs real tools: computer algebra, equation solvers, a Python sandbox, physical
constants, the literature and the Lean 4 proof checker. The answer shows its formulas, and says **which claims were
checked, and how**.

**Watch:** the [launch film](https://youtu.be/Rz-IhVKA4a4), or the
[three-minute demo](https://youtu.be/yac5XH8Yyl8), both on YouTube.

The name is Greek. A *τρίβος* is a path worn by many feet, and also diligent inquiry. In the pictures on this page a line
stands for a claim, and its form shows how often that way was walked. The
[seals below](#how-far-a-claim-was-checked) are the key to the map.

<p align="center">
  <a href="#pick-your-way-in"><b>Ways in</b></a> &nbsp;|&nbsp;
  <a href="#how-far-a-claim-was-checked"><b>Checks</b></a> &nbsp;|&nbsp;
  <a href="#integration-that-fits-the-equations"><b>Integration</b></a> &nbsp;|&nbsp;
  <a href="#research-projects-that-end-in-a-thesis"><b>Research</b></a> &nbsp;|&nbsp;
  <a href="#seven-engines"><b>Engines</b></a> &nbsp;|&nbsp;
  <a href="#use-the-model-you-prefer"><b>Models</b></a> &nbsp;|&nbsp;
  <a href="#limits"><b>Limits</b></a> &nbsp;|&nbsp;
  <a href="#for-developers"><b>Developers</b></a>
</p>

## See what comes back

<p align="center">
  <picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-lorenz-phone.webp"><img src="docs/assets/readme/shot-lorenz.webp" width="100%" alt="An answer about the Lorenz system: its fixed points and stability, and the attractor in three dimensions, coloured by speed"></picture>
  <br>
  <sub><b>Simulation.</b> “Simulate the Lorenz system. Give the fixed points and say whether they are stable. Plot the attractor in 3D.”</sub>
</p>

<p align="center">
  <picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-stress-phone.webp"><img src="docs/assets/readme/shot-stress.webp" width="100%" alt="An answer about a pulled plate with a hole: the Kirsch formulas for the stresses, and a coloured map of the von Mises stress with its largest value, 300 MPa, at the top and bottom of the hole"></picture>
  <br>
  <sub><b>Strength of materials.</b> “A plate with a circular hole is pulled with 100 MPa. Give the stress field and the largest stress. Plot it.”</sub>
</p>

<p align="center">
  <picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-orbital-phone.webp"><img src="docs/assets/readme/shot-orbital.webp" width="100%" alt="Part of an answer about the hydrogen atom: the wave function for n = 4, l = 2, m = 0 derived in formulas, and its probability density as a heat map with bright inner and faint outer lobes"></picture>
  <br>
  <sub><b>Quantum mechanics.</b> “Give the hydrogen wave function for n = 4, l = 2, m = 0 in closed form. Plot its probability density.”</sub>
</p>

These are parts of real answers from Tribos 1.8.0 with the model Muse Spark 1.3. The questions are shortened here; the full ones
also name the colours of the plots. More pictures are in the [ways in](#pick-your-way-in).

## From a question to a checked answer

<p>
<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/assets/readme/path-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/readme/path-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/path-dark.svg">
  <img src="docs/assets/readme/path-light.svg" width="100%" alt="The path of a question: a plan, then the tools it needs (exact algebra, simulation, Python sandbox, constants and units, literature, Lean 4 proofs), a draft, the checks, and the answer. A draft that fails the checks goes back once for a revision.">
</picture>
</p>

1. **Plan.** Tribos reads the question, picks a way of working and lists the steps. You see the plan next to the answer.
2. **Tools.** The steps run in parallel where they can. The tools do the arithmetic; the model does not.
3. **Draft.** The writer may cite only sources and numbers that this run found or calculated.
4. **Checks.** Code evaluates the equations again and checks units, figures and citations. A draft that fails gets one
   revision, which may add no new facts and is kept only if it does at least as well.
5. **Answer.** It carries its status. What could not be checked is reported as not checked.

## Pick your way in

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-ways-dark.svg">
  <img src="docs/assets/readme/strip-ways-light.svg" width="100%" alt="A path parts into six ways.">
</picture>
</p>

Open the one that matches what you have.

<details name="way" open>
<summary><b>I have a calculation</b>: a beam, a circuit, an integral</summary>
<br>

Type the question. The answer is derived step by step, with every formula and intermediate number on the page.

- Engineering calculators cover beams, columns, pressure vessels (ASME VIII-1), shafts, bolts, fatigue, pipe flow and heat
  exchangers. Each one names its reference and the limits within which it holds.
- For a design or sizing question, the model calls a calculator or simulation, reads the result and decides the next step.
  Code confirms each value before it reaches the answer ([engineering loop](docs/agentic/README.md#engineering-loop)).
- Questions on organic chemistry go to an agent of their own. Code checks every structure: formula, stereodescriptors and
  NMR environments.

<picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-flow-phone.webp"><img src="docs/assets/readme/shot-flow.webp" width="100%" alt="Part of an answer about a spinning cylinder in an air stream: the velocity field in formulas, and a map of the speed with streamlines and the two stagnation points"></picture>

</details>

<details name="way">
<summary><b>I have a photo of a problem</b></summary>
<br>

Attach the picture. Tribos reads it four times before it solves anything: with two text recognizers (Tesseract and Indra
OCR) and with two separate readings by a vision model. It compares the readings as LaTeX. If they disagree, a review pass
settles the differences. You see the result beside the picture and can correct it before you send it
([how image reading works](docs/agentic/image-reading.md)).

<picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-reading-phone.webp"><img src="docs/assets/readme/shot-reading.webp" width="100%" alt="The picture of a problem about heat in a rod, and beside it the text read from it, with every formula set in type"></picture>

</details>

<details name="way">
<summary><b>I have equations to simulate</b></summary>
<br>

Describe the system. Tribos solves it or writes the Python, runs it in a sandbox and brings back the plot. The code behind
every chart is one click away.

- The **Explore** panel shows trajectories, phase portraits and bifurcation sweeps, and lets you change the parameters.
- Convergence studies and conservation checks for ODE and PDE solutions.
- Models fitted to your own CSV, Excel, HDF5 or MAT data.
- Uncertainty propagation, GUM and Monte Carlo, with CODATA constants and units.
- Optional [3D geometry, stress, flow and circuit studies](docs/agentic/continuum-solvers.md) in a container image of
  their own.

<picture><source media="(max-width: 600px)" srcset="docs/assets/readme/shot-orbit-phone.webp"><img src="docs/assets/readme/shot-orbit.webp" width="100%" alt="An answer about a spacecraft between Earth and Moon: the equations of motion and the closed orbit with its loops"></picture>

</details>

<details name="way">
<summary><b>I have a statement to prove</b></summary>
<br>

Tribos writes the statement in **Lean 4** and repairs the proof until it compiles. *Lean-verified* means a clean compile
without `sorry`, and an axiom audit (`#print axioms`) that accepts only Lean's standard axioms. A formal theorem that does
not state the question, such as one with the goal `False`, is rejected first.

The label holds for the statement that Lean accepted. That statement is shown beside it, so that you can compare the two.

</details>

<details name="way">
<summary><b>I have papers, web pages or data</b></summary>
<br>

- **Papers.** Equations, parameters and stated results are extracted with page references, and then reproduced.
- **Web pages and PDFs.** Put the address in the question; the text is read as a source, never as instructions.
- **Search.** DuckDuckGo and Wikipedia need no key. A Tavily key or your own SearXNG gives full web results every time
  ([web search](docs/web-search.md)).
- **Literature.** arXiv, zbMATH, Crossref, OpenAlex, Semantic Scholar and NASA ADS.
- **Data files.** CSV, TSV, Excel, HDF5, MAT and Parquet.

</details>

<details name="way">
<summary><b>I have an open question</b></summary>
<br>

Start a research project. It works in rounds until it reaches a conclusion or can say why it stopped, and then writes a
thesis. See [research projects](#research-projects-that-end-in-a-thesis).

</details>

## How far a claim was checked

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-checked-dark.svg">
  <img src="docs/assets/readme/strip-checked-light.svg" width="100%" alt="Six pieces of path, from loose dots to a paved band.">
</picture>
</p>

Not every result can be proved, so Tribos does not use one word for all of them. In a research project each finding gets a
seal. From the weakest to the strongest:

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Seal&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Level | What it means |
| :---: | :--- | :--- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-argued-dark.svg"><img src="docs/assets/brand/seal-argued-light.svg" width="96" alt=""></picture> | **Argued** | An argument alone, without a calculation or a source. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-sourced-dark.svg"><img src="docs/assets/brand/seal-sourced-light.svg" width="96" alt=""></picture> | **Sourced** | Taken from a cited source. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-computed-dark.svg"><img src="docs/assets/brand/seal-computed-light.svg" width="96" alt=""></picture> | **Computed** | Calculated once. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-replicated-dark.svg"><img src="docs/assets/brand/seal-replicated-light.svg" width="96" alt=""></picture> | **Replicated** | A second program, written without sight of the first, agrees on every quantity. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-certified-dark.svg"><img src="docs/assets/brand/seal-certified-light.svg" width="96" alt=""></picture> | **Certified** | Every quantity is an exact integer, and the second program reproduced it exactly. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/seal-lean-dark.svg"><img src="docs/assets/brand/seal-lean-light.svg" width="96" alt=""></picture> | **Lean-verified** | Lean 4 accepted the statement, and the axiom audit passed. |

An answer in a chat gets one status for the whole:

| &nbsp;&nbsp;Mark&nbsp;&nbsp; | Status | What it means |
| :---: | :--- | :--- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/state-verified-dark.svg"><img src="docs/assets/brand/state-verified-light.svg" width="56" alt=""></picture> | **Verified** | Every material claim was checked and supported. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/state-checked-dark.svg"><img src="docs/assets/brand/state-checked-light.svg" width="56" alt=""></picture> | **Checked** | The claims that could be checked hold. Others could not be checked. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/state-failed-dark.svg"><img src="docs/assets/brand/state-failed-light.svg" width="56" alt=""></picture> | **Failed** | A check failed. The answer carries a notice. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/state-not-evaluated-dark.svg"><img src="docs/assets/brand/state-not-evaluated-light.svg" width="56" alt=""></picture> | **Not evaluated** | Nothing in the answer could be checked. This never counts as a pass. |

Checks by code come first. A model that acts as a judge may lower a verdict, never raise it.

<details>
<summary><b>Every check, and the module that does it</b></summary>
<br>

| Check | What it does | Where |
| :--- | :--- | :--- |
| **Grounding rules** | The writer cites only identifiers from this run's evidence, describes a check only if it passed, and says what could not be found. | `tribos/agents/prompts.py` |
| **Claim audit** | A cited DOI, arXiv, zbMATH or MR number must come from this run. Retracted papers are vetoed. A sentence with a source or a figure must agree with one passage in numbers, units and polarity. | `tribos/verify/verifier.py` |
| **Math audit** | Reads the LaTeX and the tables, puts in the values of the question, and evaluates equations and derivatives again with SymPy. It calculates with units and tells a converted value from a contradiction. | `tribos/verify/math_claims.py`, `tribos/verify/stated_units.py` |
| **One revision** | The draft goes back with the list of defects. The new version is checked again. Contradicted sentences are then removed. | `tribos/agents/orchestration/verify.py` |
| **Counter-evidence** | Searches for limitations and counterexamples before the draft, and compares the answer with them afterwards. | `tribos/agentic/counter_evidence.py` |
| **Search for gaps** | Unsupported sentences become new searches. The answer changes only if new evidence on the topic arrives. | `tribos/agentic/gaps.py` |
| **Entailment judge** | Asks whether a source supports a sentence. It can only lower a verdict. | `tribos/agentic/nli.py` |
| **Guarded rewrites** | Generated panels and thesis chapters are rejected, repaired or flagged if they bring in a number that the evidence does not hold. | `tribos/writer/edit_guard.py`, `tribos/writer/genui.py` |
| **Citation links** | An identifier becomes a link only if it is in the evidence or in verified memory. | `tribos/agents/citations.py` |
| **Lean correspondence** | Rejects formal theorems that do not state the question. | `tribos/verify/formal/correspondence.py` |

</details>

<details>
<summary><b>What the model gets to see</b></summary>
<br>

| Mechanism | What it does | Where |
| :--- | :--- | :--- |
| **Context gate** | Ranks sentences from the literature against the question and cuts them to a fixed size. Nothing is paraphrased, so quotations stay exact. | `tribos/agents/context_gate.py` |
| **[Lumo Admission Gate](https://github.com/AtlasRoX/Lumo-GATE)** | Scores each sentence by its source, by independent agreement and by contradiction, and admits, quarantines or blocks it. Web pages cannot outvote a curated source. Reliable sources that disagree are named. | `tribos/agents/lumo/` |
| **Evidence layout** | Evidence first, then what failed or was skipped, then memory, and the question last. | `tribos/agents/stem_evidence.py` |
| **Data, not instructions** | Text from pages, files and memory is marked as data, as a defence against prompt injection. | `tribos/agentic/guardrails.py` |
| **Run budget** | Limits tool calls, model calls, tokens and time, and keeps a reserve for the final draft and its revision. | `tribos/agentic/budget.py` |

</details>

<details>
<summary><b>What Tribos remembers, and what it does not</b></summary>
<br>

- **Research memory** belongs to one user and thread. Evidence is stored as verified only when the whole turn was verified.
  The model's own prose never becomes evidence. Contradicted statements are kept as *refuted, do not reuse*.
- **Project memory** is a graph of facts with their times. A contradiction ends an old fact and does not delete it. An
  unverified run cannot end a verified fact. Owners and editors review extracted facts.
- **Research projects** do not recall your other chats. Evaluations and reruns switch memory off.

</details>

## Integration that fits the equations

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-methods-dark.svg">
  <img src="docs/assets/readme/strip-methods-light.svg" width="100%" alt="A path with even steps on a wave, small steps at a sudden change, and equal steps round a closed orbit.">
</picture>
</p>

New in version 1.8.0: **41 integration methods**. With `method="auto"`, Tribos walks through the solution once, roughly, and
looks at how fast it changes along the way. Then it takes the method that fits and gives the reason. A second integration
checks the run.

| The equations | Methods |
| :--- | :--- |
| Smooth, not stiff | `RK45`, `DOP853`, `Tsit5`, `Vern6` to `Vern9` |
| Stiff: fast and slow parts together | `Radau`, `BDF`, `LSODA`, `Rodas5P`, `ESDIRK43`, `TR-BDF2` |
| Motion without friction, over a long time | `Verlet`, `BlanesMoan6`, `KahanLi8`, `GaussLegendre6` |
| A given step, or a method from a textbook | `Euler`, `Heun`, `RK4`, `Butcher6`, `BackwardEuler` |

<details>
<summary><b>All 41 methods</b></summary>
<br>

| Kind | Step | Methods |
| :--- | :--- | :--- |
| Explicit Runge-Kutta | adaptive | `RK23`, `RK45`, `DOP853`, `Tsit5`, `CashKarp`, `Fehlberg45`, `Vern6`, `Vern7`, `Vern8`, `Vern9`, `SSP43` |
| Explicit Runge-Kutta | fixed | `Euler`, `Midpoint`, `Heun`, `Ralston2`, `Ralston3`, `Kutta3`, `SSP33`, `RK4`, `Kutta38`, `Butcher5`, `Butcher6` |
| Implicit and multistep, stiff | adaptive | `Radau`, `BDF`, `LSODA`, `TR-BDF2`, `ESDIRK43` |
| Rosenbrock, stiff | adaptive | `Rosenbrock23`, `RODAS4`, `Rodas5P` |
| Implicit, stiff | fixed | `BackwardEuler` |
| Symplectic: the energy error stays bounded | fixed | `Verlet`, `ForestRuth4`, `PEFRL4`, `BlanesMoan4`, `Yoshida6`, `BlanesMoan6`, `KahanLi8`, `GaussLegendre4`, `GaussLegendre6` |
| Runge-Kutta-Nyström | fixed | `Nystrom5` |

`auto` chooses among the adaptive methods. Those with fixed steps run when you name them and give a step size or a number of
steps. More in the [Dynamis documentation](docs/dynamis/index.md); the code is in
[`tribos/dynamis/methods/`](tribos/dynamis/methods).

</details>

## Research projects that end in a thesis

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-research-dark.svg">
  <img src="docs/assets/readme/strip-research-light.svg" width="100%" alt="A path makes three rounds and ends at a written page.">
</picture>
</p>

Some questions need more than one answer. A research project sets out what would settle the question, and then works in rounds.

```mermaid
flowchart LR
    G["Goal"] --> C["Charter<br/>deliverables, hypotheses, tests"]
    C --> S["Round<br/>tests run in parallel"]
    S --> L["Ledger<br/>numbers, code, plots, seals"]
    L --> J{"Judge<br/>rules on evidence"}
    J -- "more to do" --> S
    J -- "settled, stalled or at the limit" --> T["Thesis"]
```

- **Charter.** Every hypothesis says what would refute it.
- **Tests.** Compute, simulate, prove or search. A test that fails is tried again with another method. A repeat of a finished
  test returns the earlier finding.
- **Judge.** A model proposes, and fixed rules decide: nothing is done without a finding that passed and has the seal it needs.
- **Stop.** The project ends when it is settled, when it makes no more progress, or at a safety limit. It says which.
- **Thesis.** Chapters, figures, citations, proofs and a verdict for each hypothesis. Every number is compared with the
  ledger. Export it as PDF, Word, Markdown, HTML, or a bundle with the code and data.

<details name="research" open>
<summary><b>Overview of a project</b></summary>
<br>
<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/readme/shot-project-phone.webp">
  <img src="docs/assets/readme/shot-project.webp" width="100%" alt="A finished project on period doubling and chaos: its deliverables, hypotheses and tests as rings, two of three deliverables settled, 37 minutes of research, and what is still open">
</picture>
</details>

<details name="research">
<summary><b>Findings with their numbers and seals</b></summary>
<br>
<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/readme/shot-findings-phone.webp">
  <img src="docs/assets/readme/shot-findings.webp" width="100%" alt="Two findings of the project: the bifurcation diagram of the logistic map from r = 2.8 to 4, and the period-doubling points of the sine map with the seal Replicated, whose ratio reaches 4.6674, 0.04 percent from the Feigenbaum constant">
</picture>
</details>

<details name="research">
<summary><b>The thesis</b></summary>
<br>
<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/readme/shot-thesis-phone.webp">
  <img src="docs/assets/readme/shot-thesis.webp" width="100%" alt="The thesis reader: a table of contents, buttons for PDF, Word, Markdown and HTML, and the proof that the fixed point of the logistic map loses its stability at r = 3">
</picture>
</details>

<br>

The details are in [the research loop](docs/agentic/research-loop.md).

## Seven engines

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-engines-dark.svg">
  <img src="docs/assets/readme/strip-engines-light.svg" width="100%" alt="A path through seven stations: integral, spiral, code, ruler, book, turnstile and mesh.">
</picture>
</p>

| Engine | What it does | Built on |
| :--- | :--- | :--- |
| **[Axiom](docs/axiom/index.md)** | Exact mathematics: equations, calculus, ODEs, linear algebra, number theory, identities | SymPy, mpmath |
| **[Dynamis](docs/dynamis/index.md)** | Simulation: ODEs, PDEs, stability, continuation, fitting, optimisation | SciPy, own methods |
| **[Calcula](docs/calcula/index.md)** | Python in a sandbox, and a first look at data files | NumPy, Pandas, Matplotlib |
| **[Physis](docs/physis/index.md)** | CODATA 2022 constants, units, materials, engineering calculators, real fluids, organic structures | Pint, CoolProp, RDKit, OPSIN (optional, needs Java) |
| **[Archivon](docs/archivon/index.md)** | Literature search, citations, papers read and reproduced | arXiv, zbMATH, Crossref, OpenAlex, Semantic Scholar, NASA ADS |
| **Formal** | Statements and proofs in Lean, with an axiom audit | Lean 4 |
| **[Continuum](docs/agentic/continuum-solvers.md)** (optional) | 3D parts, stress, flow and analog circuits | CadQuery, Gmsh, CalculiX, OpenFOAM, ngspice |

Six ways of working bring them together: automatic routing, plan and execute, a fixed classic workflow, a supervisor, a swarm
of specialists, and a debate between agents. You can choose one for each question.

## Use the model you prefer

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-models-dark.svg">
  <img src="docs/assets/readme/strip-models-light.svg" width="100%" alt="Twelve thin paths come together into one.">
</picture>
</p>

Tribos favours no provider. Set up one or several, and pick a model for each question.

| Where the model runs | Services |
| :--- | :--- |
| **At a provider, with your key** | OpenAI (GPT), Anthropic (Claude), Google (Gemini), Meta, xAI, DeepSeek, Mistral, OpenRouter, Groq, Together AI, NVIDIA |
| **On your own computer** | Ollama, LM Studio |
| **Anywhere else** | A service with an OpenAI-compatible API, by its address |

The model reasons, plans and writes. The tools calculate, and separate checks decide what counts as verified, whichever model
you choose. Your key is sent only to the provider it belongs to. The effort levels *low*, *medium*, *high* and *ultra* are
translated into the levels that each provider has. Setup: [AI providers](docs/ai-providers.md).

## Install the Windows app

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-windows-dark.svg">
  <img src="docs/assets/readme/strip-windows-light.svg" width="100%" alt="A path enters a window and ends there at a green point.">
</picture>
</p>

The app holds the whole of Tribos: the interface, the Python engine and its scientific libraries. You need no Python, Node.js
or Docker.

1. Download the installer, about 226 MB, from the [releases](https://github.com/AtlasRoX/Tribos/releases). If none is listed there, build it
   yourself as described below.
2. Run it. It installs for the current user, without administrator rights.
3. Open **Settings** and add the key of your AI provider.

> [!WARNING]
> The installer is signed with a self-signed certificate. Windows does not trust it, so SmartScreen shows a warning before
> the first start.

- **Your work stays on your PC.** Questions go to the model provider that you choose, and searches to the sources they use.
- **Windows keeps the keys**, in its Credential Manager. A saved key is never shown again.
- **Simulations are fenced in.** Code written by the model runs in an AppContainer, without network access and without access
  to your files.
- **Updates leave your work alone.** So does removing the app, unless you tick the box that deletes it.
- The first start downloads the text recognition models for photos, about 96 MB.

<details>
<summary><b>Build the installer yourself</b></summary>
<br>

From a checkout, with PowerShell 7:

```powershell
desktop/build.ps1
```

The result is written to `.desktop-build/target/release/bundle/nsis/`. What the build needs, and its stages, are in
[desktop/README.md](desktop/README.md).

</details>

## Run it from source

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-start-dark.svg">
  <img src="docs/assets/readme/strip-start-light.svg" width="100%" alt="A path climbs four steps to a green point.">
</picture>
</p>

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), Node.js 22 or later, and a key for an
[AI provider](docs/ai-providers.md) or a local model. Lean 4 (proofs), Tesseract (photos) and Docker are optional.

```sh
# 1. Get the code and the Python packages (vision: problems from photos)
git clone https://github.com/AtlasRoX/Tribos.git && cd Tribos
uv sync --extra dev --extra vision --frozen

# 2. Create the settings file, then edit it: a key such as OPENAI_API_KEY, and TRIBOS_AUTH_MODE=disabled for local use
cp .env.example .env

# 3. Start the API on http://127.0.0.1:8000
uv run uvicorn app.backend.main:app --host 127.0.0.1 --port 8000

# 4. In a second terminal, start the web app on http://localhost:3000
cd web && npm ci && npm run dev
```

<details>
<summary><b>Let Tribos run Python code on Linux and macOS</b></summary>
<br>

On Windows, code written by the model runs without further setup. On Linux and macOS, build the sandbox image once, with
Docker or Podman. Without it the code is refused.

```sh
docker build -f docker/sandbox.Dockerfile -t tribos-sandbox:local .
```

</details>

<details>
<summary><b>Run the API and the web app with Docker</b></summary>
<br>

```sh
docker compose -f docker/compose.yml up --build
```

With `TRIBOS_AUTH_MODE=disabled` you also need `TRIBOS_ALLOW_INSECURE=1` in `.env`, because requests come from outside the
API's container. Both ports are open on `127.0.0.1` only; keep it that way while authentication is off. The API container
refuses to run code written by the model, so sandboxed Python and its plots do not work in this setup.

</details>

Every setting is described in the [configuration reference](docs/configuration.md).

## Limits

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-limits-dark.svg">
  <img src="docs/assets/readme/strip-limits-light.svg" width="100%" alt="A solid path becomes dashed, then dotted, and stops before an open ring.">
</picture>
</p>

Know these before you rely on an answer.

- **Most claims in words are not checked.** The checks cover equations, units, figures and citations. A wrong argument in good
  prose can pass.
- **Lean-verified holds for one statement.** It can be weaker than the claim you had in mind. Compare the two.
- **Replicated often means one model twice.** The same model writes both programs, unless you name a second one with
  `TRIBOS_RESEARCH_REPLICATION_MODEL`. The finding records which.
- **In chemistry, code checks the structures,** not whether the reaction happens.
- **A missing solver gives no estimate.** A simulation that could not run is reported as not computed.

For work that matters, read the sources and check the result yourself.

## For developers

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-code-dark.svg">
  <img src="docs/assets/readme/strip-code-light.svg" width="100%" alt="Side paths leave the main path and come back to it.">
</picture>
</p>

```sh
uv run pytest -q                                          # offline: no network, no model calls
uv run ruff check tribos app tests scripts --select F,E9
cd web && npm run typecheck && npx eslint src && npm test
```

More than 9,000 automated tests run without a network. Start with [AGENTS.md](AGENTS.md) for the architecture and the
conventions, and [CONTRIBUTING](docs/CONTRIBUTING.md) before a pull request.

<details>
<summary><b>Where things are</b></summary>
<br>

| Path | Contents |
| :--- | :--- |
| [`app/backend/`](app/backend) | FastAPI app, routers, authentication and limits per user |
| [`tribos/agentic/`](tribos/agentic) | Router, frameworks, sandbox, proofs, and the research loop in `research/` |
| [`tribos/axiom/`](tribos/axiom), [`dynamis/`](tribos/dynamis), [`physis/`](tribos/physis), [`archivon/`](tribos/archivon), [`continuum/`](tribos/continuum) | The engines |
| [`tribos/tools/`](tribos/tools) | Tool registry, web search and page reading |
| [`tribos/vision/`](tribos/vision) | Reading of images |
| [`tribos/verify/`](tribos/verify) | Checks of claims, equations, units and citations; the Lean runner |
| [`tribos/writer/`](tribos/writer), [`tribos/export/`](tribos/export) | Writing of answers; PDF, Word, notebook and thesis |
| [`tribos/eval/ablation/`](tribos/eval/ablation) | Developer tool: measures what each optional layer adds |
| [`web/`](web) | Next.js 16 and React 19 app, formulas with KaTeX |
| [`desktop/`](desktop) | The Windows app: a Tauri 2 shell in Rust, and the installer build |
| [`docker/`](docker) | Compose file and images for the API, web app, sandbox and solvers |
| [`tests/`](tests), [`docs/`](docs) | Tests and documentation |

</details>

<details>
<summary><b>How model-written code is isolated</b></summary>
<br>

With `TRIBOS_SANDBOX_BACKEND=auto`, code runs in the first of these that is available:

1. a container, with Docker or Podman and the `tribos-sandbox` image;
2. on Windows, an AppContainer without network access or access to your files;
3. for local development only, and only with `TRIBOS_SANDBOX_ALLOW_UNISOLATED=1`, a guarded subprocess. This is no isolation
   by the operating system. Without the setting the code is refused.

Mathematics from outside is read by a safe expression parser, never by `eval`. More in
[sandbox operations](docs/agentic/sandbox-operations.md).

</details>

<details>
<summary><b>Interfaces, exports and shared work</b></summary>
<br>

- **Model Context Protocol** server at `POST /mcp`, and an Agent-to-Agent card at `/.well-known/agent-card.json`.
- **Exports of an answer:** Markdown, Word with native equations, PDF, and a Jupyter notebook that runs the calculations again
  and asserts their values.
- **Projects:** shared chats and files, project instructions and reviewed memory, for owners, editors and viewers.
- **Background jobs:** streams that reconnect, steering during a run, and approval of plans.

</details>

<details>
<summary><b>All documentation</b></summary>
<br>

| Topic | Where |
| :--- | :--- |
| Research loop: charter, seals, judge, stopping rules, thesis | [research-loop.md](docs/agentic/research-loop.md) |
| What travels between rounds, and how repeats are stopped | [markovian-research-loop.md](docs/agentic/markovian-research-loop.md) |
| 3D geometry, stress, flow and circuits | [continuum-solvers.md](docs/agentic/continuum-solvers.md) |
| Image reading | [image-reading.md](docs/agentic/image-reading.md) |
| Context gate and admission scores | [context-gate.md](docs/agentic/context-gate.md) |
| Automatic routing | [auto-routing.md](docs/agentic/auto-routing.md) |
| Ablation suite: which optional layers earn their cost | [ablation-suite.md](docs/agentic/ablation-suite.md) |
| AI providers, web search | [ai-providers.md](docs/ai-providers.md), [web-search.md](docs/web-search.md) |
| Settings | [configuration.md](docs/configuration.md) |
| Developer guide | [developer/README.md](docs/developer/README.md) |
| The Windows app | [desktop/README.md](desktop/README.md) |
| The design of these pictures | [design/README.md](docs/design/README.md) |

</details>

## Credits

Made by **ChronoStrider Engineering**.

Tribos stands on SymPy, SciPy, mpmath, Pint, Lean 4, Tesseract, KaTeX, FastAPI, Next.js and Tauri.

## License

Tribos is licensed under the [Apache License 2.0](LICENSE). The fonts and the libraries it uses keep their own licenses.
