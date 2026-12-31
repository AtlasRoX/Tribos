---
template: home.html
title: Documentation
hide:
  - navigation
  - toc
---

**Tribos** (*τρίβος*: "a worn path, practice, diligent inquiry") is a multi-agent research partner for engineering, physics and the mathematical sciences, made by ChronoStrider Engineering.

It combines a reasoning pipeline of five stages with specialized engines for exact symbolic mathematics, the simulation of dynamical systems, computation on your data in a sandbox, physical constants and units, and the scholarly literature.

## Specialist agents

Every question is split into parts. Each part goes to the agent that has the right tools for it.

<div class="grid cards" markdown>

-   **[Archivon](archivon/index.md)**

    Scientific Literature & Citations

    Federated multi-source search across arXiv, zbMATH Open, Crossref, OpenAlex, Semantic Scholar, and NASA ADS; reciprocal rank fusion (RRF), cross-encoder reranking, claim-level citation grounding, and retraction verification.

    `archivon_literature_search`, `archivon_paper_details`, `archivon_recommend`

-   **[Axiom](axiom/index.md)**

    Symbolic Mathematics & Formal Verification

    Exact computer algebra via SymPy: closed-form equation solving, calculus (differentiation, integration, limits, series), ODE `dsolve`, exact linear algebra, and dual symbolic/mpmath identity verification.

    `axiom_simplify`, `axiom_solve`, `axiom_calculus`, `axiom_dsolve`, `axiom_linalg`, `axiom_verify_identity`, `axiom_latex`

-   **[Dynamis](dynamis/index.md)**

    Dynamical Systems & Simulation

    SciPy numerical computing: initial value problem (IVP) integration (`RK45`, `DOP853`, `Radau`, `BDF`), fixed-point search, Jacobian eigenvalue stability classification, parameter sensitivity scans, nonlinear curve fitting, and optimization.

    `dynamis_simulate_ode`, `dynamis_equilibrium`, `dynamis_parameter_scan`, `dynamis_optimize`, `dynamis_fit_parameters`, `dynamis_root_find`

-   **[Calcula](calcula/index.md)**

    Sandboxed Computation & Data Analysis

    Isolated subprocess Python sandbox (no network, strict memory & time limits) running NumPy, SciPy, SymPy, Pandas, Pint, Matplotlib, NetworkX, mpmath, and statsmodels; automatic dataset inspection (`CSV`, `TSV`, `HDF5`, `MAT`).

    `calcula_run_python`, `calcula_describe_dataset`

-   **[Physis](physis/index.md)**

    Physical Constants, Units & Reference

    NIST CODATA 2022 fundamental physical constants, Pint unit conversions and equation dimensional homogeneity checks ($[M^a L^b T^c I^d \Theta^e N^f J^g]$), OEIS integer sequences, Materials Project crystal data, and Wikipedia scientific definitions.

    `physis_constants`, `physis_units`, `physis_oeis`, `physis_materials`, `physis_wolfram`, `physis_encyclopedia`

</div>

## Five interchangeable orchestration frameworks

Tribos supports five interchangeable multi-agent orchestration frameworks configurable per-request via `framework` or globally with `TRIBOS_DEFAULT_FRAMEWORK` (with automatic query routing via `auto`):

1. **Plan-and-Execute (`agentic-plan-execute`)** *(API Default)*: Decomposes the research question, executes an LLM-planned tool DAG in parallel, performs gap-driven re-retrieval (Self-RAG), conducts counter-evidence search (PaperQA2/ContraCrow), and calculates calibrated claim confidence scores.
2. **Authoritative ReAct Compiler (`authoritative-react-compiler`)**: Structured deterministic pipeline executing parallel Stage 1 evidence gathering followed by Stage 2 numerical/symbolic computation and Reflexion auditing.
3. **Centralized Supervisor (`multi-agent-supervisor`)**: Magentic-One-style progress ledger delegating subtasks dynamically to Archivon, Axiom, Dynamis, Calcula, and Physis.
4. **Specialist Swarm (`multi-agent-swarm`)**: Peer-to-peer delegation where specialist agents directly hand off context and intermediate findings to each other until synthesis is complete.
5. **Multi-Agent Debate (`multi-agent-debate`)**: Multi-agent peer debate where mathematical, physical, and computational claims undergo rigorous cross-agent critique before finalizing the derivation.

## The derivation comes with the answer

Scientific responses emitted by Tribos adhere strictly to a derivation-first structure:
- **Result**: Immediate, unambiguous answer to the inquiry with dimensional units.
- **Derivation**: Step-by-step mathematical derivation formatted in LaTeX notation, rendered on the frontend via KaTeX and documented via MathJax.
- **Verification**: Exact symbolic back-substitution, dimensional homogeneity verification ($LHS \equiv RHS$), or numerical simulation checks.
- **Assumptions & Limits**: Physical regimes of validity (e.g., non-relativistic, laminar, low Reynolds number, ideal gas).
- **References**: Inline grounded citations to preprints (`arXiv:`), journals (`doi:`), theorem databases (`zbl:`), or constants (`nist:`).

## Where to go next

- [Agentic System Architecture](agentic/README.md)
- [Evaluation Harness (`python -m tribos.evals`)](evals.md)
- [Configuration Reference](configuration.md)
- [Contributing Guide](CONTRIBUTING.md)
