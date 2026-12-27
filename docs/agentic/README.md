# Tribos Agentic System

> **Tribos** — Multi-Framework Agent Architecture  
> **Made by ChronoStrider Engineering**

Tribos can run each question through one of five orchestration frameworks. Choose one per request with
`framework`, or set a default with `TRIBOS_DEFAULT_FRAMEWORK`. The API default is `auto`, which routes each question to one of the agentic frameworks ([auto-routing.md](auto-routing.md)).

| Framework id | What it does |
|---|---|
| `authoritative-react-compiler` | The classic fixed pipeline: parallel evidence, symbolic/numerical simulation, and sandboxed data analysis, then synthesis and a Reflexion audit. It runs no agentic phases. |
| `agentic-plan-execute` | Decomposes the question, runs an LLM-planned tool DAG in parallel (LLMCompiler), re-retrieves to fill gaps, searches for counter-evidence, checks claims with NLI and reports calibrated confidence. |
| `multi-agent-supervisor` | A supervisor uses a Magentic-One-style task and progress ledger to delegate to specialist agents (Archivon, Axiom, Dynamis, Calcula, Physis). |
| `multi-agent-swarm` | Specialist agents hand control to each other until the task is done. |
| `multi-agent-debate` | Gathers evidence with plan-and-execute, then critic agents debate the draft before the final answer (Du et al. 2023). |

## Engineering loop

An engineering question with given quantities runs `tribos/agentic/engineering_loop.py` in place of the up-front tool
plan. The model calls a tool, reads the computed values (or the full error of a refused call) and decides the next step,
for at most `TRIBOS_ENGINEERING_LOOP_STEPS` turns. A reply with a misplaced closing bracket is repaired
(`extract_json` in `tribos/agentic/llm.py`); one that cannot be is asked for again with the place of the error.

A question about a system that changes in time (an equation of motion, a population, transient heating), with the numbers
to integrate it, runs the same loop: the model has it integrated by a simulation or a script. The loop is done only when
the value asked for was computed; a property lookup or a unit conversion does not count. If the loop ends without it, a
Python session (`tribos/agentic/codeact.py`) tries the question, and is told which calls were refused and why. If that
gives no value either, the model writes one program from the question alone, which Tribos runs
(`run_last_program` in `tribos/agents/orchestration/codeact_stage.py`). If that fails too, the writer is told to say that
the result was not computed and to give no number for it, and the verifier reports an answer that gives one all the same.

Transient conduction with a surface cooled by a fluid is solved by `dynamis_solve_pde`: the edge is `robin`, with
`{"h": ..., "k": ..., "u_inf": ...}` as its boundary value. An expression in its place is refused, because it does not
say whether it is a heat flux or a derivative, and the two differ by the factor k.

`dynamis_simulate_ode` takes helper quantities in `definitions` (`{"speed": "sqrt(vx**2 + vy**2)"}`) and ends at the moment
an expression of the states becomes zero with `stop_when` (`"y"` for landing), so one call answers where a body lands.
`units` holds the unit of `t`, of every state and of every parameter. The solver checks both sides of each equation with
them (`tribos/dynamis/unit_check.py`) and refuses an equation whose units contradict each other; the refusal names the
missing factor, and the planner sends a corrected call. `unit_check` in the result says what could not be decided.

Each simulation is run twice, without a model call:

- the simulator integrates the equations again with another method and tighter tolerances
  (`tribos/dynamis/cross_check.py`); the PDE solver has its mesh study instead;
- a script the model wrote is run again with another integrator and tight tolerances, or half its time step
  (`tribos/harness/second_run.py`); an exact formula or a series has no such setting and is not repeated;
- the step named as the check of a script has to give the same value;
- the model is told as soon as a calculation leaves out a number that the question gives, or uses half or twice of it
  (0.02 where the question gives 40 mm). If another step used the number itself and gave another value, the finish goes
  back; a result handed over all the same is reported by the answer check.
- where the question's own words rule out the half or the double ("40 mm thick on each side of its mid-plane", a
  half-thickness; a diameter or a total), the same calculation is run again with the length as given, without a model
  call, and the model sees both values. "40 mm thick, cooled on both faces" may rightly be halved, and so may a radius
  (volume over surface of a cylinder), so nothing is run there.
- after that rerun, a call that uses the ruled-out length again is not run: the model is pointed to the result it has, or
  finishes with the other one and says which words speak for it. A final result that repeats the misread value is compared
  with the rerun whichever step it is taken from, so both values reach the reader.
- once a calculation with the length as given supplies the result, the replaced one is kept out of the writer's evidence
  and stays in the record of the run. The writer is told which length the calculation takes.

A difference goes back to the model, and one that stays is stated in the answer. Two runs of the same equations agree on
a wrong equation too, so this shows that the numbers are computed correctly, not that the model of the problem is right.

At medium effort the writer does not think at length when a tool computed the whole result and nothing speaks against it,
or when nothing computed it and the answer gives no value: it would only repeat the calculation by hand. High and ultra
effort keep their thinking.

The answer check (`tribos/verify/run_claims.py`) reports an answer that gives the result of a numerical run no tool made,
a final value that no tool computed when the value asked for stayed open, a final result that differs from the computed
one, and a working that states half or twice of the length the result was computed with. That last answer has the right
value and a wrong way to it; it goes back once for correction.

The equations of the answer are compared with the equations that ran (`tribos/verify/run_equations.py`), without a model
call. The system is read from the simulator's input or from the syntax tree of the script, which is not run for this. Each
equation of motion is the same, another one, or not decided: a symbol nobody defines, a script with a branch, or a sentence
about another case ("without drag") decides nothing, is not reported and does not count as confirmed. A quantity C that the
answer calls conserved has to satisfy grad C . f = 0 for the system x' = f(x). An equation that did not run goes back once
for correction, with the ones that did. The writer is given them beforehand.

A second program that returns a quantity of the question as its result is asked once more: an empty sum leaves just that.
When the second solution contradicts the result, the report keeps at most half of its score, whatever the statements of
the answer showed, and the reader is told how far the two are apart when the difference is below 10 %.

It may finish only with results that `tribos/harness/engineering_gates.py` confirms:

- each value is in the output of the step it names, in the stated unit;
- a script the model wrote is checked by a second, independent step;
- every numbered part of the question has a result, or a reason why it has none.

A failed check, or a method used outside its range, is passed to the writer so that the answer states it. One built-in
calculation that settles the question ends the loop without another model call. `TRIBOS_ENGINEERING_LOOP=off` returns to
the tool plan.

Values in the answer that equal a computed result count as checked statements (`tribos/verify/calculator_claims.py`). An
answer that rests on a calculation and on no source document gets no support score: the card lists the compared values.

## Checking the final result

True steps do not make a result right, so the final result has a check of its own. A built-in calculator confirms it.
Otherwise the model writes a program from the question alone, without seeing the answer, Tribos runs it, and code
compares the two results (`tribos/agents/orchestration/second_solve.py`). A question with nothing to compute, or a server
that runs no code, gets a second solution in words instead; that one is never held against the result of a simulation or
script of the run.

Agreement is reported as a hint, not proof: the same model can misread a question twice in the same way. A second result
that differs is reported to the reader and never replaces the answer; a result nothing confirmed is said to be
unconfirmed. The report also says why a second program gave no result.

One case changes the answer's text: its value rests on half or twice of a length the question gives, and either a second
program that uses every number as given or the loop's own rerun with the length as given finds another value. The answer
then opens by saying that the result is open, shows the values, and has no boxed result. `TRIBOS_SECOND_SOLVE=0` switches the second solution off.

## More pages

- Plan of the move from biomedicine to engineering, physics and mathematics: [`docs/plans/tribos-transformation.md`](../plans/tribos-transformation.md)
- How Auto picks a framework for each question, and how well it does: [`auto-routing.md`](auto-routing.md)
- What reaches the answer model, and how long an answer is: [`context-gate.md`](context-gate.md)
- Verified references, agent loop and reasoning: [`references-agent-loop.md`](references-agent-loop.md)
- Verified references, verification, memory, tools and data sources: [`references-verification-tools-data.md`](references-verification-tools-data.md)
- Platform API (run control, jobs, projects, MCP, A2A): [`platform-api.md`](platform-api.md)
- Adaptive research loop, verification tiers, accuracy tools and thesis exports: [`research-loop.md`](research-loop.md)
- Reading question images (two OCR engines, cross-checked vision readings, coverage gate): [`image-reading.md`](image-reading.md)
- Offline tuning of the harness against the verifier, with an evaluator firewall: [`self-improving-outer-loop.md`](self-improving-outer-loop.md)
- Which optional layers earn their cost, measured on live models: [`ablation-suite.md`](ablation-suite.md)
- Tribos as an agent on the PLE engineering benchmark: [`ple-benchmark.md`](ple-benchmark.md)
- Methods kept from verified findings and offered as templates: [`procedural-memory.md`](procedural-memory.md)
- What travels between research rounds, and how repeated runs are stopped: [`markovian-research-loop.md`](markovian-research-loop.md)
- 3D geometry, stress, flow and circuit solvers with verification seals: [`continuum-solvers.md`](continuum-solvers.md)
- Threads, answer revisions, sign-off and engineering checks over REST, and how to connect them: [`harness-api.md`](harness-api.md)
- Code sandbox threat model: [`sandbox-security.md`](sandbox-security.md)
- Code sandbox operations runbook: [`sandbox-operations.md`](sandbox-operations.md)

## Feature to paper index

The numbers are those of the original feature plan. Three rows keep the references of the biomedical release:

- **11:** parameter fitting on uploaded tables now uses SciPy (`tribos/agentic/fit.py`). SBML calibration needs the
  removed `tribos.oderun` package.
- **12:** chemistry is now Chemeia, which checks structures with RDKit (`tribos/agentic/chem_agent.py`).
- **20:** the listed databases are not connected. Archivon (literature) and Physis (reference data) are the current sources.

| # | Feature | Primary references |
|---|---|---|
| 1 | Plan-and-execute tool DAG | LLMCompiler (Kim et al., ICML 2024, arXiv:2312.04511); ReWOO (arXiv:2305.18323); Plan-and-Solve (ACL 2023, arXiv:2305.04091); ReAct (ICLR 2023, arXiv:2210.03629) |
| 2 | Gap-driven re-retrieval | Self-RAG (ICLR 2024, arXiv:2310.11511); FLARE (EMNLP 2023, arXiv:2305.06983); CRAG (arXiv:2401.15884); IRCoT (ACL 2023, arXiv:2212.10509); PaperQA2 (arXiv:2409.13740) |
| 3 | Question decomposition | Least-to-Most (ICLR 2023, arXiv:2205.10625); Self-Ask (arXiv:2210.03350); Decomposed Prompting (ICLR 2023, arXiv:2210.02406); Adaptive-RAG (NAACL 2024, arXiv:2403.14403) |
| 4 | Supervisor, swarm and debate | Magentic-One (arXiv:2411.04468); AutoGen (COLM 2024, arXiv:2308.08155); MetaGPT (ICLR 2024, arXiv:2308.00352); Multi-agent debate (ICML 2024, arXiv:2305.14325); CRITIC (arXiv:2305.11738); Chain-of-Verification (arXiv:2309.11495) |
| 6 | Hypothesis to experiment loop | AI co-scientist (arXiv:2502.18864); DiscoveryAgent (ICLR 2025, arXiv:2405.17631); Robin (arXiv:2505.13400) |
| 7 | Counter-evidence search | PaperQA2 / ContraCrow (arXiv:2409.13740); SciFact (EMNLP 2020, arXiv:2004.14974); SciFact-Open (arXiv:2210.13777) |
| 8 | NLI claim verification | SummaC (TACL 2022, arXiv:2111.09525); FActScore (EMNLP 2023, arXiv:2305.14251); MiniCheck (EMNLP 2024, arXiv:2404.10774); AlignScore (ACL 2023, arXiv:2305.16739); MultiVerS (arXiv:2112.01640) |
| 9 | Calibrated confidence | Guo et al. 2017 temperature scaling (arXiv:1706.04599); Mohri & Hashimoto conformal factuality (ICML 2024, arXiv:2402.10978); Kadavath et al. (arXiv:2207.05221); Xiong et al. (ICLR 2024, arXiv:2306.13063); Farquhar et al. semantic entropy (Nature 2024) |
| 10 | Sandboxed code analysis | CodeAct (ICML 2024, arXiv:2402.01030); Biomni (bioRxiv 2025); BixBench (arXiv:2503.00096); Data Interpreter (arXiv:2402.18679) |
| 11 | SBML model calibration | COPASI (Bioinformatics 2006); basico (JOSS 2023); profile likelihood (Raue et al., Bioinformatics 2009); pyPESTO (2023); Hass et al. benchmarks (2019) |
| 12 | Structure and chemistry | AlphaFold (Nature 2021); AlphaFold DB (NAR 2022, 2024); RCSB PDB (NAR 2023); DiffDock (ICLR 2023); MolMIM (arXiv:2208.09016) |
| 13 | Background jobs | LangGraph persistence docs; living systematic reviews (Elliott et al. 2014, 2017) |
| 15 | Human in the loop | CLAM (arXiv:2212.07769); Clarify When Necessary (arXiv:2311.09469); Aliannejadi et al. (SIGIR 2019); Magentic-UI (arXiv:2507.22358) |
| 16 | Project memory | Zep/Graphiti (arXiv:2501.13956); Mem0 (arXiv:2504.19413); HippoRAG (NeurIPS 2024, arXiv:2405.14831); Generative Agents (UIST 2023); MemGPT (arXiv:2310.08560); A-MEM (arXiv:2502.12110) |
| 17 | MCP server and A2A | MCP specification 2025-11-25 and 2026-07-28; A2A v1.0.0; Hou et al. MCP security landscape (arXiv:2503.23278) |
| 18 | Tool retrieval | ToolLLM (ICLR 2024); Gorilla (NeurIPS 2024); ToolUniverse (arXiv:2509.23426); Re-Invoke (arXiv:2408.01875); Toolshed (arXiv:2410.14594); ToolRet (ACL 2025) |
| 19 | Tool reliability | Circuit breaker (Fowler 2014, after Nygard); API-Bank (EMNLP 2023); ToolEmu (ICLR 2024); ToolSword (ACL 2024) |
| 20 | New data sources | GWAS Catalog (NAR 2023/2025; REST v2); GTEx (Science 2020); STRING (NAR 2023/2025); Reactome (NAR 2024); PubChem (NAR 2025); DepMap (Cell 2017); bioRxiv API |
| (all) | Budget and guardrails | FrugalGPT (arXiv:2305.05176); BATS (arXiv:2511.17006); indirect prompt injection (Greshake et al., AISec 2023); Spotlighting (arXiv:2403.14720) |
