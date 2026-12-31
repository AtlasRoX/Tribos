# CHANGELOG

<!-- version list -->

## v1.8.2 (2026-12-31)

### Documentation

- Tribos is licensed under the Apache License 2.0

- **readme**: New banner, and a link to the launch film

### Refactoring

- The literature, cell data, dosing and target tools carry names that say what they do

- Settings and labels of versions before 1.0 are no longer read

## v1.8.1 (2026-12-31)

### Bug Fixes

- **agents**: A solver that is missing and was not asked for does not make an answer incomplete

- **agents**: A value that the answer says it does not have is reported as missing

- **agents**: The place of a value is no item of its own that could be missing

- **agents**: The writer is not told which tool belongs to a part

- **axiom**: A condition after "from", "at" or "for" is read and not taken into the equation

- **clarify**: A start written as a point is read and no longer asked for

- **figures**: A system that code integrates gets smooth figures, and a chaotic end state no seal

- **figures**: The largest value of a run is read between its samples

- **figures**: The orbit of a fast or chaotic run is a smooth curve

- **sandbox**: Labels on a dark figure are light

- **verify**: The condition for a fixed point is not checked with the end of the run

- **web**: Axis numbers of a finding can be read in the dark, and check names are not covered

- **writer**: A named system takes the equation, the constants and the start of the question

## v1.8.0 (2026-12-31)

### Bug Fixes

- **agentic**: One part of a question no longer decides how all its parts are answered

- **verify**: Rounded constants and parts at a constant temperature no longer cause false warnings

### Features

- **dynamis**: 41 integration methods, chosen by what the equations need

## v1.7.1 (2026-12-30)

### Bug Fixes

- **dynamis**: A rate of exactly 1 no longer turns the mass of a rocket into a time

- **figures**: A process that was solved in phases is drawn as a whole

- **verify**: The moment of a run no longer makes its result unsupported

## v1.7.0 (2026-12-30)

### Bug Fixes

- **agentic**: Control questions are calculated step by step, and a forgotten bracket no longer costs a model call

- **agentic**: Statistics, reactors, cycles and pendulums are calculated instead of answered from memory

- **answers**: A constant with two values is sent back, numbers of the question count as values, and one-step writing is off by default

- **settings**: Shorten the description of TRIBOS_ONE_PASS to the allowed length

- **verify**: Minutes are no longer read as a minimum

- **verify**: The fourth derivative is no fourth power, and a unit to the power 0 no longer stops the check

- **verify**: Values in minutes, ranges, places and the value at infinity no longer make a right answer wrong

- **verify**: A name inside a calculation and the place of an extremum are no stated values

### Features

- **axiom**: The model reads a mathematical question a second time, and only two equal readings are called verified

- **verify**: The checks share one reading of the answer and compare the closing list with the working

## v1.6.12 (2026-12-30)

### Bug Fixes

- **answers**: A correction no longer loses parts of an answer, and cut answers say so

- **export**: Formulas, units, tables and result panels arrive whole in every format

- **math**: Formulas, conditions and limits are read as written, and only checked results are called verified

- **research**: Papers, units in papers and citations are read correctly, and withdrawn work is left out

- **server**: Damaged files, full disks and sleep no longer end jobs or projects

- **solvers**: Roots, optima, equilibria and stop conditions are confirmed before they are reported

- **verify**: Wrong final values are caught, and right results raise fewer false alarms

- **web**: No chat or answer is removed without a question, and regenerating keeps the old answer until the new one is there

### Features

- **lumo**: Reports about messages between agents are no longer held back (Lumo 1.6)

## v1.6.11 (2026-12-29)

### Bug Fixes

- **agents**: The question is read whole, and its simulations come with figures

- **desktop**: Alt+F4 asks before it stops an answer

- **export**: Tables, formulas and figures arrive whole in every format

- **math**: Matrices, steep integrals, long roots and stated units are solved and checked

- **verify**: Right results are no longer called contradicted

- **web**: Charts, simulations, projects and settings are easier to read and use

### Features

- **providers**: Meta's Muse Spark models can answer

## v1.6.10 (2026-12-29)

### Bug Fixes

- **lumo**: Sentences whose values have traded places no longer support each other

## v1.6.9 (2026-12-29)

### Bug Fixes

- **web**: The model's thoughts are a small window that fades out

## v1.6.8 (2026-12-28)

### Bug Fixes

- **ci**: Workflows get no more rights or keys than they need

- **lumo**: Uploads and university pages weigh like any web page

- **security**: Close holes in the checking of code and formulas

- **verify**: Wrong statements that passed are found, and right ones are left alone

- **web**: Deleting asks in a dialog of Tribos, and failed checks are not hidden

## v1.6.7 (2026-12-28)

### Bug Fixes

- Several faults in the code for 1.6.7

- **sandbox**: A solver run that stops early says so

- **verify**: Two more right statements are not marked as wrong

- **verify**: Rounded minutes are right in every notation

- **verify**: A start stated before the later equation is not marked as wrong

- **verify**: A start the question gives is not marked as wrong

- **verify**: A false alarm no longer replaces a right answer

- **verify**: Correct values of a later stage are not marked as wrong

## v1.6.6 (2026-12-27)

### Bug Fixes

- **dynamis**: A simulation ends at its condition instead of running on

### Features

- **web**: The model's thoughts are shown while it works on the answer

## v1.6.5 (2026-12-27)

### Bug Fixes

- **dynamis**: Equations whose units do not agree are not solved

## v1.6.4 (2026-12-27)

### Features

- **desktop**: The page learns where a download was saved

- **web**: Alerts say what became of a download, a copy or a background job

- **web**: The row under the question keeps only what is needed for every question

## v1.6.3 (2026-12-27)

### Bug Fixes

- **web**: The names of the tools under the question are never cut

## v1.6.2 (2026-12-27)

### Bug Fixes

- **verify**: The results of a run have to fit together

## v1.6.1 (2026-12-27)

### Bug Fixes

- **llm**: The NVIDIA client goes through the proxy of the environment

- **sandbox**: Python calculations run in the installed application

- **verify**: A value at another instant is no contradiction

### Documentation

- Remove the demo video credits from the README

### Features

- Lumo 1.3, web pages cannot pose as many sources or choose which curated
  sentences count

- **eval**: Tribos as an entry for the PLE engineering benchmark


## v1.6.0 (2026-12-26)

### Bug Fixes

- A radian is a plain number, and a missing value is named first

- A misread length is not computed with again, and its value is always compared

- A result built on a misread length stays open, and a time step is not the time

- A result built on a misread number goes back, or is reported

- A value at one moment is not used at others, and nouns are no requests

- A writing call that ran out while thinking keeps its working

- A wrong conclusion fails the check, and tools refuse arguments they do not know

- Allow for rounding in the unit check, and grade the value after the name

- Check calculator answers against the calculation, not against sources

- Grouped digits are one number, and a solver refuses values it would ignore

- Let the model write answers that came from a stored report

- Only half or twice a given length counts as a misread number

- Read unit conversions, record timeouts, keep the answers of an ablation run

- Sandbox isolation gap, file replacement on Windows and the CI failures

- Say plainly when an AI provider refuses the key

- Show what Lean checked, and keep results in the evidence

- Simulations start despite a misplaced bracket, and invented runs are caught

- Small errors in the working are reported, and a box that is there is found

- Start the engineering loop for sizing questions

- Stop endless thinking in time to write the answer

- The working in the answer uses the length the result was computed with

- **ci**: Ask for more memory than the sandbox allows when checking its limit

- **ci**: Create the venv the sandbox image copies, allow the macOS encoding variable

- **ci**: Recorded evals, package metadata and vulnerable dependencies

- **sandbox**: Make the container backend run, stop its container on a timeout, and test the real
  boundary

- **verify**: A short decimal worked out in a step is rounded

- **verify**: Calculate with units inside terms, read names such as NTU as factors

- **verify**: Check equations with temperatures in degrees Celsius

- **verify**: Read values only the question states, scale the rounding tolerance

### Continuous Integration

- **deps**: Bump the actions group across 1 directory with 2 updates

### Documentation

- Bring the READMEs up to date with the code

- Correct claims that no longer match the code

- Update the test baseline in AGENTS.md

### Features

- **desktop**: Sign the app and the installer

- A misread length is computed again as the question gives it

- A simulation is computed, or the answer says it was not

- Answers open with the answer, not with a report template

- Check the final result with an independent second solution

- Compound names are read by OPSIN, and starting materials are counted

- Continuum and circuit solvers, and a research loop with bounded state

- Convection edges in the PDE solver, and no value without a run

- Engineering loop with calculators, and plainer, faster answers

- Free web search and page reading, without a key

- Harden verification and the sandbox, pinned v2 benchmark, ablation switches

- Lumo 1.0 decides which evidence the answer may use

- Lumo 1.1, fewer false contradictions and named near-duplicates

- Lumo 1.2, edited copies are named to the model

- Simulate systems that change in time, and catch runs nobody made

- Simulations are run twice, and computed results are written faster

- The equations in the answer are compared with those the run solved

- The second check is a program that Tribos runs

- Use any AI provider, and add your own

- **eval**: Live-model ablation suite with paired exact statistics

### Refactoring

- Remove code that nothing uses

### Testing

- Do not race with the end of the process the Lean timeout kills


## v1.5.0 (2026-12-23)

### Bug Fixes

- **agents**: Textbook exercises need no search; the aromatic blocking-group strategy

- **evals**: Set aside three items whose key is wrong or cannot be graded fairly

- **physis**: Bounded symmetry search and embedding; chemistry checks off the event loop

- **verify): letter products and the question's own equation; fix(agents**: Mixing from separate
  compartments

- **website**: 67 tools and twelve independent checks

### Documentation

- Describe the Windows application in the README

### Features

- **backend**: Run as a desktop engine, with an AppContainer sandbox on Windows

- **desktop**: Tribos as a Windows application

- **physis**: Fused ring names with hydro prefixes and bridges

- **physis): bridged bicycles in plain words; fix(agents**: Binary storage units

- **web**: A curve for every chat, a larger composer and a string with harmonics

- **web**: New interface, desktop mode and one shared right-hand panel


## v1.4.0 (2026-11-07)

### Bug Fixes

- **website**: The changelog page names no outside library

- **website**: The benchmark table shows one complete run of the current version

- **agents**: "the difference between" two quantities is a positive amount

- **verify**: Values at two named points are not a contradiction

- **writer**: A named system is integrated within the facts time limit


### Build System

- **web**: Eslint 10, as in the public repository

- **deps**: Langchain 1.x with the openai SDK 2.x, filelock 4.x


### Continuous Integration

- Align the workflows with the public repository


### Documentation


### Features

- **agents**: Opt-in majority voting for choose-one questions

- **physis**: Point groups, bridged and spiro names, option SMILES numbered alike


### Testing

- Build the sync test's fake key at run time

- Second round of fixes and enhancements


## v1.3.0 (2026-11-07)

### Bug Fixes

- **website**: The changelog page names no outside product

- **website**: The footer links to the hosted documentation

- **evals**: Fairer grading and eight more flawed benchmark items set aside

- **verify**: No false contradictions for congruence chains, unit prefixes or case lists

- **routing**: Words that narrate an exercise no longer require literature search

- **planner**: Answer options are never requests, and stem letters are not options

- **install**: Install the vision extra in the Docker image and the README quick start

- **mcp**: Drop the retired gene-pathway tool from the MCP allowlist

- **engcalc**: Accept the input names model planners send, and say how to retry

- **router**: STEM routing examples and no biomedical intents in the query planner

- **evals**: An exact answer followed by its approximation is graded on the exact part

- **web**: Label legacy tool names by their current engine or as retired

- **deps**: Pin pyarrow to 23.0.1 and relock with the project version

- **evals**: Benchmark the app's default pipeline and grade both systems fairly

- **writer**: Answer the intended reading, keep computed precision, prefer given data


### Build System

- **deps**: Add RDKit for organic structure checks

- **deps**: Minor and patch upgrades from the Dependabot group


### Chores

- One name, tagline and version across the API, web app, docs and release


### Continuous Integration

- Stop Dependabot version updates


### Documentation

- Link source files by GitHub URL so mkdocs --strict builds


### Features

- **agents**: Chemeia, a chemistry agent for organic questions

- **physis**: Organic structure facts and stereodescriptors as geometry

- **website**: Homepage and changelog

- **physis**: Real-fluid properties from reference equations of state

- **agents**: Field conventions for exercises, and an opt-in independent cross-check

- **evals**: Paired benchmark against the base model, fair grading, report


### Testing

- Regression tests for the failure-analysis fixes

- **router**: STEM routing benchmark and held-out set replace the biomedical questions


## v1.2.1 (2026-11-05)

### Bug Fixes

- **context**: Abbreviations no longer split sentences in the Lumo gate

### Testing

- **context**: Sentences keep abbreviations and decimals together


## v1.2.0 (2026-11-05)

### Documentation

- Remove biomedical-era leftovers and another project's template docs

- **readme**: Anti-hallucination and context sections, YouTube demo thumbnail

- **readme**: Link the demo video on YouTube

- **readme**: Link the demo video release

### Features

- **context**: Name the admission gate the Lumo Admission Gate


## v1.1.1 (2026-11-05)

### Bug Fixes

- **web**: Research charts render at full size and in colour on the Findings tab

### Documentation

- **readme**: New README with cover banner, demo, screenshots and Meta Muse Spark overview


## v1.1.0 (2026-11-04)


## v1.0.0 (2026-11-04)

- Initial Release
