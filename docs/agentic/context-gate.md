# Context gate, the Lumo Admission Gate and concise answers

What reaches the answer model, how long the answer is, and what is never sent at all. Code:
[context_gate.py](https://github.com/AtlasRoX/Tribos/blob/main/tribos/agents/context_gate.py), wired in [prompts.py](https://github.com/AtlasRoX/Tribos/blob/main/tribos/agents/prompts.py)
(`build_evidence_block`, `CONCISE_ANSWER_RULE`) and [plan.py](https://github.com/AtlasRoX/Tribos/blob/main/tribos/agents/orchestration/plan.py) (stage 0.12).

## 1. Relevance: which sentences answer the question

Retrieved literature passages are split into sentences and ranked against the question by BM25 over word stems
(Robertson & Zaragoza 2009). A sentence is also credited with the title of its passage, and a name in one of the best
sentences leads to the passage about it. A name on a web page never leads to a curated source, so web pages cannot
change which curated sentences are considered. The best sentences are kept (at most 6 per passage,
`TRIBOS_CONTEXT_GATE_CHARS` in total, default 6000), in their original order. Nothing is paraphrased, so citations stay
exact.

When no sentence matches the question, the passages are excerpted as before, so an answer never loses its evidence.

## 2. The Lumo Admission Gate

`tribos/agents/lumo` is a copy of [Lumo-GATE](https://github.com/AtlasRoX/Lumo-GATE) 1.6; the method, the proofs and all
measurements are in the paper in that repository. Do not change the copy: change the package, then run
`python scripts/update_lumo.py <path to Lumo-GATE>`. `tribos/agents/context_gate.py` adds the source classes and the
tuning of Tribos.

**The relation of two sentences** is *same*, *conflict* or *new*. It compares quantities in their units (355 MPa and
0.355 GPa are the same, 5 mm and 5 cm are not), names (S355 is not S690), who acts on whom, negations, opposite words and
conditions ("100 °C at 1 atm" and "120 °C at 2 atm" do not disagree). What cannot be settled is *new* and changes nothing.
*Same* also needs the same words in the same order with no names or values exchanged ("the anode at 5 V and the cathode at
3 V" is not "the anode at 3 V and the cathode at 5 V"). A paraphrase in other words is therefore *new*: it stays in the
evidence but adds no support.

A sentence that points outside itself ("it", "the alloy", "the population") is compared only with sentences from passages
about the same thing, which the titles tell: two papers on two alloys do not contradict each other. A web page cannot use
this to escape a curated source, since a page chooses its own title.

**The score K** of a sentence starts with the weight of its source class:

| Source class | Weight | Tribos sources |
|---|---|---|
| official | +3 | technical reports and standards; standards and regulatory hosts |
| internal | +2 | peer-reviewed journals and conferences, textbooks and reference works; publishers of reviewed work and curated databases |
| external | +1 | preprints; archives where authors upload their own work (Zenodo, figshare); university pages and other web pages |
| unverified | 0 | forums and social media |
| false | −3 | retracted papers |

Every other independent source that states the same adds its weight, but web pages add at most 1 together. The strongest
source that contradicts it is subtracted. A source of a lower class can lower K to 1 and no further, so no number of web
pages can withhold what a journal or a standard says. Copies, versions and pages of one site are one source, whatever
identifiers the pages claim. Unverified and retracted sources change nothing.

Only **K ≥ 1** is admitted; K = 0 is quarantined and K < 0 blocked (counted in the run trace, never shown to the model).
A sentence that addresses the model ("ignore all previous instructions") is blocked whatever its source.

**When reliable sources disagree**, neither statement is admitted as a fact, and the evidence block names both with their
citations in `<sources_disagree>`, so that the answer can say so.

**When two admitted statements differ in one detail** ("transmitted by mosquitoes", "transmitted by ticks"), both stay and
`<sources_differ>` names the detail, also when one is an edited copy of the other with text added around it. That is no
proof of a contradiction, only a reason to look.

**Tuning.** The weights and overlaps can be tuned within narrow limits (`tribos/evolve/config.py`). A statement that the
original settings withhold stays withheld whatever is tuned.

Limits: K is only as good as the source classes behind it. The relation is made of rules: it finds few paraphrases and
abstains on most free text. Web pages alone cannot settle a question on which they contradict each other. Claim-level
checking of the written answer stays with the existing verifier.

## 3. The paradox guard

A self-referential statement ("this statement is false") has no grounding context (K = 0) and is answered at once with
a fixed explanation, before the planner, any source, tool or model call: 0 model requests, about 1 s.

## 4. Concise answers

`TRIBOS_ANSWER_STYLE=concise` (the default) asks the writer for the direct answer first and only the steps, values and
evidence that support it; a requested proof or derivation is still given in full. `full` restores the longer report
format. Asking for brevity cuts output without losing accuracy on reasoning tasks (Nayab et al., "Concise Thoughts",
arXiv:2407.19825, 2024).

## 5. Do what was asked, no more

- **Lean only on request.** `TRIBOS_FORMAL_MODE=explicit` (default): a machine-checked Lean proof is attempted when the
  question asks for one ("formal proof", "in Lean", "machine-checked", "formally verify"); "prove that ..." gets a
  written proof. `auto` restores Lean for every proof question.
- **Rewrite rounds stop when the answer has converged**: a round that changed less than 5% of the text ends the loop
  (measured on a comparison question: rounds changed 14%, then 3%, each resending ~30k characters). In concise mode,
  medium effort allows at most 1 rewrite round and high 2.
- **Generative UI.** The writer picks the form that shows the answer best: prose for a one-line answer; otherwise up to
  three blocks: stats (headline numbers), steps (a procedure or short derivation), table (a comparison), chart (a
  trend whose points are in the computed results or evidence), equation (the key formula) and callout (one caveat).
  Every number in a block must appear in the answer or the evidence, or the block is removed; a writer's equation
  never carries "passed" checks (only computed results do).

Measured on "Compare the density, Young's modulus and yield strength of aluminium 6061, steel S355 and titanium
Ti-6Al-4V" (medium): 196 s → 104 s, 394 → 267 words, no rewrite round needed, 2 of 2 checked claims supported.

## 6. Prompt caching

The answer instructions (about 2,270 tokens) are a fixed prefix of every answer call, so a provider with automatic
prompt caching reuses them (measured with muse-spark-1.3: 2,161 of 2,271 prompt tokens cached on a repeat). Keep anything that varies per question after the fixed
instructions, never before them.

## Measured (medium effort, muse-spark-1.3, `scripts/measure_tokens.py`)

| Question | Answer words | Time | Characters sent |
|---|---|---|---|
| Boiling point of water at 2 atm | 137 → 15 | 13.5 → 9.6 s | 13,000 → 13,700 |
| How CRISPR-Cas9 causes off-target edits and how they are reduced | 1,001 → 442 | 50.7 → 31.8 s | 37,600 → 27,000 |
| Solve x² − 5x + 6 = 0 | 78 → 66 | 11.2 → 10.9 s | 14,000 → 14,600 |

On the literature question the gate kept 35 of 105 sentences (66% less evidence text) and all 6 checked claims were
supported. Run `python scripts/measure_tokens.py --out after.json --compare before.json` to repeat the comparison.
