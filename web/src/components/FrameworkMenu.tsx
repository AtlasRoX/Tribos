"use client";

import React from "react";
import { Check } from "lucide-react";
import type { FrameworkOption } from "@/types/chat";
import styles from "./FrameworkMenu.module.css";
import { SidePanel, panelStyles } from "@/components/panel/SidePanel";

type Level = 1 | 2 | 3;

interface GuideEntry {
  summary: string;
  steps: string[];
  bestFor: string[];
  /** How the Auto router uses this architecture (omitted for Auto itself and the classic pipeline). */
  autoPicks?: string;
  note?: string;
  depth: Level;
  speed: Level;
  calls: Level;
}

/** What each architecture does, in the order the backend runs it (tribos/agentic). Keep in step with the code. */
const GUIDE: Record<string, GuideEntry> = {
  auto: {
    summary:
      "Reads each question, scores the four approaches below and runs the best fit. Every answer shows which one it chose and why.",
    steps: [
      "Reads the question's shape: how many parts it has, whether they are independent or sequential, the domains it touches, and whether it is safety-critical, contested or asks for hypotheses.",
      "Scores Plan & Execute, Supervisor, Swarm and Debate from those signals, nudged by how similar questions turned out before.",
      "Runs the top choice. When the top two are close, a short model call decides between them.",
      "After the first draft, brings in critics to debate it when the evidence conflicts, the question is safety-critical, or the route was uncertain.",
    ],
    bestFor: ["any question", "when you are unsure which to pick"],
    note: "A safety-critical question is never sent to the Swarm.",
    depth: 3,
    speed: 2,
    calls: 2,
  },
  "agentic-plan-execute": {
    summary:
      "Breaks the question into sub-questions, plans the tool calls it needs and runs them in parallel, then checks every claim against counter-evidence.",
    steps: [
      "Splits a compound question into up to five sub-questions, simplest first.",
      "Plans up to 12 tool calls (symbolic algebra, numerical computation, simulation, reference data, literature) and runs independent ones in parallel; re-plans once if results fall short.",
      "Searches for evidence that contradicts the draft and fills gaps with follow-up searches.",
      "Verifies each claim against the retrieved sources before the answer is final.",
    ],
    bestFor: ["questions with several parts", "comparisons", "simulations", "dataset analysis"],
    autoPicks: "for most questions: several parts, a calculation, or one focused fact.",
    depth: 3,
    speed: 2,
    calls: 2,
  },
  "multi-agent-supervisor": {
    summary:
      "A manager agent keeps a task ledger and delegates each part to a domain specialist, re-planning as results come in.",
    steps: [
      "The supervisor writes a plan and a ledger of open tasks.",
      "Delegates up to six tasks to specialists (symbolic math, numerical computation, simulation, reference data, literature), each running up to three tool calls.",
      "Re-plans up to twice when a specialist comes back empty or findings conflict.",
      "Combines the findings; counter-evidence search and claim verification then run as usual.",
    ],
    bestFor: ["open-ended assessments", "design trade-offs", "overviews of a field"],
    autoPicks: "for open-ended questions that span several fields.",
    note: "Falls back to a fixed plan if the model cannot produce one.",
    depth: 3,
    speed: 1,
    calls: 3,
  },
  "multi-agent-swarm": {
    summary:
      "Specialists pass the question peer to peer: each adds what its source knows, then hands off to whoever fits the next step.",
    steps: [
      "The first specialist takes the question and searches its own source.",
      "It hands off to the specialist best placed for the next link (up to three hand-offs and eight turns).",
      "Ends when a specialist judges the question answered; counter-evidence search and verification then run.",
    ],
    bestFor: ["finding how two things are connected", "low-stakes exploration"],
    autoPicks: "for low-stakes exploration, never when safety is involved.",
    note: "Mistakes can carry along the chain, so this is the least conservative option.",
    depth: 2,
    speed: 2,
    calls: 2,
  },
  "multi-agent-debate": {
    summary:
      "Runs Plan & Execute, then independent critics cross-examine the draft against the evidence before it is rewritten.",
    steps: [
      "Gathers evidence and writes a draft the Plan & Execute way.",
      "Three critics review it for up to two rounds: a mathematician (formal derivations, edge cases), a physicist (first principles, dimensional consistency) and an engineer (practical bounds, safety margins).",
      "The answer is rewritten to address their objections; disagreements that remain are reported, not hidden.",
    ],
    bestFor: ["new hypotheses", "disputed claims", "deciding whether one option is better"],
    autoPicks: "for hypotheses and disputed comparisons. It also calls the critics during a run when the evidence conflicts.",
    depth: 3,
    speed: 1,
    calls: 3,
  },
  "authoritative-react-compiler": {
    summary:
      "A fixed six-stage pipeline with no agent planning: predictable, fast and identical on every run.",
    steps: [
      "Reads the question and picks the evidence sources it needs.",
      "Gathers evidence from those sources, then runs any simulation or analysis.",
      "Writes the answer from the evidence.",
      "Verifies the claims, corrects them once if needed, and records the run for reproducibility.",
    ],
    bestFor: ["quick lookups", "runs you want to repeat exactly"],
    note: "No sub-questions, counter-evidence search or critics, and the run cannot be steered while it streams.",
    depth: 1,
    speed: 3,
    calls: 1,
  },
};

/** One line per architecture in the menu. */
export const FRAMEWORK_TAGLINES: Record<string, string> = {
  auto: "Chooses for each question",
  "agentic-plan-execute": "Plans the steps, then checks claims",
  "multi-agent-supervisor": "A manager assigns specialists",
  "multi-agent-swarm": "Specialists pass the work along",
  "multi-agent-debate": "Critics question the draft",
  "authoritative-react-compiler": "A fixed sequence, the fastest",
};

function Meter({ label, level, words }: { label: string; level: Level; words: [string, string, string] }) {
  return (
    <div className={styles.meter}>
      <span className={styles.meterLabel}>{label}</span>
      <span className={styles.meterDots} aria-hidden="true">
        {[1, 2, 3].map((n) => (
          <span key={n} className={styles.meterDot} data-on={n <= level || undefined} />
        ))}
      </span>
      <span className={styles.meterWord}>{words[level - 1]}</span>
    </div>
  );
}

/** Right-side panel: what every approach does, step by step, with its trade-offs. */
export function FrameworkGuide({
  open,
  options,
  selected,
  onSelect,
  onClose,
}: {
  open: boolean;
  options: FrameworkOption[];
  selected: string;
  onSelect: (id: string) => void;
  onClose: () => void;
}) {
  if (!open) return null;
  return (
    <SidePanel id="framework-guide" title="How Tribos answers" initial={480} onClose={onClose}>
      <p className={panelStyles.lead}>
        Every approach searches the same sources and checks its claims before it answers. They differ in how they plan the
        work and how hard they question the draft.
      </p>
      {options.map((fw) => {
        const g = GUIDE[fw.id];
        if (!g) return null;
        const Icon = fw.icon;
        const isSelected = selected === fw.id;
        return (
          <section key={fw.id} className={styles.entry} aria-label={fw.title}>
            <div className={styles.entryHead}>
              <Icon className={styles.entryIcon} aria-hidden="true" />
              <h3 className={styles.entryTitle}>{fw.title}</h3>
              {isSelected ? (
                <span className={panelStyles.done}>
                  <Check style={{ width: 14, height: 14 }} aria-hidden="true" /> In use
                </span>
              ) : (
                <button type="button" className={panelStyles.small} disabled={!fw.available} onClick={() => onSelect(fw.id)}>
                  Use this
                </button>
              )}
            </div>
            <p className={styles.summary}>{g.summary}</p>
            <div className={styles.meters}>
              <Meter label="Depth" level={g.depth} words={["Light", "Moderate", "Deep"]} />
              <Meter label="Speed" level={g.speed} words={["Slower", "Moderate", "Fastest"]} />
              <Meter label="Model calls" level={g.calls} words={["Fewest", "Moderate", "Most"]} />
            </div>
            <p className={styles.line}><b>Best for</b> {g.bestFor.join(", ")}.</p>
            {g.autoPicks && <p className={styles.line}><b>Auto picks it</b> {g.autoPicks}</p>}
            {g.note && <p className={styles.line}>{g.note}</p>}
            <details className={styles.how}>
              <summary>How it works, step by step</summary>
              <ol className={styles.steps}>
                {g.steps.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ol>
            </details>
          </section>
        );
      })}
    </SidePanel>
  );
}
