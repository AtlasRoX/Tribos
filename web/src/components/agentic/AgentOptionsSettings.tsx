"use client";

import React from "react";
import { SettingRow, Segmented, SwitchRow } from "@/components/settings/SettingsDialog";
import settings from "@/components/settings/Settings.module.css";
import { BUDGET_LIMITS, EFFORT_LEVELS } from "@/services/agentService";
import type { AgentOptionsSettings as Settings } from "@/types/agentic";
import { styles } from "./ui";

const TOGGLES: { key: keyof Omit<Settings, "budget" | "budgetEnabled" | "effort_level">; label: string; hint: string }[] = [
  { key: "require_plan_approval", label: "Show me the plan first", hint: "Waits for your approval before searching or running long steps. Without a reply it goes on after 5 minutes." },
  { key: "allow_clarification", label: "Ask when a question is unclear", hint: "Asks once instead of guessing what you meant." },
  { key: "enable_counter_evidence", label: "Look for evidence against the answer", hint: "Searches for sources that contradict the main claims." },
  { key: "enable_hypotheses", label: "Test hypotheses", hint: "For what-if questions: ranks possible explanations and tests them by simulation." },
  { key: "enable_code_analysis", label: "Run Python on your data", hint: "Analyses attached tables in the sandbox. When off, no Python runs for your questions." },
];

const BUDGET_KEYS = Object.keys(BUDGET_LIMITS) as (keyof typeof BUDGET_LIMITS)[];

/** How answers are worked out: effort, optional phases and run limits, sent with every request. */
export function AgentOptionsSettings({
  value,
  onChange,
  agentic,
}: {
  value: Settings;
  onChange: (next: Settings) => void;
  /** False when the classic framework is selected: the options are kept but not sent. */
  agentic: boolean;
}) {
  const effort = EFFORT_LEVELS.find((l) => l.id === (value.effort_level || "medium")) ?? EFFORT_LEVELS[1];

  return (
    <>
      {!agentic && (
        <p className={settings.note}>You chose the Classic approach, which does not use these settings. They are kept for the others.</p>
      )}
      <SettingRow label="Effort" hint={effort.description} stacked>
        {() => (
          <Segmented
            label="Effort"
            value={effort.id}
            options={EFFORT_LEVELS.map((l) => ({ value: l.id, label: l.name }))}
            onChange={(id) => onChange({ ...value, effort_level: id })}
          />
        )}
      </SettingRow>
      {TOGGLES.map((t) => (
        <SwitchRow key={t.key} label={t.label} hint={t.hint} checked={value[t.key]}
          onChange={(on) => onChange({ ...value, [t.key]: on })} />
      ))}
      <SwitchRow label="Limit each run" hint="Stops a run earlier than the built-in limits would." checked={value.budgetEnabled}
        onChange={(on) => onChange({ ...value, budgetEnabled: on })} />
      {value.budgetEnabled && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {BUDGET_KEYS.map((k) => {
            const lim = BUDGET_LIMITS[k];
            const id = `agent-budget-${k}`;
            const display = k === "max_seconds" ? (value.budget[k] > 0 ? `${Math.round(value.budget[k] / 60)} min` : "no limit") : String(value.budget[k]);
            return (
              <div key={k} className={styles.sliderRow}>
                <label htmlFor={id}>{lim.label}</label>
                <input
                  id={id}
                  type="range"
                  min={k === "max_seconds" ? 0 : lim.min}
                  max={k === "max_seconds" ? 3600 : lim.max}
                  step={k === "max_seconds" ? 60 : lim.step}
                  value={value.budget[k]}
                  onChange={(e) => onChange({ ...value, budget: { ...value.budget, [k]: Number(e.target.value) } })}
                  aria-valuetext={display}
                />
                <span className={styles.barValue}>{display}</span>
              </div>
            );
          })}
        </div>
      )}
    </>
  );
}
