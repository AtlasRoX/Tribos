"use client";

import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";
import type { EffortLevel } from "@/types/agentic";
import type { FrameworkOption } from "@/types/chat";
import { FRAMEWORK_TAGLINES } from "@/components/FrameworkMenu";
import { Segmented } from "@/components/settings/SettingsDialog";
import { EFFORT_LEVELS } from "@/services/agentService";
import styles from "./EffortControl.module.css";

export interface ChatGPTEffortControlProps {
  effortLevel: EffortLevel;
  onEffortChange: (effort: EffortLevel) => void;
  selectedFramework: string;
  onFrameworkChange: (frameworkId: string) => void;
  frameworkOptions: FrameworkOption[];
  onOpenGuide?: () => void;
  /** The model in use, as text; "" when none is set up. It is chosen in Settings. */
  model: string;
  onOpenModel: () => void;
}

/** Composer picker for the next question: how much effort goes into it and, for those who want to choose, the approach. */
export function ChatGPTEffortControl({
  effortLevel,
  onEffortChange,
  selectedFramework,
  onFrameworkChange,
  frameworkOptions,
  onOpenGuide,
  model,
  onOpenModel,
}: ChatGPTEffortControlProps) {
  const [isOpen, setIsOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const effort = EFFORT_LEVELS.find((l) => l.id === effortLevel) ?? EFFORT_LEVELS[1];
  const framework = frameworkOptions.find((fw) => fw.id === selectedFramework) || frameworkOptions[0] || { id: "auto", title: "Auto" };

  const close = (returnFocus: boolean) => {
    setIsOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  };

  // Outside click closes; Escape closes and hands focus back to the trigger.
  useEffect(() => {
    if (!isOpen) return;
    // In a low window the start page scrolls so that the whole menu shows.
    menuRef.current?.scrollIntoView({ block: "nearest" });
    const handleDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) close(false);
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close(true);
      }
    };
    document.addEventListener("mousedown", handleDown);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleDown);
      document.removeEventListener("keydown", handleKey);
    };
  }, [isOpen]);

  // On open, focus the chosen effort: left and right change it straight away.
  useEffect(() => {
    if (isOpen) menuRef.current?.querySelector<HTMLButtonElement>('[role="radio"][aria-checked="true"]')?.focus();
  }, [isOpen]);

  // Up and down move through the approaches.
  const handleListKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const items = Array.from(listRef.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") || []);
    if (!items.length) return;
    e.preventDefault();
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next =
      e.key === "Home" ? 0
      : e.key === "End" ? items.length - 1
      : e.key === "ArrowDown" ? (at + 1) % items.length
      : (at - 1 + items.length) % items.length;
    items[next].focus();
  };

  return (
    <div className={styles.root} ref={rootRef}>
      <button
        ref={triggerRef}
        type="button"
        className={styles.trigger}
        onClick={() => (isOpen ? close(false) : setIsOpen(true))}
        aria-haspopup="dialog"
        aria-expanded={isOpen}
        aria-label={`${effort.name} effort, ${framework.title} approach. Change`}
        title="Effort and approach"
      >
        <span className={styles.triggerText}>
          {framework.id !== "auto" && <span className={styles.triggerFramework}>{framework.title}, </span>}
          {framework.id !== "auto" ? effort.name.toLowerCase() : effort.name}
          <span className={styles.triggerWord}> effort</span>
        </span>
        <ChevronDown className={styles.triggerChevron} aria-hidden="true" />
      </button>

      {isOpen && (
        <div ref={menuRef} className={styles.menu} role="dialog" aria-label="Effort and approach">
          <div className={styles.effort}>
            <h3 className={styles.heading}>Effort</h3>
            <Segmented
              label="Effort"
              value={effort.id}
              options={EFFORT_LEVELS.map((l) => ({ value: l.id, label: l.name }))}
              onChange={onEffortChange}
            />
            <p className={styles.effortNote} aria-live="polite">{effort.description}</p>
          </div>

          <div className={styles.approach}>
            <div className={styles.approachHead}>
              <h3 className={styles.heading}>Approach</h3>
              {onOpenGuide && (
                <button
                  type="button"
                  className={styles.guideLink}
                  onClick={() => {
                    close(false);
                    onOpenGuide();
                  }}
                >
                  Compare them
                </button>
              )}
            </div>
            <div ref={listRef} className={styles.list} role="listbox" aria-label="Approach" onKeyDown={handleListKeyDown}>
              {frameworkOptions.map((fw) => {
                const isSelected = fw.id === selectedFramework;
                return (
                  <button
                    key={fw.id}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    disabled={!fw.available}
                    className={styles.item}
                    onClick={() => {
                      onFrameworkChange(fw.id);
                      close(true);
                    }}
                    title={fw.available ? fw.description : "Not offered by this server"}
                  >
                    <span className={styles.itemTitle}>{fw.title}</span>
                    <span className={styles.itemDesc}>
                      {fw.available ? FRAMEWORK_TAGLINES[fw.id] || fw.description : "Not offered by this server"}
                    </span>
                    {isSelected && <Check className={styles.check} aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          </div>

          <div className={styles.model}>
            <h3 className={styles.heading}>Model</h3>
            <span className={styles.modelName} title={model}>{model || "None yet"}</span>
            <button type="button" className={styles.guideLink} onClick={() => {
              close(false);
              onOpenModel();
            }}>
              {model ? "Change" : "Set up"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
