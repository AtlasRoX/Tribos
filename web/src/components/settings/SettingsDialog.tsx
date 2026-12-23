"use client";

// The settings window: sections on the left, one section at a time on the right. Every change takes effect at once, so
// there is nothing to confirm; Esc, the cross or a click outside closes it.

import React, { useId } from "react";
import { X } from "lucide-react";
import styles from "./Settings.module.css";

export interface SettingsSection {
  id: string;
  label: string;
  content: React.ReactNode;
}

export function SettingsDialog({ dialogRef, sections, current, onSection, onClose }: {
  dialogRef: React.Ref<HTMLDivElement>;
  sections: SettingsSection[];
  current: string;
  onSection: (id: string) => void;
  onClose: () => void;
}) {
  const shown = sections.find((s) => s.id === current) ?? sections[0];
  return (
    <div ref={dialogRef} className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="settings-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`modal-dialog-container ${styles.dialog}`}>
        <div className={styles.side}>
          <h2 id="settings-modal-title" className={styles.dialogTitle}>Settings</h2>
          <nav className={styles.nav} aria-label="Settings sections">
            {sections.map((s) => (
              <button key={s.id} type="button" className={styles.navItem} aria-current={s.id === shown.id ? "true" : undefined}
                onClick={() => onSection(s.id)}>
                {s.label}
              </button>
            ))}
          </nav>
        </div>
        <div className={styles.main}>
          <header className={styles.mainHead}>
            <h3 className={styles.sectionTitle}>{shown.label}</h3>
            <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close settings">
              <X style={{ width: 17, height: 17 }} aria-hidden="true" />
            </button>
          </header>
          <div key={shown.id} className={styles.body}>{shown.content}</div>
        </div>
      </div>
    </div>
  );
}

/** One setting: what it is on the left, its control on the right (below, when `stacked`). */
export function SettingRow({ label, hint, stacked, children }: {
  label: string;
  hint?: React.ReactNode;
  stacked?: boolean;
  children: (ids: { id: string; hintId?: string }) => React.ReactNode;
}) {
  const id = useId();
  const hintId = hint ? `${id}-hint` : undefined;
  return (
    <div className={`${styles.row} ${stacked ? styles.stacked : ""}`}>
      <div className={styles.rowText}>
        <label htmlFor={id} className={styles.rowLabel}>{label}</label>
        {hint && <div id={hintId} className={styles.rowHint}>{hint}</div>}
      </div>
      <div className={styles.rowControl}>{children({ id, hintId })}</div>
    </div>
  );
}

export function SwitchRow({ label, hint, checked, onChange }: {
  label: string;
  hint?: React.ReactNode;
  checked: boolean;
  onChange: (on: boolean) => void;
}) {
  return (
    <SettingRow label={label} hint={hint}>
      {({ id, hintId }) => (
        <input id={id} type="checkbox" role="switch" className="switch" checked={checked} aria-describedby={hintId}
          onChange={(e) => onChange(e.target.checked)} />
      )}
    </SettingRow>
  );
}

/** A few exclusive choices side by side; arrow keys move between them. */
export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}
      onKeyDown={(e) => {
        const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        if (!step) return;
        e.preventDefault();
        e.stopPropagation();
        const at = options.findIndex((o) => o.value === value);
        const next = (at + step + options.length) % options.length;
        onChange(options[next].value);
        (e.currentTarget.children[next] as HTMLElement).focus();
      }}
    >
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === value} tabIndex={o.value === value ? 0 : -1}
          onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
