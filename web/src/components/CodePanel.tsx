"use client";

/**
 * The right-hand code panel (like Claude's artifact view): opens beside the chat, which narrows to make room.
 * Tabs for several files (a Python session's cells, a Lean file and its lemmas), line numbers, copy, download,
 * Esc or the close button to dismiss. State lives in lib/codePanel.ts.
 */
import { Check, Copy, Download, PanelRightClose } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { closeCode, extensionFor, languageName, selectFile, useCodePanel } from "@/lib/codePanel";

import { panelStyles } from "@/components/panel/SidePanel";
import { ResizeHandle } from "@/components/ResizeHandle";
import { usePanelWidth } from "@/hooks/usePanelWidth";
import styles from "./CodePanel.module.css";

const icon = { width: 15, height: 15 } as const;

export function CodePanel() {
  const { open, title, files, active } = useCodePanel();
  const panel = usePanelWidth("code-panel", { initial: 640, min: 360, max: 1200, maxViewport: 0.7 });
  const [copied, setCopied] = useState(false);
  const file = files[active];

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeCode();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  useEffect(() => setCopied(false), [active, files]);

  const lines = useMemo(() => (file ? file.code.replace(/\n$/, "").split("\n") : []), [file]);

  const copy = async () => {
    if (!file) return;
    try {
      await navigator.clipboard.writeText(file.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* clipboard unavailable: nothing to do */
    }
  };

  const download = () => {
    if (!file) return;
    const name = /\.\w+$/.test(file.name) ? file.name : `${file.name}.${extensionFor(file.language)}`;
    const url = URL.createObjectURL(new Blob([file.code], { type: "text/plain;charset=utf-8" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: name.replace(/[^\w.-]+/g, "_") });
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <aside className={`${styles.panel} ${open ? styles.open : ""}`} aria-hidden={!open} aria-label="Code panel"
      style={open ? { width: panel.width } : undefined}>
      {open && file && <ResizeHandle edge="left" panel={panel} label="Code panel width" />}
      {open && file && (
        <div className={styles.inner} style={{ width: panel.width }}>
          <header className={panelStyles.head} data-tauri-drag-region="deep">
            <h2 className={panelStyles.title} title={title}>{title}</h2>
            <button type="button" className="icon-btn" onClick={copy} aria-label={copied ? "Code copied" : "Copy code"} title={copied ? "Copied" : "Copy"}>
              {copied ? <Check style={{ ...icon, color: "var(--nvidia-green)" }} /> : <Copy style={icon} />}
            </button>
            <button type="button" className="icon-btn" onClick={download} aria-label="Download this file" title="Download">
              <Download style={icon} />
            </button>
            <button type="button" className="icon-btn" onClick={closeCode} aria-label="Close code panel" title="Close panel (Esc)">
              <PanelRightClose style={{ width: 17, height: 17 }} />
            </button>
          </header>
          {files.length > 1 && (
            <div className={styles.tabs} role="tablist" aria-label="Files">
              {files.map((f, i) => (
                <button key={`${f.name}-${i}`} type="button" role="tab" aria-selected={i === active}
                  className={`${styles.tab} ${i === active ? styles.tabActive : ""}`} onClick={() => selectFile(i)}>
                  {f.name}
                </button>
              ))}
            </div>
          )}
          <p className={styles.meta}>
            {[languageName(file.language), `${lines.length} line${lines.length === 1 ? "" : "s"}`].filter(Boolean).join(", ")}
          </p>
          <div className={styles.body}>
            <pre className={styles.code}>
              {lines.map((line, i) => (
                <div key={i} className={styles.line}>
                  <span className={styles.lineNo} aria-hidden>{i + 1}</span>
                  <code>{line || " "}</code>
                </div>
              ))}
            </pre>
            {file.output !== undefined && (
              <section className={styles.output}>
                <h3 className={styles.outputLabel}>Printed output</h3>
                <pre>{file.output || "(nothing printed)"}</pre>
              </section>
            )}
          </div>
        </div>
      )}
    </aside>
  );
}
