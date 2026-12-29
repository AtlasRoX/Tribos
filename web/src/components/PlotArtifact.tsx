"use client";

import React, { useMemo, useState } from "react";
import { Check, Code2, Copy, Download } from "lucide-react";

import { copyText } from "@/lib/clipboard";
import { saveFile } from "@/lib/saveFile";
import styles from "./PlotArtifact.module.css";

interface PlotFigure {
  name?: string;
  png_base64?: string;
  axes?: { title?: string; xlabel?: string; ylabel?: string }[];
}

export interface PlotData {
  code?: string;
  stdout?: string;
  figures?: PlotFigure[];
  seconds?: number;
  /** "simulation": drawn from a simulation's own trajectory, not by a script for a plot request. */
  source?: string;
}

/** Figures Tribos draws itself: lines on white in known colours, which the dark theme can show on its own surface. */
const OWN_FIGURES = new Set(["simulation", "fit"]);

const ICON = { width: 14, height: 14 } as const;

function figureLabel(fig: PlotFigure, i: number): string {
  const title = fig.axes?.map((a) => a.title).find(Boolean);
  return title || `Figure ${i + 1}`;
}

/** "name = value" lines the plotting script printed: the numbers a reader checks against the figure. */
function printedValues(stdout: string | undefined): string[] {
  return (stdout || "")
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && l.length <= 160)
    .slice(0, 8);
}

function download(b64: string, name: string) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  saveFile(new Blob([bytes], { type: "image/png" }), name);
}

/** A plot drawn for the question (matplotlib in the sandbox): the figure, its printed values, and its code. */
export function PlotArtifact({ data }: { data: PlotData }) {
  const [showCode, setShowCode] = useState(false);
  const [copied, setCopied] = useState(false);
  const figures = useMemo(
    () => (data.figures || []).filter((f) => f.png_base64).map((f) => ({ ...f, b64: String(f.png_base64).replace(/\s+/g, "") })),
    [data.figures]
  );
  const values = printedValues(data.stdout);
  if (!figures.length) return null;

  const copyCode = async () => {
    if (!(await copyText(data.code || ""))) return;
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <figure className={`${styles.plot} ${OWN_FIGURES.has(data.source || "") ? styles.own : ""}`}>
      <div className={styles.sheets}>
        {figures.map((f, i) => (
          <div key={f.name || i} className={styles.sheet}>
            {/* eslint-disable-next-line @next/next/no-img-element -- an inline data: URL; next/image cannot optimise it */}
            <img className={styles.image} src={`data:image/png;base64,${f.b64}`} alt={figureLabel(f, i)} loading="lazy" />
          </div>
        ))}
      </div>
      <figcaption className={styles.bar}>
        {values.length > 0 && (
          <ul className={styles.values} aria-label="Values read from the figure">
            {values.map((v, i) => <li key={i}>{v}</li>)}
          </ul>
        )}
        <span className={styles.actions}>
          {data.code && (
            <button type="button" className="msg-action-btn" onClick={() => setShowCode((v) => !v)} aria-expanded={showCode}>
              <Code2 style={ICON} aria-hidden="true" /> {showCode ? "Hide code" : "Show code"}
            </button>
          )}
          {data.code && (
            <button type="button" className="msg-action-btn msg-icon-btn" onClick={copyCode} aria-label={copied ? "Code copied" : "Copy code"} title={copied ? "Code copied" : "Copy code"}>
              {copied ? <Check style={{ ...ICON, color: "var(--nvidia-green)" }} /> : <Copy style={ICON} />}
            </button>
          )}
          <button
            type="button"
            className="msg-action-btn msg-icon-btn"
            onClick={() => figures.forEach((f, i) => download(f.b64, f.name || `plot_${i + 1}.png`))}
            aria-label="Download PNG"
            title="Download PNG"
          >
            <Download style={ICON} />
          </button>
        </span>
      </figcaption>
      {showCode && data.code && (
        <pre className={styles.code}>
          <code>{data.code}</code>
        </pre>
      )}
    </figure>
  );
}
