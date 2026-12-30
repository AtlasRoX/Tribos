"use client";

// A bifurcation (orbit) diagram: sweep one parameter, and for each value plot the distinct maxima of an observable
// after the transient. One point per value is a period-1 orbit, two a period-2 orbit, a cloud chaos; an equilibrium
// shows as its settled level. The sweep runs on request (it is the costly call), and a newer run aborts the older.

import React, { useEffect, useRef, useState } from "react";
import { fmt, styles as ui } from "../agentic/ui";
import { type SimSpec, bifurcationScatter, firstDoubling, sweepRange, sweepWords } from "@/lib/simulationExplore";
import { isFlat } from "@/lib/ticks";
import { type SimulateApi, bifurcation, shownError } from "@/services/simulateService";
import { NumberField } from "./NumberField";
import { Axes, BOX, MAX_WIDTH, scales } from "./Axes";
import styles from "./Simulation.module.css";


export function BifurcationTab({ api, spec }: { api: SimulateApi; spec: SimSpec }) {
  const params = Object.entries(spec.parameters ?? {});
  const states = Object.keys(spec.rhs ?? spec.initial_state ?? {});
  const [parameter, setParameter] = useState(params[0]?.[0] ?? "");
  const [[start, stop], setRange] = useState(() => sweepRange(params[0]?.[1]));
  const [steps, setSteps] = useState(60);
  const [observable, setObservable] = useState(states[0] ?? "");
  // The inputs may change after a sweep: the drawing keeps the ones it was made with.
  const [sweep, setSweep] = useState<{ result: unknown; parameter: string; observable: string; start: number; stop: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  if (!params.length) return <p className={ui.note}>This model has no parameter to sweep.</p>;
  const run = () => {
    controller.current?.abort();
    const mine = new AbortController();
    controller.current = mine;
    setBusy(true);
    setError(null);
    bifurcation(api, { spec, parameter, start, stop, steps, observable, transient_fraction: 0.5 }, mine.signal).then(
      (r) => {
        if (mine.signal.aborted) return;
        setSweep({ result: r, parameter, observable, start, stop });
        setBusy(false);
      },
      (e) => {
        if (mine.signal.aborted) return;
        setError(shownError(e));
        setBusy(false);
      },
    );
  };
  const result = sweep?.result;
  const pts = bifurcationScatter(result);
  const doubling = firstDoubling(result);
  const ys = pts.map((p) => p.y);
  const lo = ys.length ? Math.min(...ys) : 0;
  const hi = ys.length ? Math.max(...ys) : 1;
  const from = sweep?.start ?? 0;
  const to = sweep?.stop ?? 1;
  const room = 0.04 * ((isFlat(lo, hi) ? Math.abs(hi) : hi - lo) || 1);
  const range = { x: [from, to] as [number, number], y: [lo - room, hi + room] as [number, number] };
  const { sx, sy } = scales(range);
  const truncated = !!(result && typeof result === "object" && (result as { truncated?: boolean }).truncated);
  return (
    <div>
      <div className={styles.icRow}>
        <label className={styles.ic}>
          Parameter
          <select value={parameter} onChange={(e) => {
            setParameter(e.target.value);
            setRange(sweepRange(spec.parameters?.[e.target.value]));
          }}>
            {params.map(([k]) => <option key={k}>{k}</option>)}
          </select>
        </label>
        <label className={styles.ic}>From <NumberField value={start} onValue={(v) => setRange([v, stop])} /></label>
        <label className={styles.ic}>To <NumberField value={stop} onValue={(v) => setRange([start, v])} /></label>
        <label className={styles.ic}>
          Steps <NumberField min={2} max={200} value={steps} onValue={(v) => setSteps(Math.max(2, Math.min(200, Math.round(v))))} />
        </label>
        <label className={styles.ic}>
          Quantity
          <select value={observable} onChange={(e) => setObservable(e.target.value)}>
            {states.map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
        <button type="button" className={styles.reset} onClick={run} disabled={busy || stop === start}>
          {busy ? "Sweeping…" : "Run sweep"}
        </button>
      </div>
      {error && <p className={ui.warnNote} role="status">{error}</p>}
      {pts.length > 0 && (
        <div className={ui.plainChart} style={{ maxWidth: MAX_WIDTH }}>
          <svg viewBox={`0 0 ${BOX.w} ${BOX.h}`} role="img" aria-label={`Bifurcation diagram: maxima of ${sweep?.observable} against ${sweep?.parameter}`}>
            <Axes range={range} xName={sweep?.parameter ?? ""} yName={`maxima of ${sweep?.observable ?? ""}`} />
            {pts.map((p, i) => (
              <circle key={i} cx={sx(p.p)} cy={sy(p.y)} r={p.kind === "steady" ? 2.2 : 1.8} className={p.kind === "steady" ? styles.steady : styles.dot} />
            ))}
            {doubling != null && <line x1={sx(doubling)} x2={sx(doubling)} y1={BOX.top} y2={BOX.h - BOX.bottom} className={ui.thresholdLine} />}
          </svg>
        </div>
      )}
      {sweep != null && (pts.length === 0 ? (
        <p className={ui.warnNote}>No value of {sweep.parameter} in this range gave a run that could be drawn. Try a smaller range or a shorter end time.</p>
      ) : (
        <p className={ui.note}>
          Maxima of {sweep.observable} after the transient.{" "}
          {sweepWords(sweep.result, sweep.parameter, (v) => fmt(v, 4))}
          {truncated ? " The sweep hit the time limit, so it stops early." : ""}
        </p>
      ))}
    </div>
  );
}
