"use client";

// The phase portrait of two state variables: the explored trajectory (the original run faint underneath), the start
// point, and on request the vector field (dx/dt, dy/dt) on a grid over the plotted window.

import React, { useEffect, useId, useMemo, useState } from "react";
import { styles as ui } from "../agentic/ui";
import { type SimSpec, arrows, curvePath, phasePath } from "@/lib/simulationExplore";
import { isFlat } from "@/lib/ticks";
import { type SimulateApi, shownError, vectorField } from "@/services/simulateService";
import { Axes, BOX, MAX_WIDTH, scales } from "./Axes";
import styles from "./Simulation.module.css";

export function PhasePortrait({ api, spec, course, original, states }: {
  api: SimulateApi;
  spec: SimSpec;
  course: { series: Record<string, number[]> };
  original: { series: Record<string, number[]> } | null;
  states: string[];
}) {
  const [xv, setX] = useState(states[0] ?? "");
  const [yv, setY] = useState(states[1] ?? states[0] ?? "");
  const [showField, setShowField] = useState(false);
  const [field, setField] = useState<unknown>(null);
  const [error, setError] = useState<string | null>(null);
  const frame = `phase-frame-${useId().replace(/:/g, "")}`;
  const path = useMemo(() => phasePath(course, xv, yv), [course, xv, yv]);
  const ref = useMemo(() => (original ? phasePath(original, xv, yv) : []), [original, xv, yv]);
  const box = useMemo(() => {
    const all = [...path, ...ref];
    if (!all.length) return null;
    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]);
    const pad = (lo: number, hi: number): [number, number] => {
      const d = isFlat(lo, hi) ? Math.max(1, Math.abs(hi) * 1e-3) : (hi - lo) * 0.08;
      return [lo - d, hi + d];
    };
    return { x: pad(Math.min(...xs), Math.max(...xs)), y: pad(Math.min(...ys), Math.max(...ys)) };
  }, [path, ref]);

  useEffect(() => {
    setField(null); // the arrows of the axes or the parameters before
    if (!showField || !box || xv === yv) return;
    const controller = new AbortController();
    vectorField(api, { spec, x_var: xv, y_var: yv, x_range: box.x, y_range: box.y, n: 15 }, controller.signal).then(
      (f) => {
        setField(f);
        setError(null);
      },
      (e) => {
        const m = shownError(e);
        if (m) setError(m);
      },
    );
    return () => controller.abort();
  }, [api, spec, xv, yv, box, showField]);

  if (states.length < 2) return <p className={ui.note}>A phase portrait needs at least two state variables.</p>;
  if (!box) return null;
  const { sx, sy } = scales(box);
  const d = (points: [number, number][]) => curvePath(points.map(([x, y]) => [sx(x), sy(y)]));
  return (
    <div>
      <div className={styles.icRow}>
        <label className={styles.ic}>
          Horizontal
          <select value={xv} onChange={(e) => setX(e.target.value)}>
            {states.map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
        <label className={styles.ic}>
          Vertical
          <select value={yv} onChange={(e) => setY(e.target.value)}>
            {states.map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
        <label className={styles.logToggle}>
          <input type="checkbox" checked={showField} onChange={(e) => setShowField(e.target.checked)} /> Show directions
        </label>
      </div>
      {error && <p className={ui.warnNote}>{error}</p>}
      <div className={ui.plainChart} style={{ maxWidth: MAX_WIDTH }}>
        <svg viewBox={`0 0 ${BOX.w} ${BOX.h}`} role="img" aria-label={`Phase portrait of ${yv} against ${xv}`}>
          <Axes range={box} xName={xv} yName={yv} />
          <clipPath id={frame}><rect x={BOX.left} y={BOX.top} width={BOX.w - BOX.left - BOX.right} height={BOX.h - BOX.top - BOX.bottom} /></clipPath>
          {showField && (
            <g clipPath={`url(#${frame})`}>
              {arrows(field).map(([x, y, dx, dy], i) => (
                <line key={i} x1={sx(x)} y1={sy(y)} x2={sx(x + dx)} y2={sy(y + dy)} className={styles.arrow} />
              ))}
            </g>
          )}
          {ref.length > 1 && <path d={d(ref)} className={ui.seriesSim} opacity={0.25} strokeDasharray="4 3" />}
          {path.length > 1 && <path d={d(path)} className={ui.seriesSim} />}
          {path[0] && <circle cx={sx(path[0][0])} cy={sy(path[0][1])} r={4} className={styles.start} />}
        </svg>
      </div>
    </div>
  );
}
