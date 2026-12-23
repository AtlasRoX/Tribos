"use client";

// The start page's string: a real solution of the wave equation (lib/stringWave.ts), drawn edge to edge. It is plucked
// once when the page opens, answers the pointer that crosses it, takes a light tap for every character typed, and sounds
// a harmonic of its own for each example question (soundHarmonic). Its last positions stay visible for a moment, as on a
// long-exposure photograph. It draws only while it moves, and stays a still line for people who asked for less motion.

import React, { useEffect, useRef } from "react";
import { amplitude, createString, driveString, holdString, stepString, tapString } from "@/lib/stringWave";
import styles from "./Home.module.css";

const NODES = 241;
const STEPS_PER_SECOND = 300; // a wave crosses the window in about 0.8 s
const DAMPING = 0.0032;
const REST = 0.15; // px
const TRAIL = 18; // earlier positions kept
const TRAIL_STEPS = 5; // steps between two of them, 1/60 s
const HARMONIC_HEIGHT = 0.2; // of the canvas height

let sound: (mode: number | null) => void = () => {};

/** Lets the string on the page swing in its `mode`-th harmonic (that many loops) until it is called with null. */
export function soundHarmonic(mode: number | null): void {
  sound(mode);
}

export function PluckedString({ typed }: { typed: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tapRef = useRef<(at: number) => void>(() => {});

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    const string = createString(NODES);
    let frame = 0;
    let last = 0;
    let owed = 0;
    let width = 0;
    let height = 0;
    let mode: number | null = null;
    let steps = 0;
    let shownMode = 1; // whose nodes are marked, and how strongly
    let marks = 0;
    const trail = Array.from({ length: TRAIL }, () => new Float64Array(NODES));
    let newest = 0;

    const draw = () => {
      const ratio = window.devicePixelRatio || 1;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const line = (u: Float64Array) => {
        ctx.beginPath();
        for (let i = 0; i < NODES; i++) {
          const x = (i / (NODES - 1)) * width;
          const y = height / 2 + u[i];
          if (i) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
        }
        ctx.stroke();
      };
      const color = getComputedStyle(canvas).color;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineJoin = "round";
      if (frame) {
        ctx.lineWidth = 1;
        for (let k = TRAIL - 1; k > 0; k--) {
          ctx.globalAlpha = 0.3 * (1 - k / TRAIL) ** 1.5;
          line(trail[(newest - k + TRAIL) % TRAIL]);
        }
      }
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1.75;
      line(string.u);
      // The points of a harmonic that never move.
      if (marks > 0.01) {
        ctx.globalAlpha = marks;
        for (let n = 1; n < shownMode; n++) {
          ctx.beginPath();
          ctx.arc((n / shownMode) * width, height / 2, 3.5, 0, 2 * Math.PI);
          ctx.fill();
        }
        ctx.globalAlpha = 1;
      }
    };
    const tick = (now: number) => {
      // At most 50 ms are caught up: after a stall the string goes on from where it was.
      owed += (Math.min(50, now - last) / 1000) * STEPS_PER_SECOND;
      last = now;
      for (; owed >= 1; owed--) {
        stepString(string, DAMPING);
        steps++;
        if (mode) driveString(string, mode, height * HARMONIC_HEIGHT, DAMPING, steps);
        if (steps % TRAIL_STEPS === 0) {
          newest = (newest + 1) % TRAIL;
          trail[newest].set(string.u);
        }
      }
      marks += ((mode ? 1 : 0) - marks) * 0.05;
      if (!mode && marks < 0.01 && amplitude(string) < REST) {
        string.u.fill(0);
        string.prev.fill(0);
        frame = 0;
      } else {
        frame = requestAnimationFrame(tick);
      }
      draw();
    };
    const wake = () => {
      if (frame) return;
      for (const shape of trail) shape.set(string.u);
      last = performance.now();
      owed = 0;
      frame = requestAnimationFrame(tick);
    };
    const resize = () => {
      const box = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      width = box.width;
      height = box.height;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      draw();
    };

    tapRef.current = (at) => {
      if (still.matches || amplitude(string) > height * 0.3) return;
      tapString(string, at, 5, 9);
      wake();
    };
    sound = (next) => {
      if (still.matches || next === mode) return;
      mode = next;
      steps = 0;
      if (next) shownMode = next;
      wake();
    };
    // The pointer catches the string when it crosses the line, pulls it along, and lets go past a third of the height.
    let lastY: number | null = null;
    let held = false;
    const onMove = (e: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      const y = e.clientY - box.top - height / 2;
      const inside = e.clientX > box.left && e.clientX < box.right && Math.abs(y) < height / 2;
      if (still.matches || !inside) {
        if (held) wake();
        held = false;
        lastY = null;
        return;
      }
      if (!held && lastY !== null && lastY !== 0 && Math.sign(lastY) !== Math.sign(y)) held = true;
      if (held) {
        if (frame) cancelAnimationFrame(frame);
        frame = 0;
        holdString(string, (e.clientX - box.left) / width, y);
        draw();
        if (Math.abs(y) > height * 0.34) {
          held = false;
          wake();
        }
      }
      lastY = y;
    };
    const release = () => {
      if (held) wake();
      held = false;
      lastY = null;
    };

    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    resize();
    const theme = new MutationObserver(draw);
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });
    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("pointerleave", release);
    if (!still.matches) {
      holdString(string, 0.28, -height * 0.36);
      draw();
      wake();
    }
    return () => {
      cancelAnimationFrame(frame);
      sound = () => {};
      observer.disconnect();
      theme.disconnect();
      window.removeEventListener("pointermove", onMove);
      document.removeEventListener("pointerleave", release);
    };
  }, []);

  const before = useRef(typed);
  useEffect(() => {
    // Each character lands a little further along, as on a typewriter's carriage.
    if (typed > before.current && typed - before.current < 4) tapRef.current(0.3 + 0.4 * ((typed % 60) / 60));
    before.current = typed;
  }, [typed]);

  return <canvas ref={canvasRef} className={styles.string} aria-hidden="true" />;
}
