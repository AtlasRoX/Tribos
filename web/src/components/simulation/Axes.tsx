"use client";

// The frame of a small chart with an x and a y quantity: a light grid at round values, the values on both axes, and the
// names of the quantities. The drawing is in pixels of a 600 x 340 box, so its text has the size of the card's text.

import React from "react";
import { innerTicks, tickText } from "@/lib/ticks";
import { styles as ui } from "../agentic/ui";

export const BOX = { w: 600, h: 340, left: 64, right: 14, top: 12, bottom: 42 };
/** Wider than this, the drawing grows with the card and its axis text becomes larger than the headings. */
export const MAX_WIDTH = 640;

type Box = typeof BOX;

export interface Range { x: [number, number]; y: [number, number] }

export function scales({ x, y }: Range, box: Box = BOX) {
  const spanX = x[1] - x[0] || 1;
  const spanY = y[1] - y[0] || 1;
  return {
    sx: (v: number) => box.left + ((v - x[0]) / spanX) * (box.w - box.left - box.right),
    sy: (v: number) => box.h - box.bottom - ((v - y[0]) / spanY) * (box.h - box.top - box.bottom),
  };
}

export function Axes({ range, xName, yName, box = BOX, grid = true }: { range: Range; xName: string; yName: string; box?: Box; grid?: boolean }) {
  const { sx, sy } = scales(range, box);
  const bottom = box.h - box.bottom;
  const middle = (box.top + bottom) / 2;
  return (
    <g>
      {innerTicks(range.x[0], range.x[1], Math.min(6, Math.floor((box.w - box.left - box.right) / 70))).map((v) => (
        <g key={`x${v}`}>
          {grid && <line className={ui.gridLine} x1={sx(v)} x2={sx(v)} y1={box.top} y2={bottom} />}
          <text className={ui.axisText} x={sx(v)} y={bottom + 16} textAnchor="middle">{tickText(v)}</text>
        </g>
      ))}
      {innerTicks(range.y[0], range.y[1], 5).map((v) => (
        <g key={`y${v}`}>
          {grid && <line className={ui.gridLine} x1={box.left} x2={box.w - box.right} y1={sy(v)} y2={sy(v)} />}
          <text className={ui.axisText} x={box.left - 8} y={sy(v)} textAnchor="end" dominantBaseline="middle">{tickText(v)}</text>
        </g>
      ))}
      <path className={ui.axis} fill="none" d={`M${box.left},${box.top}V${bottom}H${box.w - box.right}`} />
      <text className={ui.axisName} x={(box.left + box.w - box.right) / 2} y={box.h - 6} textAnchor="middle">{xName}</text>
      <text className={ui.axisName} x={12} y={middle} textAnchor="middle" transform={`rotate(-90 12 ${middle})`}>{yName}</text>
    </g>
  );
}
