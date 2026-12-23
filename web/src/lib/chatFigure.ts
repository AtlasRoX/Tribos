// A small figure for each chat: the Lissajous curve an oscilloscope draws from two sine waves, x = sin(a t + phase) and
// y = sin(b t). The pairs below stay legible at icon size and differ from each other at a glance.

export interface Figure {
  a: number;
  b: number;
  /** Degrees. */
  phase: number;
}

export const FIGURES: Figure[] = [
  { a: 1, b: 2, phase: 0 },
  { a: 1, b: 1, phase: 45 },
  { a: 3, b: 2, phase: 45 },
  { a: 2, b: 1, phase: 0 },
  { a: 1, b: 3, phase: 90 },
  { a: 1, b: 2, phase: 45 },
  { a: 2, b: 3, phase: 0 },
  { a: 1, b: 1, phase: 90 },
  { a: 3, b: 1, phase: 90 },
  { a: 1, b: 3, phase: 0 },
  { a: 3, b: 1, phase: 0 },
  { a: 1, b: 1, phase: 135 },
];

/** The curve as an SVG path in a `size` square, `inset` from its edges. */
export function figurePath({ a, b, phase }: Figure, size = 24, inset = 3.5): string {
  const r = size / 2 - inset;
  const p = (phase * Math.PI) / 180;
  const n = 96;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const t = (2 * Math.PI * i) / n;
    d += `${i ? "L" : "M"}${(size / 2 + r * Math.sin(a * t + p)).toFixed(2)} ${(size / 2 - r * Math.sin(b * t)).toFixed(2)}`;
  }
  return d;
}

function hash(id: string): number {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  return h >>> 0;
}

/**
 * The figure (an index in FIGURES) of each chat. It follows from the chat's id, moved on when one of the chats made just
 * before has the same, so chats that stand together in the sidebar look different; a new chat changes no older one's.
 */
export function chatFigures(chats: { id: string; createdAt?: string }[]): Map<string, number> {
  const oldestFirst = [...chats].sort((x, y) => (x.createdAt ?? "").localeCompare(y.createdAt ?? "") || x.id.localeCompare(y.id));
  const figures = new Map<string, number>();
  const recent: number[] = [];
  for (const { id } of oldestFirst) {
    let f = hash(id) % FIGURES.length;
    while (recent.includes(f)) f = (f + 1) % FIGURES.length;
    figures.set(id, f);
    recent.push(f);
    if (recent.length > FIGURES.length - 4) recent.shift();
  }
  return figures;
}
