// The string on the start page: the one-dimensional wave equation u_tt = c^2 u_xx - 2b u_t with fixed ends, stepped with
// the leapfrog scheme. Framework-free so `node --test` can check it against the exact modes.

export interface StringWave {
  /** Displacement at the nodes; the first and last are the fixed ends. */
  u: Float64Array;
  prev: Float64Array;
}

/** Courant number c*dt/dx. At 1 the undamped scheme is exact at the nodes; slightly below keeps the damped one stable. */
export const COURANT = 0.98;

export function createString(nodes: number): StringWave {
  return { u: new Float64Array(nodes), prev: new Float64Array(nodes) };
}

/** One time step; `damping` is b*dt. */
export function stepString(s: StringWave, damping: number): void {
  const { u, prev } = s;
  const r2 = COURANT * COURANT;
  const n = u.length;
  // prev[i] becomes the new displacement; u[i - 1] is still needed, and it is untouched until the arrays swap.
  for (let i = 1; i < n - 1; i++) {
    prev[i] = (2 * u[i] - (1 - damping) * prev[i] + r2 * (u[i + 1] - 2 * u[i] + u[i - 1])) / (1 + damping);
  }
  s.u = prev;
  s.prev = u;
}

/** Holds the string at rest in a triangle with its peak at `at` (0 to 1): the shape of a finger pulling it aside. */
export function holdString(s: StringWave, at: number, height: number): void {
  const last = s.u.length - 1;
  const peak = Math.min(last - 1, Math.max(1, Math.round(at * last)));
  for (let i = 0; i <= last; i++) {
    const y = i <= peak ? (height * i) / peak : (height * (last - i)) / (last - peak);
    s.u[i] = y;
    s.prev[i] = y;
  }
}

/** A light tap: a smooth bump `width` nodes wide added at `at`, which splits into two travelling waves. */
export function tapString(s: StringWave, at: number, height: number, width: number): void {
  const last = s.u.length - 1;
  const centre = Math.min(last - width, Math.max(width, at * last));
  for (let i = 1; i < last; i++) {
    const d = Math.abs(i - centre) / width;
    if (d >= 1) continue;
    const y = height * Math.cos((d * Math.PI) / 2) ** 2;
    s.u[i] += y;
    s.prev[i] += y;
  }
}

/**
 * Sounds the string's `mode`-th harmonic: adds one step of a force shaped like that mode, at its own frequency. Resonance
 * then builds the standing wave up to `height` over about a second, and it rings down when the force stops.
 */
export function driveString(s: StringWave, mode: number, height: number, damping: number, step: number): void {
  const last = s.u.length - 1;
  const k = (Math.PI * mode) / last;
  const w = 2 * Math.asin(COURANT * Math.sin(k / 2));
  const push = 2 * damping * Math.sin(w) * height * Math.cos(w * step);
  for (let i = 1; i < last; i++) s.u[i] += push * Math.sin(k * i);
}

/** The largest displacement, to tell when the string has come to rest. */
export function amplitude(s: StringWave): number {
  let max = 0;
  for (let i = 0; i < s.u.length; i++) max = Math.max(max, Math.abs(s.u[i]), Math.abs(s.u[i] - s.prev[i]) * 8);
  return max;
}
