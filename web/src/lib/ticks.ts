import { typeset } from "./numberFormat.ts";

/** Values that differ only by rounding (a run started at its steady state, a conserved total): one value, not a range. */
export function isFlat(lo: number, hi: number): boolean {
  return hi - lo <= 1e-12 * Math.max(Math.abs(lo), Math.abs(hi));
}

/** No axis needs more ticks than this. */
const MAX_TICKS = 50;

/**
 * About `count` steps of 1, 2, 2.5 or 5 x 10^n over [lo, hi]; with `outer` the first and last tick bound the data.
 * The ticks are whole multiples of the step, counted by an integer: adding the step to a large value can change nothing.
 */
export function roundTicks(lo: number, hi: number, count: number, outer: boolean): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (isFlat(lo, hi)) return [lo];
  const parts = Math.max(1, count);
  const raw = Number.isFinite(hi - lo) ? (hi - lo) / parts : hi / parts - lo / parts;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  if (!(step > 0)) return [lo]; // a range below the smallest number
  const first = outer ? Math.floor(lo / step + 1e-9) : Math.ceil(lo / step - 1e-9);
  const last = outer ? Math.ceil(hi / step - 1e-9) : Math.floor(hi / step + 1e-9);
  const out: number[] = [];
  for (let k = 0; k <= Math.min(last - first, MAX_TICKS - 1); k++) out.push(Number(((first + k) * step).toPrecision(15)));
  return out.filter(Number.isFinite);
}

/** Round tick values covering [lo, hi] (the outer ticks bound the data): about `count` steps of 1, 2, 2.5 or 5 x 10^n. */
export function niceTicks(lo: number, hi: number, count = 4): number[] {
  return roundTicks(lo, hi, count, true);
}

/** The ticks of niceTicks that lie inside [lo, hi]. */
export function innerTicks(lo: number, hi: number, count = 5): number[] {
  const slack = (hi - lo) * 1e-9;
  return niceTicks(lo, hi, count).filter((v) => v >= lo - slack && v <= hi + slack);
}

export function tickText(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e6 || a < 0.001) return typeset(String(Number(v.toPrecision(3)).toExponential()));
  if (a >= 10000) return typeset(Number(v.toPrecision(6)).toLocaleString("en-US"));
  return typeset(String(Number(v.toPrecision(4))));
}
