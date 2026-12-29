import { typeset } from "./numberFormat.ts";

/** Round tick values covering [lo, hi] (the outer ticks bound the data): about `count` steps of 1, 2, 2.5 or 5 x 10^n. */
export function niceTicks(lo: number, hi: number, count = 4): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  const end = Math.ceil(hi / step - 1e-9) * step;
  for (let v = Math.floor(lo / step + 1e-9) * step; v <= end + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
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
