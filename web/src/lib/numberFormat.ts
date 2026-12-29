// Compact number display for result cards (AUDIT-021): `digits` decimal places for |v| >= 1, but at least `digits`
// significant figures below 1 (0.0012345 shows as 0.00123, not 0.001), and exponent form outside [1e-3, 1e5), with at
// least three figures and up to `digits` (421234.56 with 6 shows as 4.21235e+5, so that a ± beside it makes sense).
export function formatNumber(v: number, digits = 3): string {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) {
    return v.toExponential(Math.max(2, digits - 1)).replace(/(\.\d\d\d*?)0+e/, "$1e");
  }
  if (a !== 0 && a < 1) return Number(v.toPrecision(Math.max(1, digits))).toString();
  return Number(v.toFixed(digits)).toString();
}

const RAISED: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/** A number as it is printed in a book: "2.10e+11" is 2.10×10¹¹, and the minus sign is a minus sign. For display only. */
export function typeset(text: string): string {
  return text
    .replace(/^(-?\d+(?:\.\d+)?)e([+-]?)0*(\d+)$/i, (_all, m: string, sign: string, n: string) => `${m}×10${Array.from((sign === "-" ? "-" : "") + n, (c) => RAISED[c]).join("")}`)
    .replace(/^-(?=\d)/, "−");
}
