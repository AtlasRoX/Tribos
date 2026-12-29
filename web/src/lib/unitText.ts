// Units as a reader writes them: Pint names a compound unit by its factors ("meter / second ** 2"), shown as "m/s²".

const SYMBOLS: Record<string, string> = {
  meter: "m", millimeter: "mm", centimeter: "cm", kilometer: "km", second: "s", minute: "min", hour: "h", kilogram: "kg", gram: "g",
  ampere: "A", kelvin: "K", mole: "mol", candela: "cd", newton: "N", kilonewton: "kN", pascal: "Pa", kilopascal: "kPa",
  megapascal: "MPa", gigapascal: "GPa", joule: "J", kilojoule: "kJ", watt: "W", kilowatt: "kW", coulomb: "C", volt: "V",
  farad: "F", ohm: "Ω", henry: "H", hertz: "Hz", tesla: "T", weber: "Wb", siemens: "S", radian: "rad", degree: "°",
  degree_Celsius: "°C", liter: "L",
};
const POWERS: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/** Rewrites the Pint unit names in a text; words that are no unit are left as they are. */
export function unitText(text: string | null | undefined): string {
  const names = Object.keys(SYMBOLS).sort((a, b) => b.length - a.length).join("|");
  const unit = `\\b(?:${names})\\b(?:\\s*\\*\\*\\s*-?\\d+)?`;
  return String(text ?? "").replace(/(?<=[A-Za-zΩ°])\^(-?\d+)(?![\d.])/g, (_all, n: string) => Array.from(n, (c) => POWERS[c]).join("")).replace(new RegExp(`${unit}(?:\\s*[*/]\\s*${unit})*`, "g"), (m) =>
    m
      .replace(/\s*\*\*\s*(-?\d+)/g, (_all, n: string) => Array.from(n, (c) => POWERS[c]).join(""))
      .replace(/\s*\*\s*/g, "·")
      .replace(/\s*\/\s*/g, "/")
      .replace(new RegExp(`\\b(?:${names})(?![A-Za-z_])`, "g"), (n) => SYMBOLS[n]),
  );
}

const GREEK: Record<string, string> = { pi: "π", alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", eta: "η", theta: "θ", lambda: "λ", mu: "μ", nu: "ν", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", omega: "ω" };

/** A formula in program notation as a reader writes it: "pi**2*E*I/L**2" is π²·E·I/L². */
export function formulaText(text: string): string {
  return text
    .replace(/\s*\*\*\s*(-?\d+)(?![\d.])/g, (_all, n: string) => Array.from(n, (c) => POWERS[c]).join(""))
    .replace(/\s*\*\*\s*/g, "^")
    .replace(/\s*\*\s*/g, "·")
    .replace(/(?<![A-Za-z])[a-z]+(?![A-Za-z(])/g, (word) => GREEK[word] ?? word);
}
