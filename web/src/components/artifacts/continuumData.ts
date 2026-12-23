// Data shaping for the solver-study card (ContinuumArtifact.tsx), free of React so node tests can import it.

export type SolverCheck = { name: string; level: string; value?: number | null; relation?: string; limit?: number; passed?: boolean; detail?: string };
export type SolverRequirement = { name: string; value?: number | null; minimum?: number | null; maximum?: number | null; unit?: string; passed?: boolean };
export type SolverStudy = {
  run_id: string;
  kind: string;
  title: string;
  verified: boolean;
  wanted_seal: string;
  reason: string;
  seals: string[];
  quantities: { name: string; value: number }[];
  requirements: SolverRequirement[];
  checks: SolverCheck[];
  assumptions: string[];
  notes: string[];
  files: string[];
  picture: string | null;
};

const KINDS: Record<string, string> = {
  geometry: "3D geometry",
  structural: "Stress analysis",
  circuit: "Circuit simulation",
  flow: "Flow simulation",
};
const SEALS: Record<string, string> = {
  geometry_valid: "valid geometry",
  mesh_verified: "mesh checked",
  solver_converged: "solver converged",
  mesh_independent: "mesh independent",
};
const LEVELS: Record<string, string> = {
  L0: "Solid",
  L1: "Assembly and manufacture",
  L2: "Mesh",
  L3: "Solver",
  refinement: "Mesh independence",
};

export function solverStudies(data: unknown): SolverStudy[] {
  return Array.isArray(data) ? data.filter((d) => d && typeof d === "object" && typeof d.run_id === "string" && Array.isArray(d.checks)) : [];
}

export const studyTitle = (s: SolverStudy) => (s.title ? `${KINDS[s.kind] ?? "Solver study"}: ${s.title}` : KINDS[s.kind] ?? "Solver study");
export const sealName = (seal: string) => SEALS[seal] ?? seal;

/** The badge: only a study that earned the seal it was after counts as verified. */
export function studyBadge(s: SolverStudy): { tone: "ok" | "bad"; text: string } {
  return s.verified ? { tone: "ok", text: `verified: ${sealName(s.wanted_seal)}` } : { tone: "bad", text: "not verified" };
}

/** Per level: how many checks passed, and the ones that did not. */
export function checkLevels(s: SolverStudy): { level: string; passed: number; total: number; failed: SolverCheck[] }[] {
  return Object.keys(LEVELS)
    .map((level) => {
      const checks = s.checks.filter((c) => c.level === level);
      const failed = checks.filter((c) => c.passed !== true);
      return { level: LEVELS[level], passed: checks.length - failed.length, total: checks.length, failed };
    })
    .filter((l) => l.total > 0);
}

/** "min_safety_factor" -> "Min safety factor", "bandwidth[Hz]" -> "Bandwidth" with its unit apart. */
export function quantityLabel(name: string): { label: string; unit: string } {
  const unit = /\[([^\]]*)\]/.exec(name)?.[1] ?? /_(mm|kg|m2|m3|MPa|pct|deg)$/.exec(name)?.[1] ?? "";
  const bare = name.replace(/\[[^\]]*\]/, "").replace(/_(mm|kg|m2|m3|MPa|pct|deg)$/, "").replace(/_/g, " ").replace(/\s+/g, " ").trim();
  return { label: bare.charAt(0).toUpperCase() + bare.slice(1), unit: { pct: "%", deg: "°", m2: "m²", m3: "m³" }[unit] ?? unit };
}

export function requirementText(r: SolverRequirement): string {
  const bounds = [r.minimum != null ? `at least ${r.minimum}` : "", r.maximum != null ? `at most ${r.maximum}` : ""].filter(Boolean).join(", ");
  return `${bounds}${r.unit ? ` ${r.unit}` : ""}`;
}

/** The embedded picture, only when it is a PNG data address. */
export const pictureSrc = (s: SolverStudy) => (typeof s.picture === "string" && /^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(s.picture) ? s.picture : null);
