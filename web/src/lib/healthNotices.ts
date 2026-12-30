// What the server found when it started and the user has to know: files that were damaged and put aside (/api/health).

import type { AlertInput } from "./alerts";
import type { BackendHealth } from "../types/api";

const shown = new Set<string>();

/** One alert per damaged file. Health is read again after some settings change, so a file is told only once. */
export function damagedFileAlerts(health: BackendHealth | null): AlertInput[] {
  const fresh = (health?.damaged_files ?? []).filter((f) => !shown.has(f.kept_as));
  fresh.forEach((f) => shown.add(f.kept_as));
  return fresh.map((f) => ({
    tone: "error",
    title: `The file with your ${f.what} was damaged`,
    detail: `It could not be read. Tribos kept it as ${f.kept_as} in its data folder and started a new, empty one.`,
  }));
}
