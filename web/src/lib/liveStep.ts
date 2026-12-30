// What a run is doing once its answer text is on the screen. Framework-free so `node --test` can import it.

import type { ThoughtStep } from "../types/chat";
import { expectedSeconds, remainingText } from "./routeTiming.ts";

interface StepLike {
  id?: string;
  title?: string;
  status?: string;
}

/** The step under way after the draft was written, or "" while the draft itself is still being written. */
export function stepAfterDraft(steps: readonly StepLike[]): string {
  const running = steps.filter((s) => s.status === "running");
  if (running.some((s) => s.id === "synthesis")) return "";
  return running.at(-1)?.title || "Checking the answer";
}

/** True while the literature or web search step of a live run is still running. */
export function searchRunning(thoughts: ThoughtStep[]): boolean {
  return thoughts.some(
    (t) => t.status === "running" && /archivon|websurfer|web search|literature/i.test(`${t.agent || ""} ${t.id || ""} ${t.title || ""}`)
  );
}

/** "about 2 min left" for a live run, from the approach its route step names ("Chose Direct workflow"). */
export function liveRemaining(thoughts: ThoughtStep[], elapsed: number): string | null {
  const route = thoughts.find((t) => typeof t.title === "string" && t.title.startsWith("Chose "));
  return route ? remainingText(expectedSeconds(String(route.title).slice(6)), elapsed) : null;
}
