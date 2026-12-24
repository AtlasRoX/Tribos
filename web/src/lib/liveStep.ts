// What a run is doing once its answer text is on the screen. Framework-free so `node --test` can import it.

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
