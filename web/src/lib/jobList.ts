// What the background jobs panel says about a job: its title, its state in plain words, and when it was asked.

import type { JobSummary } from "@/types/agentic";

export type JobTone = "working" | "waiting" | "ok" | "bad" | "stopped";

export interface JobState {
  word: string;
  tone: JobTone;
  /** Still running or waiting to run. */
  active: boolean;
  /** Ended without an answer: it can be started again from where it stopped. */
  resumable: boolean;
}

const STATES: Record<string, JobState> = {
  queued: { word: "Waiting to start", tone: "waiting", active: true, resumable: false },
  running: { word: "Working", tone: "working", active: true, resumable: false },
  waiting_approval: { word: "Waiting for your approval", tone: "waiting", active: true, resumable: false },
  succeeded: { word: "Finished", tone: "ok", active: false, resumable: false },
  completed: { word: "Finished", tone: "ok", active: false, resumable: false },
  failed: { word: "Failed", tone: "bad", active: false, resumable: true },
  cancelled: { word: "Stopped", tone: "stopped", active: false, resumable: true },
  interrupted: { word: "Interrupted", tone: "stopped", active: false, resumable: true },
};

export function jobState(status: unknown): JobState {
  const s = typeof status === "string" ? status : "";
  const word = s.replace(/_/g, " ");
  return STATES[s] ?? { word: word ? word[0].toUpperCase() + word.slice(1) : "Unknown state", tone: "stopped", active: false, resumable: false };
}

/** The text the user typed when the server kept it; `message` can also hold the text read from attached images. */
export function jobTitle(j: JobSummary): string {
  const text = String(j.title || j.request?.display_message || j.request?.message || j.message || "").replace(/\s+/g, " ").trim();
  return text || j.job_id;
}

function dateOf(v: unknown): Date | null {
  if (v == null || v === "") return null;
  const d = typeof v === "number" ? new Date(v < 1e12 ? v * 1000 : v) : new Date(String(v));
  return Number.isNaN(d.getTime()) ? null : d;
}

export const jobDate = (j: JobSummary): Date | null => dateOf(j.created ?? j.created_at);

/** For use inside a sentence: "14:05" today, "yesterday 14:05", otherwise the date with the time. */
export function timeWords(d: Date | null, now: Date = new Date()): string {
  if (!d) return "";
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((day(now) - day(d)) / 86_400_000);
  if (days === 0) return time;
  if (days === 1) return `yesterday ${time}`;
  const date = d.toLocaleDateString([], { day: "numeric", month: "short", ...(d.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }) });
  return `${date} ${time}`;
}

/** Newest first, the jobs still going apart from the ones that ended. */
export function groupJobs(jobs: JobSummary[]): { active: JobSummary[]; ended: JobSummary[] } {
  const sorted = [...jobs].sort((a, b) => (jobDate(b)?.getTime() ?? 0) - (jobDate(a)?.getTime() ?? 0));
  return { active: sorted.filter((j) => jobState(j.status).active), ended: sorted.filter((j) => !jobState(j.status).active) };
}
