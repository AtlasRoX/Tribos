// What the background jobs panel says about a job: its title, its state in plain words, and when it was asked.

import type { JobSummary } from "@/types/agentic";
import type { AlertInput } from "@/lib/alerts";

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

/** A time from the server (seconds, milliseconds or ISO text), or null. */
export function dateOf(v: unknown): Date | null {
  if (v == null || v === "") return null;
  const d = typeof v === "number" ? new Date(v < 1e12 ? v * 1000 : v) : new Date(String(v));
  return Number.isNaN(d.getTime()) ? null : d;
}

export const jobDate = (j: JobSummary): Date | null => dateOf(j.created ?? j.created_at);

export interface JobNews {
  job: JobSummary;
  alert: AlertInput;
}

/** What the user should hear about: jobs that ended, or began to wait for them, since `known` (job id to state) was read. */
export function jobNews(known: ReadonlyMap<string, string>, jobs: JobSummary[]): JobNews[] {
  return jobs.flatMap((job): JobNews[] => {
    const before = known.get(job.job_id);
    const status = String(job.status);
    if (before === undefined || before === status || !jobState(before).active) return [];
    const { active, tone } = jobState(status);
    const detail = jobTitle(job);
    if (status === "waiting_approval") return [{ job, alert: { tone: "info", title: "A background job needs your approval", detail } }];
    if (active || status === "cancelled") return []; // the user stopped it: no news
    if (tone === "ok") return [{ job, alert: { tone: "success", title: "Your background answer is ready", detail } }];
    return [{ job, alert: { tone: "error", title: tone === "bad" ? "A background job failed" : "A background job was interrupted", detail } }];
  });
}

/** The jobs of the user that are still going. A step of a research project goes on by itself after a restart. */
export const activeJobs = (jobs: JobSummary[]): JobSummary[] =>
  jobs.filter((job) => job.origin !== "campaign" && jobState(job.status).active);

/** One run of a job, to remember that the user has heard of its end. */
const runKey = (job: JobSummary): string => `${job.job_id}:${job.run_id ?? ""}`;

/**
 * The jobs that the last close or a restart of the engine cut off, as one alert, and the list to remember (`told`, as
 * read before): each run is told once, although its job stays interrupted until the user resumes or deletes it.
 */
export function interruptedNews(jobs: JobSummary[], told: readonly string[]): { alert: AlertInput | null; told: string[] } {
  const cut = jobs.filter((j) => j.origin !== "campaign" && j.status === "interrupted" && /^The server (restarted|stopped) while/.test(j.error ?? ""));
  const news = cut.filter((j) => !told.includes(runKey(j)));
  const one = news.length === 1;
  const names = news.slice(0, 3).map((j) => `“${jobTitle(j)}”`).join(", ") + (news.length > 3 ? ` and ${news.length - 3} more` : "");
  return {
    alert: news.length === 0 ? null : {
      tone: "error",
      title: one ? "A background job was interrupted" : `${news.length} background jobs were interrupted`,
      detail: `${names}. Tribos was closed or restarted before ${one ? "it was" : "they were"} finished. Resume ${one ? "it" : "them"} from Jobs.`,
    },
    told: cut.map(runKey),
  };
}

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
