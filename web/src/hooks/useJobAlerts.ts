"use client";

import { useEffect, useRef } from "react";
import type { AuthHeaders } from "@/services/datasetService";
import { listJobs } from "@/services/agentService";
import type { JobSummary } from "@/types/agentic";
import { pushAlert } from "@/lib/alerts";
import { noticeFinished } from "@/lib/finishNotice";
import { activeJobs, interruptedNews, jobNews, jobState } from "@/lib/jobList";
import { emitUi } from "@/lib/uiEvents";

const POLL_MS = 10_000;
/** The interrupted runs the user has heard of; also kept over a restart, which is what interrupts them. */
const TOLD_KEY = "tribos-interrupted-jobs";

function readTold(): string[] {
  try {
    const told: unknown = JSON.parse(localStorage.getItem(TOLD_KEY) ?? "[]");
    return Array.isArray(told) ? told.filter((t) => typeof t === "string") : [];
  } catch {
    return [];
  }
}

/** One alert for the jobs that ended with the engine. `quiet` when their end was seen, and told, in this session. */
function tellInterrupted(jobs: JobSummary[], quiet: boolean): void {
  const { alert, told } = interruptedNews(jobs, readTold());
  if (alert && !quiet) pushAlert({ ...alert, action: { label: "Show jobs", run: () => emitUi("tribos:jobs", {}) } });
  try {
    localStorage.setItem(TOLD_KEY, JSON.stringify(told));
  } catch {
    // storage blocked: the alert comes again at the next start
  }
}

/** Tells the user when a background job has ended or needs them. It only asks the server while a job is going. */
export function useJobAlerts({ backendUrl, authHeaders, refreshKey, onOpen }: {
  backendUrl: string;
  authHeaders: AuthHeaders;
  /** Change to look again (a job was started, the access token changed). */
  refreshKey: string;
  /** Shows the job; undefined for the one that is already followed on screen, which needs no alert. */
  onOpen: (job: JobSummary) => (() => void) | undefined;
}): void {
  const latest = useRef({ authHeaders, onOpen });
  useEffect(() => {
    latest.current = { authHeaders, onOpen };
  });
  const known = useRef(new Map<string, string>());
  const looked = useRef(false);

  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    const look = async () => {
      const jobs = await listJobs(backendUrl, (extra) => latest.current.authHeaders(extra)).catch(() => null);
      if (stopped) return;
      if (jobs) {
        for (const { job, alert } of jobNews(known.current, jobs)) {
          if (!latest.current.onOpen(job)) continue;
          pushAlert({ ...alert, action: { label: "Open", run: () => latest.current.onOpen(job)?.() } });
          noticeFinished(alert.title, alert.detail ?? "", Infinity);
        }
        tellInterrupted(jobs, looked.current);
        looked.current = true;
        known.current = new Map(jobs.map((j) => [j.job_id, String(j.status)]));
        // The window's close button asks first while a job runs (components/WindowControls.tsx).
        if (activeJobs(jobs).length) document.documentElement.setAttribute("data-job-running", "");
        else document.documentElement.removeAttribute("data-job-running");
      }
      if ([...known.current.values()].some((status) => jobState(status).active)) timer = window.setTimeout(look, POLL_MS);
    };
    void look();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [backendUrl, refreshKey]);
}
