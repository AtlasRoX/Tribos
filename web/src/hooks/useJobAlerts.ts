"use client";

import { useEffect, useRef } from "react";
import type { AuthHeaders } from "@/services/datasetService";
import { listJobs } from "@/services/agentService";
import type { JobSummary } from "@/types/agentic";
import { pushAlert } from "@/lib/alerts";
import { noticeFinished } from "@/lib/finishNotice";
import { jobNews, jobState } from "@/lib/jobList";

const POLL_MS = 10_000;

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
        known.current = new Map(jobs.map((j) => [j.job_id, String(j.status)]));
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
