"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Check, CircleAlert, CircleStop, Clock, Inbox, Pause, RefreshCw, RotateCcw, Trash2 } from "lucide-react";
import type { AuthHeaders } from "@/services/datasetService";
import { cancelJob, deleteJob, listJobs, resumeJob } from "@/services/agentService";
import type { JobSummary } from "@/types/agentic";
import { onUi } from "@/lib/uiEvents";
import { groupJobs, jobDate, jobState, jobTitle, timeWords, type JobTone } from "@/lib/jobList";
import { WorkingWave } from "@/components/home/WorkingWave";
import { PanelEmpty, PanelError, SidePanel, panelStyles } from "@/components/panel/SidePanel";
import { FRAMEWORK_NAMES } from "./AgentRunPanel";
import { str, styles } from "./ui";

const POLL_MS = 5000;

const icon = { width: 16, height: 16 } as const;

function JobMark({ tone }: { tone: JobTone }) {
  const color = tone === "ok" ? "ok" : tone === "bad" ? "bad" : tone === "working" ? "info" : undefined;
  return (
    <span className={panelStyles.mark} data-tone={color} aria-hidden="true">
      {tone === "working" ? <WorkingWave />
        : tone === "waiting" ? <Clock style={icon} />
        : tone === "ok" ? <Check style={icon} />
        : tone === "bad" ? <CircleAlert style={icon} />
        : <Pause style={icon} />}
    </span>
  );
}

/** Background jobs (F13): list, state, open (reattach to the event stream), stop, resume, delete. */
export function JobsPanel({
  backendUrl,
  authHeaders,
  refreshKey,
  onOpen,
  openDisabled,
  ready = true,
}: {
  backendUrl: string;
  authHeaders: AuthHeaders;
  /** Change to reload (e.g. after submitting a job, or when the access token changes). */
  refreshKey: number | string;
  onOpen: (job: JobSummary) => void;
  /** True while another answer is streaming; opening a job waits until it finishes. */
  openDisabled: boolean;
  /** False until the address and the access token have been read. */
  ready?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [jobs, setJobs] = useState<JobSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const authRef = useRef(authHeaders);
  useEffect(() => {
    authRef.current = authHeaders;
  });

  const load = useCallback(async () => {
    try {
      setJobs(await listJobs(backendUrl, (extra) => authRef.current(extra)));
      setError(null);
      setUnavailable(false);
    } catch (err) {
      const e = err as { status?: number; message?: string };
      if (e?.status === 404) setUnavailable(true);
      else setError(e?.message || "Your jobs could not be loaded.");
    }
  }, [backendUrl]);

  useEffect(() => {
    if (ready) void load(); // not before the address and the token are known
  }, [load, refreshKey, ready]);

  const { active, ended } = groupJobs(jobs ?? []);
  const activeCount = active.length;

  // Poll while the panel is open, or slowly while a job is still running (keeps the badge honest).
  useEffect(() => {
    if (!ready || (!open && activeCount === 0)) return;
    const t = setInterval(() => void load(), open ? POLL_MS : POLL_MS * 4);
    return () => clearInterval(t);
  }, [open, activeCount, load, ready]);

  useEffect(() => {
    if (open && ready) void load();
  }, [open, load, ready]);

  useEffect(() => onUi("tribos:jobs", () => setOpen(true)), []);

  const close = () => {
    setOpen(false);
    setConfirming(null);
  };

  const act = async (j: JobSummary, fn: typeof cancelJob, failed: string) => {
    setBusyId(j.job_id);
    try {
      await fn(backendUrl, authHeaders, j.job_id);
      setConfirming(null);
      await load();
    } catch (err) {
      setError(`${failed} ${(err as Error)?.message || ""}`.trim());
    } finally {
      setBusyId(null);
    }
  };

  if (unavailable) return null;

  const row = (j: JobSummary) => {
    const state = jobState(j.status);
    const title = jobTitle(j);
    const approach = str(j.request?.framework);
    const asked = timeWords(jobDate(j));
    const busy = busyId === j.job_id;
    return (
      <li key={j.job_id} className={panelStyles.row} data-open={!openDisabled || undefined}>
        <JobMark tone={state.tone} />
        <div className={panelStyles.main}>
          <button
            type="button"
            className={panelStyles.name}
            disabled={openDisabled}
            title={openDisabled ? "Wait for the running answer to finish" : state.active ? "Follow it in the chat it was asked in" : "Show it in the chat it was asked in"}
            onClick={() => {
              onOpen(j);
              close();
            }}
          >
            {title}
          </button>
          <p className={panelStyles.meta}>
            {[state.word, asked && `asked ${asked}`, approach ? FRAMEWORK_NAMES[approach] || approach : ""].filter(Boolean).join(", ")}
          </p>
          {j.error ? <p className={panelStyles.problem}>{str(j.error)}</p> : null}
          {confirming === j.job_id && (
            <div className={panelStyles.confirm}>
              <span>Delete this job and its saved result?</span>
              <button type="button" className={`${panelStyles.small} ${panelStyles.danger}`} disabled={busy} onClick={() => void act(j, deleteJob, "The job was not deleted.")}>
                Delete
              </button>
              <button type="button" className={panelStyles.small} onClick={() => setConfirming(null)}>Keep</button>
            </div>
          )}
        </div>
        {confirming !== j.job_id && (
          <div className={panelStyles.actions}>
            {state.active && (
              <button type="button" className="icon-btn" disabled={busy} onClick={() => void act(j, cancelJob, "The job was not stopped.")} aria-label={`Stop: ${title}`} title="Stop">
                <CircleStop style={{ width: 16, height: 16 }} aria-hidden="true" />
              </button>
            )}
            {state.resumable && (
              <button type="button" className="icon-btn" disabled={busy} onClick={() => void act(j, resumeJob, "The job was not resumed.")} aria-label={`Resume: ${title}`} title="Resume">
                <RotateCcw style={{ width: 15, height: 15 }} aria-hidden="true" />
              </button>
            )}
            {!state.active && (
              <button type="button" className="icon-btn" disabled={busy} onClick={() => setConfirming(j.job_id)} aria-label={`Delete: ${title}`} title="Delete">
                <Trash2 style={{ width: 15, height: 15 }} aria-hidden="true" />
              </button>
            )}
          </div>
        )}
      </li>
    );
  };

  return (
    <>
      <button
        type="button"
        className={styles.headerBtn}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((v) => !v)}
        title="Background jobs"
      >
        <Inbox style={{ width: 15, height: 15, flexShrink: 0 }} aria-hidden="true" />
        <span className="hidden sm:inline">Jobs</span>
        {activeCount > 0 && (
          <span className={styles.badgeCount} aria-label={`${activeCount} running`}>
            {activeCount}
          </span>
        )}
      </button>

      {open && (
        <SidePanel
          id="jobs-drawer"
          title="Background jobs"
          onClose={close}
          actions={
            <button type="button" className="icon-btn" onClick={() => void load()} aria-label="Refresh jobs" title="Refresh">
              <RefreshCw style={{ width: 15, height: 15 }} aria-hidden="true" />
            </button>
          }
        >
          {error && <PanelError onRetry={() => void load()}>{error}</PanelError>}
          {active.length > 0 && <h3 className={panelStyles.group}>In progress</h3>}
          {active.length > 0 && <ul className={panelStyles.list}>{active.map(row)}</ul>}
          {ended.length > 0 && <h3 className={panelStyles.group}>Earlier</h3>}
          {ended.length > 0 && <ul className={panelStyles.list}>{ended.map(row)}</ul>}
          {jobs?.length === 0 && !error && (
            <PanelEmpty title="No background jobs">
              Turn on Background under the question box before you ask. The question then runs here while you work on something else.
            </PanelEmpty>
          )}
          {jobs === null && !error && <p className={panelStyles.loading} role="status"><WorkingWave /> Loading your jobs</p>}
        </SidePanel>
      )}
    </>
  );
}
