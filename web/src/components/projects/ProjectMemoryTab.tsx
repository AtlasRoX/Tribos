"use client";

// The project's memory: search, a review filter, approve or reject each fact with a note, edit, invalidate or delete,
// add a fact by hand, and a history drawer per fact (its versions, oldest first). Viewers read only.

import React, { useState } from "react";
import { Check, History, Plus, Search, Trash2, X } from "lucide-react";
import { useProjectResource } from "@/hooks/useProjectResource";
import { addFact, deleteFact, getFactHistory, getProjectMemory, patchFact, reviewFact } from "@/services/agentService";
import { type AuthHeaders, errorMessage } from "@/services/apiClient";
import type { FactReviewStatus, MemoryFact } from "@/types/agentic";
import styles from "./Projects.module.css";
import { SidePanel, panelStyles } from "@/components/panel/SidePanel";
import { askConfirm } from "@/lib/confirm";
import { timeWords } from "@/lib/jobList";
import { personName } from "@/lib/sidebarData";

const FILTERS: (FactReviewStatus | "all")[] = ["all", "pending", "approved", "rejected"];
const STATUS_WORDS: Record<string, string> = { pending: "To review", approved: "Approved", rejected: "Rejected" };

function factLine(f: MemoryFact): string {
  return `${f.subject ?? ""} ${String(f.relation ?? "").replace(/_/g, " ")} ${f.object ?? ""}${f.value ? ` (${f.value})` : ""}`.trim();
}

export function ProjectMemoryTab({ backendUrl, auth, projectId, canWrite, currentUser }: {
  currentUser?: string;
  backendUrl: string;
  auth: AuthHeaders;
  projectId: string;
  canWrite: boolean;
}) {
  const [query, setQuery] = useState("");
  const [applied, setApplied] = useState("");
  const [filter, setFilter] = useState<FactReviewStatus | "all">("all");
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [editing, setEditing] = useState<{ id: string; object: string } | null>(null);
  const [history, setHistory] = useState<{ id: string; versions: MemoryFact[] } | null>(null);
  const [draft, setDraft] = useState({ subject: "", relation: "", object: "" });
  const [error, setError] = useState<string | null>(null);
  const facts = useProjectResource(
    () => getProjectMemory(backendUrl, auth, projectId, applied, {
      reviewStatus: filter === "all" ? undefined : filter, includeInvalid: filter === "rejected", limit: 200,
    }),
    `${projectId}|${applied}|${filter}`,
  );
  /** False when the server refused; what was typed then stays. */
  const act = async (fn: () => Promise<unknown>): Promise<boolean> => {
    try {
      await fn();
      setError(null);
      await facts.reload();
      return true;
    } catch (err) {
      setError(errorMessage(err, "The change was not saved."));
      return false;
    }
  };

  return (
    <div>
      <form className={styles.toolbar} onSubmit={(e) => { e.preventDefault(); setApplied(query); }}>
        <span className={styles.searchBox}>
          <Search style={{ width: 13, height: 13 }} aria-hidden="true" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search memory" aria-label="Search memory" />
        </span>
        <select value={filter} onChange={(e) => setFilter(e.target.value as FactReviewStatus | "all")} aria-label="Review filter">
          {FILTERS.map((f) => <option key={f} value={f}>{f === "all" ? "All facts" : STATUS_WORDS[f]}</option>)}
        </select>
      </form>
      {error && <p className={styles.error} role="alert">{error}</p>}
      {facts.unavailable && <p className={styles.notice}>This server does not support project memory review yet.</p>}
      {facts.error && <p className={styles.error} role="alert">{facts.error}</p>}
      {facts.loading && !facts.data && <p className={styles.notice}>Loading…</p>}
      {canWrite && (
        <form className={styles.addFact} onSubmit={(e) => {
          e.preventDefault();
          void act(() => addFact(backendUrl, auth, projectId, draft)).then((ok) => ok && setDraft({ subject: "", relation: "", object: "" }));
        }}>
          <label className={styles.factField}>
            What
            <input placeholder="M12 bolt" value={draft.subject} onChange={(e) => setDraft({ ...draft, subject: e.target.value })} required />
          </label>
          <label className={styles.factField}>
            Property
            <input placeholder="has a pretension of" value={draft.relation} onChange={(e) => setDraft({ ...draft, relation: e.target.value })} required />
          </label>
          <label className={styles.factField}>
            Value
            <input placeholder="45 kN" value={draft.object} onChange={(e) => setDraft({ ...draft, object: e.target.value })} required />
          </label>
          <button type="submit" className={styles.btn}><Plus style={{ width: 12, height: 12 }} /> Add fact</button>
        </form>
      )}
      <ul className={styles.items}>
        {(facts.data ?? []).map((f) => (
          <li key={f.id} className={styles.item}>
            <div className={styles.itemHead}>
              {editing?.id === f.id ? (
                <input className={styles.inline} value={editing.object} autoFocus aria-label="New value"
                  onChange={(e) => setEditing({ id: f.id, object: e.target.value })}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setEditing(null);
                    if (e.key === "Enter") void act(() => patchFact(backendUrl, auth, projectId, f.id, { object: editing.object })).then((ok) => ok && setEditing(null));
                  }} />
              ) : (
                <span className={`${styles.fact} ${f.invalid_at ? styles.struck : ""}`}>{factLine(f)}</span>
              )}
              <span className={`${styles.status} ${styles[`status_${f.review_status ?? "pending"}`] ?? ""}`}>{STATUS_WORDS[f.review_status ?? "pending"] ?? f.review_status}</span>
              <button type="button" className={styles.iconBtn} title="History" aria-label={`History of ${factLine(f)}`}
                onClick={() => void getFactHistory(backendUrl, auth, projectId, f.id).then(
                  (versions) => setHistory({ id: f.id, versions }), (err) => setError(errorMessage(err, "No history.")))}>
                <History style={{ width: 13, height: 13 }} />
              </button>
            </div>
            <div className={styles.itemMeta}>
              {[f.written_by && `Added by ${personName(f.written_by, currentUser)}`, f.reviewed_by && `reviewed by ${personName(f.reviewed_by, currentUser)}`,
                f.review_note && `“${f.review_note}”`, f.invalid_at && "no longer used"].filter(Boolean).join(", ")}
            </div>
            {canWrite && !f.invalid_at && (
              <div className={styles.itemActions}>
                {(f.review_status ?? "pending") === "pending" && (
                  <input className={styles.inline} placeholder="Note for the review (optional)" value={notes[f.id] ?? ""} aria-label="Review note"
                    onChange={(e) => setNotes({ ...notes, [f.id]: e.target.value })} />
                )}
                {f.review_status !== "approved" && (
                  <button type="button" className={styles.btn} onClick={() => void act(() => reviewFact(backendUrl, auth, projectId, f.id, "approve", notes[f.id]))}>
                    <Check style={{ width: 12, height: 12 }} /> Approve
                  </button>
                )}
                {f.review_status !== "rejected" && (
                  <button type="button" className={styles.btn} onClick={() => void act(() => reviewFact(backendUrl, auth, projectId, f.id, "reject", notes[f.id]))}>
                    <X style={{ width: 12, height: 12 }} /> Reject
                  </button>
                )}
                <button type="button" className={styles.btn} onClick={() => setEditing({ id: f.id, object: String(f.object ?? "") })}>Edit</button>
                <button type="button" className={styles.btn} onClick={() => void act(() => patchFact(backendUrl, auth, projectId, f.id, { invalidate: true, reason: notes[f.id] || undefined }))}>
                  Stop using
                </button>
                <button type="button" className={`${styles.btn} ${styles.danger}`} aria-label="Delete fact"
                  onClick={async () => (await askConfirm({ title: "Delete this fact and its review?", detail: "“Stop using” keeps it in the history.", confirmLabel: "Delete fact" })) && void act(() => deleteFact(backendUrl, auth, projectId, f.id))}>
                  <Trash2 style={{ width: 12, height: 12 }} />
                </button>
              </div>
            )}
          </li>
        ))}
        {facts.data && !facts.data.length && <li className={styles.notice}>
          {filter !== "all" ? `No fact here is marked “${STATUS_WORDS[filter]}”.` : applied ? `Nothing in this project's memory matches “${applied}”.` : "Nothing remembered yet. Facts from this project's chats appear here for your review, and you can add your own."}
        </li>}
      </ul>
      {history && (
        <SidePanel id="fact-history" title="Fact history" initial={400} onClose={() => setHistory(null)}>
          <p className={panelStyles.lead}>Every version of this fact, oldest first.</p>
          <ol className={panelStyles.versions}>
            {history.versions.map((v) => (
              <li key={v.id} data-past={v.invalid_at ? true : undefined}>
                <p className={panelStyles.name}>{factLine(v)}</p>
                <p className={panelStyles.meta}>
                  {[v.invalid_at ? "No longer used" : "In use", v.recorded_at ? `recorded ${timeWords(new Date(String(v.recorded_at)))}` : ""].filter(Boolean).join(", ")}
                </p>
                {v.invalidation_reason ? <p className={panelStyles.meta}>Reason: {v.invalidation_reason}</p> : null}
              </li>
            ))}
          </ol>
        </SidePanel>
      )}
    </div>
  );
}
