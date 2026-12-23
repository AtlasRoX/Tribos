"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Copy, Pencil, Trash2 } from "lucide-react";
import type { DatasetLimits, DatasetRecord, UploadKind } from "@/types/datasets";
import { KindIcon, ProvenanceForm } from "@/components/ProvenanceForm";
import { WorkingWave } from "@/components/home/WorkingWave";
import { PanelEmpty, PanelError, SidePanel, panelStyles } from "@/components/panel/SidePanel";
import { timeWords } from "@/lib/jobList";
import {
  DEFAULT_DATASET_LIMITS,
  KIND_NAMES,
  deleteDataset,
  dimsOf,
  formatBytes,
  isAnalysable,
  listDatasets,
  sourceLabel,
  type AuthHeaders,
} from "@/services/datasetService";

export interface DatasetLibraryProps {
  backendUrl: string;
  authHeaders: AuthHeaders;
  attachedIds: string[];
  attachDisabled?: boolean;
  onAttach: (record: DatasetRecord) => void;
  /** Lets the composer drop a deleted dataset or refresh an edited one it has attached. */
  onDeleted?: (id: string) => void;
  onUpdated?: (record: DatasetRecord) => void;
  onClose: () => void;
  /** Accepted extensions and size caps (GET /api/datasets/limits), for the empty-library hint. */
  limits?: DatasetLimits;
}

const KIND_SHORT: Record<string, string> = { table: "Table", hdf5: "HDF5", mat: "MATLAB", paper: "Paper", legacy: "Older upload" };

/** "CSV, TSV and XLSX tables (up to 100 MB), …" from the server's limits. */
function acceptedSummary(limits: DatasetLimits): string {
  const byKind = new Map<UploadKind, string[]>();
  for (const [ext, kind] of Object.entries(limits.extensions)) byKind.set(kind, [...(byKind.get(kind) || []), ext]);
  return Array.from(byKind, ([kind, exts]) => `${KIND_NAMES[kind]} (${exts.join(", ")}, up to ${Math.round(limits.max_bytes[kind] / 1048576)} MB)`).join("; ");
}

/** Drawer listing the user's uploads with attach, provenance edit and delete. */
export function DatasetLibrary({
  backendUrl,
  authHeaders,
  attachedIds,
  attachDisabled,
  onAttach,
  onDeleted,
  onUpdated,
  onClose,
  limits = DEFAULT_DATASET_LIMITS,
}: DatasetLibraryProps) {
  const [records, setRecords] = useState<DatasetRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<DatasetRecord | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  const headersRef = useRef(authHeaders);
  useEffect(() => {
    headersRef.current = authHeaders;
  });

  const load = useCallback(async () => {
    setError(null);
    try {
      setRecords(await listDatasets(backendUrl, (extra) => headersRef.current(extra)));
    } catch (e) {
      setRecords([]);
      setError(e instanceof Error ? e.message : "Could not load your datasets.");
    }
  }, [backendUrl]);

  useEffect(() => {
    void load();
  }, [load]);

  const copy = async (sha: string) => {
    try {
      await navigator.clipboard.writeText(sha);
      setCopied(sha);
      setTimeout(() => setCopied((c) => (c === sha ? null : c)), 1500);
    } catch {
      // clipboard unavailable
    }
  };

  const remove = async (id: string) => {
    setDeleting(id);
    setError(null);
    try {
      await deleteDataset(backendUrl, authHeaders, id);
      setRecords((rs) => (rs || []).filter((r) => r.id !== id));
      onDeleted?.(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed.");
    } finally {
      setDeleting(null);
      setConfirming(null);
    }
  };

  const row = (r: DatasetRecord) => {
    const attached = attachedIds.includes(r.id);
    const analysable = isAnalysable(r);
    const warnings = [...(r.validation?.warnings || []), ...(analysable ? [] : [r.unsupported_reason || "Tribos no longer analyses this kind of file. Delete it to free the space."])];
    const source = r.provenance?.source ? sourceLabel(r.provenance.source) : "";
    const busy = deleting === r.id;
    return (
      <li key={r.id} className={panelStyles.row}>
        <span className={panelStyles.mark} aria-hidden="true"><KindIcon kind={r.kind} size={16} /></span>
        <div className={panelStyles.main}>
          <p className={panelStyles.name} title={r.display_name}>{r.display_name}</p>
          <p className={panelStyles.meta}>
            {[KIND_SHORT[r.kind] ?? r.legacy_kind ?? r.kind, dimsOf(r), formatBytes(r.size_bytes)].filter(Boolean).join(", ")}
          </p>
          <p className={panelStyles.meta}>
            {[`Added ${timeWords(new Date(r.uploaded_at))}`, source].filter(Boolean).join(", ")}
          </p>
          {warnings.map((w) => <p key={w} className={panelStyles.warning}>{w}</p>)}
          {confirming === r.id && (
            <div className={panelStyles.confirm}>
              <span>Delete this file from Tribos?</span>
              <button type="button" className={`${panelStyles.small} ${panelStyles.danger}`} onClick={() => remove(r.id)} disabled={busy}>
                {busy ? "Deleting…" : "Delete"}
              </button>
              <button type="button" className={panelStyles.small} onClick={() => setConfirming(null)}>Keep</button>
            </div>
          )}
        </div>
        {confirming !== r.id && (
          <div className={panelStyles.actions}>
            <button type="button" className="icon-btn" onClick={() => copy(r.sha256)} aria-label={`Copy the SHA-256 checksum of ${r.display_name}`}
              title={copied === r.sha256 ? "Copied" : `Copy checksum (SHA-256 ${r.sha256.slice(0, 12)}…)`}>
              {copied === r.sha256 ? <Check style={{ width: 15, height: 15 }} /> : <Copy style={{ width: 15, height: 15 }} />}
            </button>
            <button type="button" className="icon-btn" onClick={() => setEditing(r)} aria-label={`Edit the source of ${r.display_name}`} title="Edit source">
              <Pencil style={{ width: 15, height: 15 }} />
            </button>
            <button type="button" className="icon-btn" onClick={() => setConfirming(r.id)} aria-label={`Delete ${r.display_name}`} title="Delete">
              <Trash2 style={{ width: 15, height: 15 }} />
            </button>
            {attached ? (
              <span className={panelStyles.done}><Check style={{ width: 14, height: 14 }} aria-hidden="true" /> Attached</span>
            ) : (
              <button type="button" className={panelStyles.small} style={{ marginLeft: 6 }} onClick={() => onAttach(r)} disabled={attachDisabled || !analysable}
                title={!analysable ? "This file cannot be analysed" : attachDisabled ? "A question can use up to 5 datasets" : `Attach ${r.display_name} to your question`}>
                Attach
              </button>
            )}
          </div>
        )}
      </li>
    );
  };

  return (
    <>
      <SidePanel id="datasets-drawer" title="Your datasets" initial={540} paused={editing !== null} onClose={onClose}>
        {error && <PanelError onRetry={() => void load()}>{error}</PanelError>}
        {records === null ? (
          <p className={panelStyles.loading} role="status"><WorkingWave /> Loading your datasets</p>
        ) : records.length > 0 ? (
          <>
            <p className={panelStyles.lead}>Only you can see these files. Attach one to ask a question about it.</p>
            <ul className={panelStyles.list}>{records.map(row)}</ul>
          </>
        ) : error ? null : (
          <PanelEmpty title="No datasets yet">
            Choose Attach under the question box to add a file. Tribos reads {acceptedSummary(limits)}.
          </PanelEmpty>
        )}
      </SidePanel>
      {editing && (
        <ProvenanceForm
          mode="edit"
          record={editing}
          limits={limits}
          backendUrl={backendUrl}
          authHeaders={authHeaders}
          onClose={() => setEditing(null)}
          onSaved={(updated) => {
            setRecords((rs) => (rs || []).map((r) => (r.id === updated.id ? updated : r)));
            onUpdated?.(updated);
            setEditing(null);
          }}
        />
      )}
    </>
  );
}
