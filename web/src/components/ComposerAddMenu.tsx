"use client";

import { useEffect, useRef, useState, type ChangeEvent, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react";
import { Clock, FileUp, ImagePlus, Library, Plus } from "lucide-react";
import type { DatasetLimits, MessageAttachment } from "@/types/datasets";
import { DatasetLibrary } from "@/components/DatasetLibrary";
import { ProvenanceForm } from "@/components/ProvenanceForm";
import {
  DEFAULT_DATASET_LIMITS,
  acceptAttr,
  extensionList,
  fetchDatasetLimits,
  kindForFile,
  precheckFile,
  toAttachment,
  uploadDataset,
  type AuthHeaders,
} from "@/services/datasetService";
import styles from "./Datasets.module.css";

export interface ComposerAddMenuProps {
  attached: MessageAttachment[];
  onAttach: (a: MessageAttachment) => void;
  /** A library delete or provenance edit of a dataset; attached chips are dropped or refreshed. */
  onDeleted?: (id: string) => void;
  onUpdated?: (a: MessageAttachment) => void;
  backendUrl: string;
  authHeaders: (extra?: Record<string, string>) => Record<string, string>;
  /** No files now: an answer is being written. */
  filesDisabled?: boolean;
  onPickImages: () => void;
  imagesDisabled?: boolean;
  /** The next question runs as a background job. */
  background: boolean;
  onBackground: (on: boolean) => void;
  /** A data file dropped on the page: taken as if it had been picked here. */
  dropped?: File | null;
  onDroppedTaken?: () => void;
  /** Lets the page open this file picker (the "no file attached" notice). */
  pickerRef?: RefObject<(() => void) | null>;
}

const MAX_ATTACHED = 5;

/** The "+" of the composer: everything a question can be given besides its words, and how it is run. */
export function ComposerAddMenu({
  attached,
  onAttach,
  onDeleted,
  onUpdated,
  backendUrl,
  authHeaders,
  filesDisabled,
  onPickImages,
  imagesDisabled,
  background,
  onBackground,
  dropped,
  onDroppedTaken,
  pickerRef,
}: ComposerAddMenuProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // A PDF uploading without the provenance form: "Uploading notes.pdf… 40%".
  const [uploading, setUploading] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const full = attached.length >= MAX_ATTACHED;
  const headers: AuthHeaders = (extra) => authHeaders(extra);
  // The server's accepted extensions and size caps; the built-in defaults until (or unless) it answers.
  const [limits, setLimits] = useState<DatasetLimits>(DEFAULT_DATASET_LIMITS);
  const headersRef = useRef(authHeaders);
  useEffect(() => {
    headersRef.current = authHeaders;
  });
  useEffect(() => {
    const controller = new AbortController();
    void fetchDatasetLimits(backendUrl, (extra) => headersRef.current(extra), controller.signal).then((l) => {
      if (!controller.signal.aborted) setLimits(l);
    });
    return () => controller.abort();
  }, [backendUrl]);

  useEffect(() => {
    if (!menuOpen && !notice) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
        setNotice(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMenuOpen(false);
        setNotice(null);
        if (menuRef.current) triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen, notice]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(t);
  }, [notice]);

  // The first item that can be used takes the focus; on the start page the menu may reach below the window.
  useEffect(() => {
    if (!menuOpen) return;
    menuRef.current?.scrollIntoView({ block: "nearest" });
    menuRef.current?.querySelector<HTMLButtonElement>("button:not(:disabled)")?.focus();
  }, [menuOpen]);

  const choose = (action: () => void) => () => {
    setMenuOpen(false);
    action();
  };

  // Arrow keys move between the enabled menu items (WAI-ARIA menu pattern).
  const moveFocus = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "Home" && e.key !== "End") return;
    const items = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role^="menuitem"]:not(:disabled)'));
    if (!items.length) return;
    e.preventDefault();
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next =
      e.key === "Home" ? 0 : e.key === "End" ? items.length - 1 : (at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items[next].focus();
  };

  const pickFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) takeFile(file);
  };

  const takeFile = (file: File) => {
    if (full) {
      setNotice(`${file.name}: a question takes at most ${MAX_ATTACHED} files`);
      return;
    }
    const problem = precheckFile(file, limits);
    if (problem) {
      setNotice(`${file.name}: ${problem}`);
      return;
    }
    // A PDF is a document to read (the paper reader takes up to 40 pages), not measured data: it needs no provenance
    // form. It is recorded as literature, without the no-personal-data attestation (nobody confirmed it); the library
    // can add provenance later. Data files still open the form, where provenance matters.
    if (kindForFile(file.name, limits) === "paper") {
      setUploading(`Uploading ${file.name}…`);
      const handle = uploadDataset(backendUrl, headers, file,
        { source: "literature", domain: null, description: null, attests_no_direct_identifiers: false },
        (f) => setUploading(f < 1 ? `Uploading ${file.name}… ${Math.round(f * 100)}%` : `Reading ${file.name}…`));
      handle.promise
        .then((record) => onAttach(toAttachment(record)))
        .catch((err: unknown) => setNotice(`${file.name}: ${err instanceof Error ? err.message : "the upload failed"}`))
        .finally(() => setUploading(null));
      return;
    }
    setPendingFile(file);
  };

  const takeFileRef = useRef(takeFile);
  useEffect(() => {
    takeFileRef.current = takeFile;
    if (pickerRef) pickerRef.current = () => inputRef.current?.click();
  });
  // Of several dropped files the next one waits until the form or the upload of the one before it is done.
  useEffect(() => {
    if (!dropped || pendingFile || uploading) return;
    takeFileRef.current(dropped);
    onDroppedTaken?.();
  }, [dropped, onDroppedTaken, pendingFile, uploading]);

  return (
    <div className={styles.attach} ref={rootRef}>
      <button
        ref={triggerRef}
        type="button"
        className="composer-pill"
        onClick={() => {
          setNotice(null);
          setMenuOpen((o) => !o);
        }}
        aria-haspopup="menu"
        aria-expanded={menuOpen}
        aria-label="Add to your question"
        title="Add an image or a file, or run in the background"
      >
        <Plus className={styles.plus} aria-hidden="true" />
      </button>

      {menuOpen && (
        <div ref={menuRef} className={styles.menu} role="menu" aria-label="Add to your question" onKeyDown={moveFocus}>
          <button type="button" role="menuitem" className={styles.menuItem} disabled={imagesDisabled} onClick={choose(onPickImages)}>
            <ImagePlus aria-hidden="true" />
            <span className={styles.menuText}>
              Image of the question
              <span className={styles.menuHint}>You check what was read before it is sent</span>
            </span>
          </button>
          <button type="button" role="menuitem" className={styles.menuItem} disabled={filesDisabled || full} title={extensionList(limits)}
            onClick={choose(() => inputRef.current?.click())}>
            <FileUp aria-hidden="true" />
            <span className={styles.menuText}>
              File
              <span className={styles.menuHint}>{full ? `Up to ${MAX_ATTACHED} files per question` : "A paper, measured data or a model"}</span>
            </span>
          </button>
          <button type="button" role="menuitem" className={styles.menuItem} disabled={filesDisabled} onClick={choose(() => setLibraryOpen(true))}>
            <Library aria-hidden="true" />
            <span className={styles.menuText}>
              From your library
              <span className={styles.menuHint}>Files you added before</span>
            </span>
          </button>
          <div className={styles.menuLine} role="separator" />
          <button type="button" role="menuitemcheckbox" aria-checked={background} className={styles.menuItem}
            onClick={choose(() => onBackground(!background))}>
            <Clock aria-hidden="true" />
            <span className={styles.menuText}>
              Run in the background
              <span className={styles.menuHint}>The answer waits for you in Jobs</span>
            </span>
            <span className={styles.menuSwitch} aria-hidden="true" />
          </button>
        </div>
      )}

      {uploading && !menuOpen && (
        <div className={styles.notice} role="status">
          {uploading}
        </div>
      )}
      {notice && !menuOpen && !uploading && (
        <div className={styles.notice} role="alert">
          {notice}
        </div>
      )}

      <input ref={inputRef} type="file" accept={acceptAttr(limits)} className={styles.hiddenInput} onChange={pickFile} tabIndex={-1} aria-hidden="true" />

      {pendingFile && (
        <ProvenanceForm
          mode="upload"
          file={pendingFile}
          limits={limits}
          backendUrl={backendUrl}
          authHeaders={headers}
          onClose={() => setPendingFile(null)}
          onSaved={(record) => {
            setPendingFile(null);
            onAttach(toAttachment(record));
          }}
        />
      )}

      {libraryOpen && (
        <DatasetLibrary
          backendUrl={backendUrl}
          authHeaders={headers}
          attachedIds={attached.map((a) => a.id)}
          attachDisabled={full}
          limits={limits}
          onAttach={(record) => onAttach(toAttachment(record))}
          onDeleted={onDeleted}
          onUpdated={onUpdated ? (record) => onUpdated(toAttachment(record)) : undefined}
          onClose={() => setLibraryOpen(false)}
        />
      )}
    </div>
  );
}
