"use client";

// What Tribos remembers between chats: search it, see its topics, and forget one chat or everything.

import React, { useState } from "react";
import { Search, X } from "lucide-react";
import { entitySummary, memorySentence, memoryTypeLabel, verificationStatusLabel } from "@/lib/memoryVault";
import type { MemoryEntity, MemorySearchResult, MemoryStats } from "@/types/api";
import styles from "./Memory.module.css";

export function MemoryDialog(props: {
  dialogRef: React.Ref<HTMLDivElement>;
  stats: MemoryStats | null;
  entities: MemoryEntity[];
  error: string | null;
  query: string;
  results: MemorySearchResult[];
  searching: boolean;
  onQuery: (q: string) => void;
  onSearch: (e: React.FormEvent) => void;
  onClearResults: () => void;
  onForgetChat: () => void;
  onForgetAll: () => void;
  onClose: () => void;
}) {
  const { stats, entities, error, query, results, searching, onClose } = props;
  const sentence = memorySentence(stats);
  // The words last searched for: a search that finds nothing has to say so.
  const [asked, setAsked] = useState("");
  return (
    <div ref={props.dialogRef} className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="memory-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`modal-dialog-container ${styles.dialog}`}>
        <header className={styles.head}>
          <div>
            <h2 id="memory-modal-title" className={styles.title}>Memory</h2>
            <p className={styles.sub}>{sentence || "Tribos remembers your questions and what it found, and uses it in later answers."}</p>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close memory">
            <X style={{ width: 17, height: 17 }} aria-hidden="true" />
          </button>
        </header>

        <div className={styles.body}>
          {error && <div className="memory-error" role="alert">{error}</div>}
          <form onSubmit={(e) => { setAsked(query.trim()); props.onSearch(e); }} className={styles.search} role="search">
            <label htmlFor="memory-search" className="sr-only">Search memory</label>
            <Search aria-hidden="true" />
            <input id="memory-search" type="text" className="field" placeholder="Search what Tribos remembers" value={query}
              onChange={(e) => { setAsked(""); props.onQuery(e.target.value); }} />
            <button type="submit" className="btn" disabled={searching || !query.trim()}>{searching ? "Searching…" : "Search"}</button>
          </form>

          {asked && !searching && !error && results.length === 0 && (
            <p className={styles.empty} role="status">Nothing remembered matches “{asked}”.</p>
          )}
          {results.length > 0 && (
            <section aria-label="Search results">
              <div className={styles.sectionHead}>
                <h3>{results.length} {results.length === 1 ? "match" : "matches"}</h3>
                <button type="button" className={styles.link} onClick={props.onClearResults}>Clear</button>
              </div>
              <ul className={styles.results}>
                {results.map((r, i) => (
                  <li key={r.node_id || i}>
                    <div className={styles.meta}>
                      <span>{memoryTypeLabel(r.memory_type)}</span>, {verificationStatusLabel(r.verification_status).text}
                    </div>
                    <div className={styles.content}>{r.content}</div>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section aria-label="Topics">
            <div className={styles.sectionHead}>
              <h3>Topics</h3>
            </div>
            {entities.length === 0 ? (
              !error && <p className={styles.empty}>Nothing yet. Topics appear here after your first few questions.</p>
            ) : (
              <ul className={styles.topics}>
                {entities.map((ent, i) => (
                  <li key={ent.entity || i}>
                    <span className={styles.topic}>{ent.entity}</span>
                    <span className={styles.topicNote}>{entitySummary(ent)}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>

        <footer className={styles.foot}>
          <button type="button" className="btn" onClick={props.onForgetChat}>Forget this chat</button>
          <button type="button" className="btn btn-danger" onClick={props.onForgetAll}>Forget everything</button>
        </footer>
      </div>
    </div>
  );
}
