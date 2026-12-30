"use client";

// The question of lib/confirm.ts as a native modal dialog: the page behind it is inert, Escape answers no, and the focus
// starts on Cancel and goes back to where it was.

import React, { useEffect, useRef, useSyncExternalStore } from "react";
import { currentConfirm, subscribeConfirm } from "@/lib/confirm";
import styles from "./ConfirmDialog.module.css";

export function ConfirmDialog() {
  const question = useSyncExternalStore(subscribeConfirm, currentConfirm, () => null);
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!question || !dialog) return;
    const before = document.activeElement as HTMLElement | null;
    if (!dialog.open) dialog.showModal();
    return () => {
      dialog.close();
      before?.focus?.();
    };
  }, [question]);

  if (!question) return null;
  return (
    <dialog
      ref={ref}
      className={styles.dialog}
      role="alertdialog"
      aria-labelledby="confirm-title"
      aria-describedby={question.detail ? "confirm-detail" : undefined}
      onCancel={(e) => {
        e.preventDefault();
        question.answer(false);
      }}
      // Closed by something else than its buttons: that is a no. After an answer, or when the next question has already
      // opened the dialog again, there is nothing left to answer here.
      onClose={() => {
        if (currentConfirm() === question && !ref.current?.open) question.answer(false);
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) question.answer(false); // the backdrop
      }}
    >
      <div className={styles.body}>
        <h2 id="confirm-title" className={styles.title}>{question.title}</h2>
        {question.detail && <p id="confirm-detail" className={styles.detail}>{question.detail}</p>}
        <div className={styles.actions}>
          <button type="button" className={styles.cancel} autoFocus onClick={() => question.answer(false)}>Cancel</button>
          <button type="button" className={styles.confirm} onClick={() => question.answer(true)}>{question.confirmLabel}</button>
        </div>
      </div>
    </dialog>
  );
}
