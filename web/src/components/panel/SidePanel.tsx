"use client";

// The one right-hand panel: background jobs, datasets, the approach guide and a fact's history all open in it, so they
// share a header, a width handle, the way they open and the ways to close (the button, Escape, a click beside it).
// The code panel is docked beside the chat instead of over it, and uses the same header styles (panelStyles).

import React, { useId, useRef } from "react";
import { createPortal } from "react-dom";
import { PanelRightClose } from "lucide-react";
import { useFocusTrap } from "@/components/ProvenanceForm";
import { ResizeHandle } from "@/components/ResizeHandle";
import { usePanelWidth } from "@/hooks/usePanelWidth";
import styles from "./SidePanel.module.css";

export { styles as panelStyles };

export function SidePanel({
  id,
  title,
  actions,
  initial = 440,
  paused = false,
  onClose,
  children,
}: {
  /** Remembers this panel's width. */
  id: string;
  title: string;
  /** Icon buttons shown before the close button. */
  actions?: React.ReactNode;
  initial?: number;
  /** True while a dialog opened from the panel is in front: Escape and Tab then belong to that dialog. */
  paused?: boolean;
  onClose: () => void;
  children: React.ReactNode;
}) {
  const width = usePanelWidth(id, { initial, min: 340, max: 900 });
  const ref = useRef<HTMLElement>(null);
  const titleId = useId();
  useFocusTrap(ref, !paused, onClose);
  // In the page's body: inside the top row a drag in the panel would move the Windows app's window.
  return createPortal(
    <>
      <div className={styles.scrim} onMouseDown={onClose} aria-hidden="true" />
      <aside ref={ref} className={styles.panel} role="dialog" aria-modal="true" aria-labelledby={titleId} style={{ width: width.width }}>
        <ResizeHandle edge="left" panel={width} label={`${title}: panel width`} />
        <header className={styles.head}>
          <h2 id={titleId} className={styles.title}>{title}</h2>
          {actions}
          <button type="button" className="icon-btn" data-autofocus onClick={onClose} aria-label={`Close ${title.toLowerCase()}`} title="Close panel (Esc)">
            <PanelRightClose style={{ width: 17, height: 17 }} aria-hidden="true" />
          </button>
        </header>
        <div className={styles.body}>{children}</div>
      </aside>
    </>,
    document.body,
  );
}

/** What an empty panel says: what would be here, and how to get it here. */
export function PanelEmpty({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className={styles.empty}>
      <p className={styles.emptyTitle}>{title}</p>
      <p className={styles.emptyText}>{children}</p>
    </div>
  );
}

export function PanelError({ children, onRetry }: { children: React.ReactNode; onRetry?: () => void }) {
  return (
    <div className={styles.error} role="alert">
      <span>{children}</span>
      {onRetry && <button type="button" className={styles.small} onClick={onRetry}>Try again</button>}
    </div>
  );
}
