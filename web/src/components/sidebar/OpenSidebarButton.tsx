import { PanelLeft } from "lucide-react";
import styles from "./OpenSidebarButton.module.css";

/** The Tribos mark in the window's top left corner while the sidebar is folded away; it opens the sidebar, and shows so under the pointer. */
export function OpenSidebarButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" className={`icon-btn ${styles.button}`} onClick={onClick} aria-label={label} title={label}>
      <img src="/tribos/icon-192.png" alt="" className={`tribos-icon ${styles.mark}`} draggable={false} />
      <PanelLeft className={styles.open} aria-hidden="true" />
    </button>
  );
}
