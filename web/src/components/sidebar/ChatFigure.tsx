import { FIGURES, figurePath } from "@/lib/chatFigure";
import styles from "./Sidebar.module.css";

const PATHS = FIGURES.map((f) => figurePath(f));

/** A chat's own curve (lib/chatFigure.ts). While its answer is being written, the beam draws it again and again. */
export function ChatFigure({ figure, size, running }: { figure: number; size: number; running?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={size < 20 ? 1.9 : 1.6}
      strokeLinejoin="round" strokeLinecap="round" className={styles.figure} data-running={running || undefined} aria-hidden="true">
      <path d={PATHS[figure % PATHS.length]} pathLength={1} />
    </svg>
  );
}
