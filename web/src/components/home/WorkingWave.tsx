import styles from "./Home.module.css";

/** The string's fundamental as a small standing wave: something is being worked out. */
export function WorkingWave() {
  return (
    <svg className={styles.working} viewBox="0 0 22 12" width="22" height="12" aria-hidden="true">
      <path d="M1 6 Q6 -3 11 6 T21 6" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
