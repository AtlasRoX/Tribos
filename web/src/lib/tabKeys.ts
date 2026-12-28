import type React from "react";

/** The index a key moves to in a row of `count` tabs, or null for any other key. */
export function nextTab(key: string, index: number, count: number): number | null {
  if (count < 1) return null;
  if (key === "ArrowRight") return (index + 1) % count;
  if (key === "ArrowLeft") return (index - 1 + count) % count;
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}

/** onKeyDown of a role="tablist": the arrow keys, Home and End choose a tab, as the WAI-ARIA pattern says. */
export function onTabListKeyDown(e: React.KeyboardEvent<HTMLElement>): void {
  const tabs = [...e.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')];
  const next = nextTab(e.key, tabs.indexOf(document.activeElement as HTMLElement), tabs.length);
  if (next === null || !tabs.includes(document.activeElement as HTMLElement)) return;
  e.preventDefault();
  tabs[next].focus();
  tabs[next].click();
}
