"use client";

// Minimize, maximize and close for the Windows app, whose window has no title bar of its own. They stay above every
// panel and dialog. While they are shown, <html data-window-controls> makes the panels docked at the top right leave
// room for them (--window-controls and --window-bar in globals.css). Elements with data-tauri-drag-region move the window.

import React, { useEffect, useState } from "react";
import { askConfirm } from "@/lib/confirm";
import { isDesktop, setDesktopAnswering, windowAction, windowIsMaximized } from "@/lib/desktop";
import styles from "./WindowControls.module.css";

const icon = { width: 10, height: 10, viewBox: "0 0 10 10", fill: "none", stroke: "currentColor", "aria-hidden": true } as const;

const isAnswering = () => document.documentElement.hasAttribute("data-answering");
const tellShell = (answering: boolean) => setDesktopAnswering(answering).catch(() => {});
let asking = false;

async function closeWindow() {
  if (asking) return;
  if (isAnswering()) {
    asking = true;
    const agreed = await askConfirm({
      title: "Close Tribos now?", detail: "An answer is still being written. It stops and is not saved.", confirmLabel: "Close Tribos",
    });
    asking = false;
    await tellShell(!agreed && isAnswering());
    if (!agreed) return;
  }
  await windowAction("close").catch(() => {});
}

export function WindowControls() {
  // Decided after mount: the prerendered page does not know where it runs.
  const [shown, setShown] = useState(false);
  const [maximized, setMaximized] = useState(false);

  useEffect(() => {
    if (!isDesktop()) return;
    setShown(true);
    document.documentElement.setAttribute("data-window-controls", "");
    const update = () => void windowIsMaximized().then(setMaximized, () => {});
    update();
    window.addEventListener("resize", update);
    // Alt+F4 and the taskbar reach the shell, not this page. The shell has to know when to ask.
    const report = () => void tellShell(isAnswering());
    const observer = new MutationObserver(report);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-answering"] });
    report();
    const asked = () => void closeWindow();
    window.addEventListener("tribos-close-asked", asked);
    return () => {
      observer.disconnect();
      window.removeEventListener("tribos-close-asked", asked);
      window.removeEventListener("resize", update);
      document.documentElement.removeAttribute("data-window-controls");
    };
  }, []);

  if (!shown) return null;
  const act = (action: Parameters<typeof windowAction>[0]) => () => void windowAction(action).catch(() => {});
  // Like the system's own buttons, they are not in the tab order: Alt+F4 and Win+arrow keys do the same.
  return (
    <div className={styles.controls} role="group" aria-label="Window">
      <button type="button" tabIndex={-1} className={styles.button} onClick={act("minimize")} aria-label="Minimize" title="Minimize">
        <svg {...icon}><path d="M0 5.5h10" /></svg>
      </button>
      <button type="button" tabIndex={-1} className={styles.button} onClick={act("toggle_maximize")}
        aria-label={maximized ? "Restore" : "Maximize"} title={maximized ? "Restore" : "Maximize"}>
        {maximized
          ? <svg {...icon}><rect x="0.5" y="2.5" width="7" height="7" rx="1" /><path d="M2.5 2.5v-1a1 1 0 0 1 1-1h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1h-1" /></svg>
          : <svg {...icon}><rect x="0.5" y="0.5" width="9" height="9" rx="1" /></svg>}
      </button>
      <button type="button" tabIndex={-1} className={`${styles.button} ${styles.close}`} onClick={() => void closeWindow()} aria-label="Close" title="Close">
        <svg {...icon}><path d="M0.5 0.5l9 9M9.5 0.5l-9 9" /></svg>
      </button>
    </div>
  );
}
