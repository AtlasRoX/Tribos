"use client";

// The alerts of lib/alerts.ts, in the corner of the window. Their time stops while the pointer or the focus is on them.

import React, { useEffect, useState, useSyncExternalStore } from "react";
import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { alertDuration, currentAlerts, dismissAlert, subscribeAlerts, type AlertItem, type AlertTone } from "@/lib/alerts";
import { DOWNLOAD_EVENT, reportDownload, type DownloadResult } from "@/lib/saveFile";
import styles from "./Alerts.module.css";

const ICONS: Record<AlertTone, typeof Info> = { success: CheckCircle2, error: AlertCircle, info: Info };
const NONE: readonly AlertItem[] = [];

function AlertCard({ alert, paused }: { alert: AlertItem; paused: boolean }) {
  const duration = alertDuration(alert);
  useEffect(() => {
    if (paused || duration === null) return;
    const timer = window.setTimeout(() => dismissAlert(alert.id), duration);
    return () => window.clearTimeout(timer);
  }, [alert.id, duration, paused]);

  const Icon = ICONS[alert.tone];
  const { action } = alert;
  return (
    <div className={styles.alert} data-tone={alert.tone} role={alert.tone === "error" ? "alert" : undefined}>
      <Icon className={styles.icon} aria-hidden="true" />
      <div className={styles.text}>
        <p className={styles.title}>{alert.title}</p>
        {alert.detail && <p className={styles.detail}>{alert.detail}</p>}
        {action && (
          <button
            type="button"
            className={styles.action}
            onClick={() => {
              dismissAlert(alert.id);
              action.run();
            }}
          >
            {action.label}
          </button>
        )}
      </div>
      <button type="button" className={styles.close} onClick={() => dismissAlert(alert.id)} aria-label="Close this message" title="Close">
        <X aria-hidden="true" />
      </button>
    </div>
  );
}

export function Alerts() {
  const alerts = useSyncExternalStore(subscribeAlerts, currentAlerts, () => NONE);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    const onDownload = (e: Event) => reportDownload((e as CustomEvent<DownloadResult>).detail);
    window.addEventListener(DOWNLOAD_EVENT, onDownload);
    return () => window.removeEventListener(DOWNLOAD_EVENT, onDownload);
  }, []);

  // A closed alert takes the focus, and the last one the pointer, with it: no event says so.
  const [count, setCount] = useState(alerts.length);
  if (count !== alerts.length) {
    setCount(alerts.length);
    if (alerts.length < count) setFocused(false);
    if (!alerts.length) setHovered(false);
  }

  // Always in the page: a screen reader only reads what is added to a live region it already knows.
  return (
    <section
      className={styles.alerts}
      aria-label="Messages"
      aria-live="polite"
      onPointerEnter={() => setHovered(true)}
      onPointerLeave={() => setHovered(false)}
      onFocus={() => setFocused(true)}
      onBlur={() => setFocused(false)}
    >
      {alerts.map((alert) => <AlertCard key={alert.id} alert={alert} paused={hovered || focused} />)}
    </section>
  );
}
