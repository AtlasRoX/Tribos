// Short messages in the corner of the window: a file was saved, a copy failed, a background job ended.
// components/Alerts.tsx shows them. Anything can add one: pushAlert({ tone: "success", title: "Saved to Downloads" }).

export type AlertTone = "success" | "error" | "info";

export interface AlertInput {
  tone: AlertTone;
  title: string;
  detail?: string;
  action?: { label: string; run: () => void };
}

export interface AlertItem extends AlertInput {
  id: number;
}

/** More than this many at once would cover the page; the oldest ones leave first. */
export const MAX_ALERTS = 4;

let items: readonly AlertItem[] = [];
let nextId = 1;
const listeners = new Set<() => void>();

function set(next: readonly AlertItem[]): void {
  items = next;
  listeners.forEach((listener) => listener());
}

/** The same message again replaces the one on screen, so repeated clicks do not pile up. */
export function pushAlert(input: AlertInput): number {
  const id = nextId++;
  const rest = items.filter((a) => a.tone !== input.tone || a.title !== input.title || a.detail !== input.detail);
  set([...rest, { ...input, id }].slice(-MAX_ALERTS));
  return id;
}

export function dismissAlert(id: number): void {
  if (items.some((a) => a.id === id)) set(items.filter((a) => a.id !== id));
}

/** How long an alert stays, in milliseconds. An error stays until it is closed: it must not be missed. */
export function alertDuration(alert: AlertInput): number | null {
  if (alert.tone === "error") return null;
  return alert.action ? 10_000 : 5_000;
}

export const currentAlerts = (): readonly AlertItem[] => items;

export function subscribeAlerts(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
