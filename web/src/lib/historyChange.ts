// Changing where or how long chats are kept, with a question first when the change deletes chats now or at closing.

import type { ConfirmQuestion } from "./confirm";
import type { HistoryMode, HistoryPrefs, InvestigationItem, LocalStorageService } from "../services/localStorageService";

export type HistoryStore = Pick<LocalStorageService, "getHistoryPrefs" | "setHistoryPrefs" | "getInvestigations" | "expiredChats">;

/** How long each place lasts. */
const LASTS: Record<HistoryMode, number> = { device: 2, session: 1, off: 0 };

const chatCount = (n: number): string => `${n} ${n === 1 ? "chat" : "chats"}`;

/** Up to three titles, then how many more: "“A”, “B”, “C” and 4 more". */
export function chatNames(chats: Pick<InvestigationItem, "title">[]): string {
  const names = chats.slice(0, 3).map((c) => `“${c.title}”`);
  if (chats.length > 3) return `${names.join(", ")} and ${chats.length - 3} more`;
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names.join("");
}

/** The question a change needs, or null when it deletes nothing. */
export function historyQuestion(store: HistoryStore, next: Partial<HistoryPrefs>, desktop: boolean, openThreadId?: string): ConfirmQuestion | null {
  const before = store.getHistoryPrefs();
  if (next.mode !== undefined && LASTS[next.mode] < LASTS[before.mode]) {
    const chats = store.getInvestigations().filter((i) => i.messageCount > 0);
    if (!chats.length) return null;
    const closing = desktop ? "Tribos closes" : "this browser tab closes";
    const which = `${chatNames(chats)} ${chats.length === 1 ? "is" : "are"}`;
    const detail = `${which} deleted when ${closing}${next.mode === "off" ? " or the page is loaded again" : ""}, with pinned chats and chats in projects. This cannot be undone.`;
    return next.mode === "session"
      ? { title: `Keep ${chatCount(chats.length)} only until ${closing}?`, detail, confirmLabel: "Keep until closing" }
      : { title: `Stop keeping ${chatCount(chats.length)}?`, detail, confirmLabel: "Stop keeping chats" };
  }
  if (next.retentionDays !== undefined && next.retentionDays !== before.retentionDays) {
    const old = store.expiredChats(next.retentionDays);
    if (!old.length) return null;
    // The open chat stays on screen now, but the next start deletes it like the others.
    const open = old.find((i) => i.id === openThreadId);
    const chats = old.filter((i) => i !== open);
    const age = `had no new message for ${next.retentionDays === 1 ? "a day" : `${next.retentionDays} days`}`;
    const later = `the next time ${desktop ? "Tribos starts" : "this page is loaded"}, unless you write in it`;
    const stay = "Pinned chats and chats in projects stay. This cannot be undone.";
    if (open && !chats.length) {
      return {
        title: `Delete ${chatNames([open])} later?`,
        detail: `It is open now and ${age}. It is deleted ${later}. ${stay}`,
        confirmLabel: "Delete it later",
      };
    }
    return {
      title: `Delete ${chatCount(chats.length)} now?`,
      detail: `${chatNames(chats)} ${age}. ${open ? `${chatNames([open])}, which is open now, is deleted ${later}. ` : ""}${stay}`,
      confirmLabel: `Delete ${chatCount(old.length)}`,
    };
  }
  return null;
}

/** Makes the change when it deletes nothing or the user agreed; returns the preferences in force. */
export async function changeHistory(
  store: HistoryStore,
  next: Partial<HistoryPrefs>,
  ask: (question: ConfirmQuestion) => Promise<boolean>,
  desktop: boolean,
  openThreadId?: string
): Promise<HistoryPrefs> {
  const question = historyQuestion(store, next, desktop, openThreadId);
  if (question && !(await ask(question))) return store.getHistoryPrefs();
  return store.setHistoryPrefs(next, openThreadId);
}
