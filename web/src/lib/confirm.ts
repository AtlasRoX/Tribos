// A question before something is deleted. components/ConfirmDialog.tsx shows it; askConfirm resolves with the answer.
// The browser's own confirm() stops the whole page, answers that are still arriving included.

export interface ConfirmQuestion {
  title: string;
  detail?: string;
  /** The word on the button that does it. */
  confirmLabel: string;
}

interface Pending extends ConfirmQuestion {
  answer: (yes: boolean) => void;
}

let pending: Pending | null = null;
const listeners = new Set<() => void>();

function set(next: Pending | null): void {
  pending = next;
  listeners.forEach((listener) => listener());
}

/** True when the user agreed. A second question answers the first one with no. */
export function askConfirm(question: ConfirmQuestion): Promise<boolean> {
  pending?.answer(false);
  return new Promise((resolve) => {
    set({
      ...question,
      answer: (yes) => {
        set(null);
        resolve(yes);
      },
    });
  });
}

export const currentConfirm = (): Pending | null => pending;

export function subscribeConfirm(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
