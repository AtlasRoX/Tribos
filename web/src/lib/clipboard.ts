import { pushAlert } from "./alerts.ts";

/** Says that the clipboard refused the copy. A copy that worked is shown by the button that made it. */
export function copyFailed(): void {
  pushAlert({ tone: "error", title: "Nothing was copied", detail: "The clipboard is not available. Select the text and press Ctrl+C." });
}

/** Copies text; false, with an alert, when the browser refuses. */
export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    copyFailed();
    return false;
  }
}
