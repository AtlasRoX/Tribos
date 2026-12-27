// Every download of the app goes through saveFile, so each one tells the user what became of it.

import { pushAlert } from "./alerts.ts";
import { isDesktop, showDownload } from "./desktop.ts";

/** Sent by the desktop shell (desktop/src-tauri/src/downloads.rs) when a download has ended. */
export const DOWNLOAD_EVENT = "tribos-download";

export interface DownloadResult {
  /** The shell's number for the file; showDownload(id) shows it in its folder. */
  id: number;
  name: string;
  folder: string;
  success: boolean;
}

export function saveFile(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoke after the click has been handled; some browsers read the URL asynchronously.
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  // A page is not told how a browser's download ends. The desktop shell knows, and reports it with DOWNLOAD_EVENT.
  if (!isDesktop()) pushAlert({ tone: "info", title: "Download started", detail: name });
}

export function reportDownload(result: DownloadResult): void {
  if (!result.success) {
    pushAlert({
      tone: "error",
      title: "The file was not saved",
      detail: `${result.name}: check the free space of the disk and the access to the folder ${result.folder}.`,
    });
    return;
  }
  pushAlert({
    tone: "success",
    title: `Saved to ${result.folder}`,
    detail: result.name,
    action: {
      label: "Show in folder",
      run: () =>
        void showDownload(result.id).catch(() =>
          pushAlert({ tone: "error", title: "The file is no longer there", detail: result.name }),
        ),
    },
  });
}
