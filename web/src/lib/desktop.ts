// The bridge to the Windows app (desktop/src-tauri). In a browser every function here reports "not the desktop app".
//
// The shell starts the Python engine on a free loopback port with a fresh access token, so both change on every
// launch. Saved history must not: it is filed under DESKTOP_HISTORY_KEY instead of the address and token.

export const DESKTOP_HISTORY_KEY = "tribos-desktop://local";

export interface DesktopBackend {
  url: string;
  token: string;
}

export interface DesktopKey {
  name: string;
  label: string;
  purpose: string;
  saved: boolean;
}

type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>;

function invoker(): Invoke | null {
  if (typeof window === "undefined") return null;
  const tauri = (window as unknown as { __TAURI__?: { core?: { invoke?: Invoke } } }).__TAURI__;
  return tauri?.core?.invoke ?? null;
}

export function isDesktop(): boolean {
  return invoker() !== null;
}

function call<T>(command: string, args?: Record<string, unknown>): Promise<T> {
  const invoke = invoker();
  if (!invoke) return Promise.reject(new Error("Only available in the Tribos desktop app"));
  // A failed Rust command rejects with its message as a plain string.
  return invoke<T>(command, args).catch((err: unknown) => {
    throw err instanceof Error ? err : new Error(String(err));
  });
}

/** The engine's address, as soon as it listens (well before it has finished loading: early requests just wait). */
export const desktopBackend = () => call<DesktopBackend>("backend_info");
/** The shell stopped waiting (Backend::endpoint in backend.rs), but the engine is not broken: it may still announce itself. */
export const engineIsSlow = (err: unknown): boolean => err instanceof Error && /did not start in time/.test(err.message);
export const restartDesktopBackend = () => call<void>("restart_backend");
export const listDesktopKeys = () => call<DesktopKey[]>("list_keys");
/** Saves a key in the Windows Credential Manager and hands it to the running engine; "" deletes it. */
export const setDesktopKey = (name: string, value: string) => call<void>("set_key", { name, value });
export const openDesktopDataFolder = () => call<void>("open_data_folder");
/** Shows a file that was downloaded since the app started in its folder; `id` comes from the shell (lib/saveFile.ts). */
export const showDownload = (id: number) => call<void>("show_download", { id });

/** The window has no title bar of its own: components/WindowControls.tsx draws the buttons. */
export const windowAction = (action: "minimize" | "toggle_maximize" | "close") => call<void>(`plugin:window|${action}`);
/** While an answer is written or a job runs, the shell has the page ask (event "tribos-close-asked") before Alt+F4 closes. */
export const setDesktopAnswering = (answering: boolean) => call<void>("set_answering", { answering });
export const windowIsMaximized = () => call<boolean>("plugin:window|is_maximized");
