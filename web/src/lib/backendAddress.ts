// The address and the access token of the server: where they are kept, and what a typed address means.

export const AUTH_TOKEN_STORAGE_KEY = "tribos-auth-token";
export const BACKEND_URL_STORAGE_KEY = "tribos-backend-url";
export const ENGINE_STARTING = "The Tribos engine is still starting. After an update this can take a few minutes.";

/** The port of a backend URL, for the "start it with uvicorn --port N" hint (8000 when the URL names none). */
export function backendPort(url: string): string {
  try {
    const u = new URL(url);
    return u.port || (u.protocol === "https:" ? "443" : "80");
  } catch {
    return "8000";
  }
}

/** A backend base URL the user typed, normalized, or null when it is not an http(s) URL. */
export function parseBackendUrl(value: string): string | null {
  try {
    const url = new URL(value.trim());
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.origin + url.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}
