"use client";

// Where the server is and how the page signs in: the address and token typed in Settings, or, in the Windows app, those of
// the engine that the shell started. Nothing is requested before `credentialsLoaded`.

import { useCallback, useEffect, useRef, useState } from "react";
import { AUTH_TOKEN_STORAGE_KEY, BACKEND_URL_STORAGE_KEY, ENGINE_STARTING, parseBackendUrl } from "@/lib/backendAddress";
import { desktopBackend, engineIsSlow, isDesktop, restartDesktopBackend } from "@/lib/desktop";
import { errorMessage } from "@/services/apiClient";

export function useBackendConnection() {
  // "" in the Windows app until the shell names the engine's port: apiFetch then sends nothing, rather than asking
  // whatever else listens on the default port. Every request that depends on the address repeats once it is known.
  const [backendUrl, setBackendUrl] = useState(() =>
    isDesktop() ? "" : process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
  );
  // The URL field edits a draft; requests use backendUrl only after the draft is committed and valid,
  // so a half-typed host never receives the bearer token.
  const [backendUrlDraft, setBackendUrlDraft] = useState(backendUrl);
  const [backendUrlError, setBackendUrlError] = useState<string | null>(null);
  const [authToken, setAuthToken] = useState("");
  const [authTokenDraft, setAuthTokenDraft] = useState("");
  // The token is kept for this browser session only, unless the user chose "Remember on this device".
  const [rememberAuthToken, setRememberAuthToken] = useState(false);
  // Saved history is only read once the stored token and backend URL are known (UI-007).
  const [credentialsLoaded, setCredentialsLoaded] = useState(false);

  // True in the Windows app; set after mount, so the prerendered page and the first client render agree.
  const [desktop, setDesktop] = useState(false);
  const [engineProblem, setEngineProblem] = useState<string | null>(null);
  const connectRef = useRef(0);
  /** Windows app: takes the engine's address and token from the shell. They change whenever the engine starts. */
  const connectDesktop = useCallback(async () => {
    const call = ++connectRef.current; // a restart asks again: only the newest call reports
    for (;;) {
      try {
        const { url, token } = await desktopBackend();
        if (connectRef.current !== call) return;
        setEngineProblem(null);
        setBackendUrl(url);
        setBackendUrlDraft(url);
        setAuthToken(token);
        setAuthTokenDraft(token);
        return;
      } catch (err) {
        if (connectRef.current !== call) return;
        if (!engineIsSlow(err)) {
          setEngineProblem(errorMessage(err, "The Tribos engine did not start."));
          return;
        }
        // The shell stops waiting after a while, but the engine may announce its address later: ask again.
        setEngineProblem(ENGINE_STARTING);
        setCredentialsLoaded(true); // saved chats do not need the engine
        await new Promise((resolve) => setTimeout(resolve, 1000));
        if (connectRef.current !== call) return;
      }
    }
  }, []);
  const [restartingEngine, setRestartingEngine] = useState(false);
  const restartEngine = async () => {
    setRestartingEngine(true);
    try {
      await restartDesktopBackend();
      await connectDesktop();
    } catch (err) {
      setEngineProblem(errorMessage(err, "The Tribos engine did not start."));
    } finally {
      setRestartingEngine(false);
    }
  };

  useEffect(() => {
    if (isDesktop()) {
      setDesktop(true);
      void connectDesktop().finally(() => setCredentialsLoaded(true));
      const calls = connectRef;
      return () => void calls.current++; // stops asking
    }
    try {
      const remembered = localStorage.getItem(AUTH_TOKEN_STORAGE_KEY) || "";
      const token = sessionStorage.getItem(AUTH_TOKEN_STORAGE_KEY) || remembered;
      setRememberAuthToken(!!remembered);
      setAuthToken(token);
      setAuthTokenDraft(token);
      const savedUrl = parseBackendUrl(localStorage.getItem(BACKEND_URL_STORAGE_KEY) || "");
      if (savedUrl) {
        setBackendUrl(savedUrl);
        setBackendUrlDraft(savedUrl);
      }
    } catch {
      // storage unavailable
    }
    setCredentialsLoaded(true);
  }, [connectDesktop]);

  const commitBackendUrl = () => {
    const parsed = parseBackendUrl(backendUrlDraft);
    if (!parsed) {
      setBackendUrlError("Enter a full http:// or https:// URL, e.g. http://127.0.0.1:8000");
      return;
    }
    setBackendUrlError(null);
    setBackendUrlDraft(parsed);
    if (parsed === backendUrl) return;
    setBackendUrl(parsed);
    try {
      localStorage.setItem(BACKEND_URL_STORAGE_KEY, parsed);
    } catch {
      // storage unavailable
    }
  };

  /** Stores the token in sessionStorage, or in localStorage when it should be remembered on this device. */
  const updateAuthToken = (value: string, remember: boolean = rememberAuthToken) => {
    setAuthToken(value);
    try {
      const keep = remember ? localStorage : sessionStorage;
      const drop = remember ? sessionStorage : localStorage;
      drop.removeItem(AUTH_TOKEN_STORAGE_KEY);
      if (value) keep.setItem(AUTH_TOKEN_STORAGE_KEY, value);
      else keep.removeItem(AUTH_TOKEN_STORAGE_KEY);
    } catch {
      // storage unavailable
    }
  };

  const updateRememberAuthToken = (remember: boolean) => {
    setRememberAuthToken(remember);
    updateAuthToken(authToken, remember);
  };

  // One function per token: effects that load data depend on it, and a new one at every render made them load again.
  const authHeaders = useCallback((extra: Record<string, string> = {}): Record<string, string> =>
    authToken ? { ...extra, Authorization: `Bearer ${authToken}` } : extra, [authToken]);

  return {
    backendUrl, backendUrlDraft, setBackendUrlDraft, backendUrlError, setBackendUrlError, commitBackendUrl, authToken,
    authTokenDraft, setAuthTokenDraft, updateAuthToken, rememberAuthToken, updateRememberAuthToken, authHeaders,
    credentialsLoaded, desktop, engineProblem, connectDesktop, restartingEngine, restartEngine,
  };
}
