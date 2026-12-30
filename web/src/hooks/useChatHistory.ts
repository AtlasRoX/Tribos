"use client";

// The saved chats and which place is open: a chat (/c/<id>), a research project or a project page. Loading, opening, starting
// and deleting chats, and how long they are kept.

import { useEffect, useRef, useState, type Dispatch, type RefObject, type SetStateAction } from "react";
import { pushAlert } from "@/lib/alerts";
import { parseRoute, showRoute, type AppRoute } from "@/lib/appRoute";
import { askConfirm } from "@/lib/confirm";
import { DESKTOP_HISTORY_KEY } from "@/lib/desktop";
import { changeHistory } from "@/lib/historyChange";
import { DEFAULT_HISTORY_PREFS, localStorageService, type HistoryPrefs, type InvestigationItem, type StorageNotice } from "@/services/localStorageService";
import type { Message } from "@/types/chat";

type Setter<T> = Dispatch<SetStateAction<T>>;

/** What the page owns and the history reads or changes. */
interface ChatHistory {
  messages: Message[];
  setMessages: Setter<Message[]>;
  threadId: string;
  setThreadId: Setter<string>;
  investigations: InvestigationItem[];
  setInvestigations: Setter<InvestigationItem[]>;
  streamingThreadId: string | null;
  abortRef: RefObject<AbortController | null>;
  replacingRef: RefObject<{ threadId: string; shown: Message[] } | null>;
  isNearBottomRef: RefObject<boolean>;
  pendingScrollRef: RefObject<string | null>;
  deleteServerThreadMemory: (id: string) => Promise<boolean>;
  fetchMemoryVault: () => Promise<void>;
  backendUrl: string;
  authToken: string;
  credentialsLoaded: boolean;
  desktop: boolean;
  /** A new chat records the approach and the model it was started with. */
  selectedFramework: string;
  modelInUse: string;
}

export function useChatHistory({
  messages, setMessages, threadId, setThreadId, investigations, setInvestigations, streamingThreadId, abortRef,
  replacingRef, isNearBottomRef, pendingScrollRef, deleteServerThreadMemory, fetchMemoryVault, backendUrl, authToken,
  credentialsLoaded, desktop, selectedFramework, modelInUse,
}: ChatHistory) {
  const [activeThreadId, setActiveThreadId] = useState<string>("session_default");
  // The thread on screen, readable from a stream callback that started under another thread.
  const activeThreadIdRef = useRef<string>("session_default");
  const deletedThreadsRef = useRef(new Set<string>());
  // Local storage usage and investigations state
  const [localStorageStats, setLocalStorageStats] = useState<{
    usedKb: number;
    threadCount: number;
    messageCount: number;
    isQuotaHealthy: boolean;
  }>({ usedKb: 0, threadCount: 0, messageCount: 0, isQuotaHealthy: true });

  const [historyPrefs, setHistoryPrefs] = useState<HistoryPrefs>(DEFAULT_HISTORY_PREFS);
  const [storageNotice, setStorageNotice] = useState<StorageNotice | null>(null);
  // The research view (null: closed; id null: the list and new-project form). Mirrored in the URL: /research[/<id>].
  const [research, setResearch] = useState<{ id: string | null } | null>(null);
  const routeReadyRef = useRef(false);
  // The project page on screen (instead of the conversation).
  const [projectViewId, setProjectViewId] = useState<string | null>(null);

  const refreshLocalStorageStats = () => {
    setLocalStorageStats(localStorageService.getStorageUsage());
  };

  const handleSelectInvestigation = (inv: InvestigationItem) => {
    // If the previously active conversation was left completely empty (no messages, no draft, not pinned), prune it
    if (activeThreadId !== inv.id) {
      const prevMsgs = localStorageService.getMessages(activeThreadId);
      const prevDraft = localStorageService.getDraft(activeThreadId);
      if (prevMsgs.length === 0 && !prevDraft.trim()) {
        const prevInv = investigations.find((i) => i.id === activeThreadId);
        if (prevInv && !prevInv.pinned) {
          localStorageService.deleteInvestigation(activeThreadId);
        }
      }
    }
    activeThreadIdRef.current = inv.id;
    setActiveThreadId(inv.id);
    setThreadId(inv.id);
    localStorageService.setActiveThreadId(inv.id);
    const replacing = replacingRef.current;
    const msgs = replacing?.threadId === inv.id ? replacing.shown : localStorageService.getMessages(inv.id);
    // A chat opens at its newest message, or at the search hit that led to it.
    isNearBottomRef.current = pendingScrollRef.current === null;
    setMessages(msgs);
    setInvestigations(localStorageService.getInvestigations());
    refreshLocalStorageStats();
  };

  // ---- Addressable places (lib/appRoute.ts): /research[/<research id>] and /c/<conversation id> ----
  const openResearch = (id: string | null, push = true) => {
    setProjectViewId(null);
    setResearch({ id });
    showRoute({ kind: "research", id }, push);
  };
  /** The research and project pages cover the chat: opening something else from the sidebar or Ctrl+K closes them. */
  const leavePages = (chatId: string | null) => {
    setProjectViewId(null);
    if (!research) return;
    setResearch(null);
    const saved = chatId !== null && localStorageService.getMessages(chatId).length > 0;
    showRoute(saved ? { kind: "chat", id: chatId } : { kind: "home" }, true);
  };
  const openProject = (id: string) => {
    leavePages(activeThreadId);
    setProjectViewId(id);
  };
  const closeResearch = () => {
    setResearch(null);
    showRoute(messages.length ? { kind: "chat", id: activeThreadId } : { kind: "home" }, true);
  };
  /** Go to a place; a conversation id this browser does not have leaves the view as it is (false). */
  const openRoute = (route: AppRoute, push: boolean, quiet = false): boolean => {
    if (route.kind === "research") {
      openResearch(route.id, push);
      return true;
    }
    if (route.kind === "chat") {
      const inv = localStorageService.getInvestigations().find((i) => i.id === route.id);
      if (!inv) {
        if (!quiet) pushAlert({ tone: "error", title: "This chat was not found", detail: `No conversation with ID ${route.id} in this browser's history.` });
        return false;
      }
      setResearch(null);
      setProjectViewId(null);
      if (inv.id !== activeThreadIdRef.current) handleSelectInvestigation(inv);
      showRoute(route, push);
      return true;
    }
    setResearch(null);
    showRoute(route, push);
    return true;
  };
  const openRouteRef = useRef(openRoute);
  useEffect(() => {
    openRouteRef.current = openRoute;
  });
  // The address follows the open conversation (/c/<id>, or / for an empty chat), so it can be bookmarked or shared
  // with yourself. A research address is left alone: the research view owns it.
  useEffect(() => {
    if (!routeReadyRef.current || research) return;
    if (parseRoute(window.location.pathname).kind === "research") return;
    showRoute(messages.length ? { kind: "chat", id: activeThreadId } : { kind: "home" }, false);
  }, [activeThreadId, messages.length, research]);
  // Back/Forward between chats and research projects.
  useEffect(() => {
    const onPop = () => {
      openRouteRef.current(parseRoute(window.location.pathname), false, true);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  /** After the open chat was deleted: shows the newest one that is left, or an empty chat with an id of its own. */
  const leaveDeletedChat = () => {
    const [next] = localStorageService.getInvestigations();
    if (next) {
      handleSelectInvestigation(next);
      return;
    }
    const id = `session_${Date.now()}`;
    activeThreadIdRef.current = id;
    setActiveThreadId(id);
    setThreadId(id);
    localStorageService.setActiveThreadId(id);
    setMessages([]);
    refreshLocalStorageStats();
  };

  const handleDeleteInvestigation = async (id: string) => {
    if (streamingThreadId === id) {
      pushAlert({ tone: "info", title: "This chat is still running", detail: "Stop it before you delete it." });
      return;
    }
    const title = investigations.find((i) => i.id === id)?.title;
    const detail = "Its messages and what Tribos remembers from it are removed. This cannot be undone.";
    if (!(await askConfirm({ title: title ? `Delete “${title}”?` : "Delete this chat?", detail, confirmLabel: "Delete chat" }))) return;
    // Server memory is scoped to the thread; without this it outlives the conversation (orphaned).
    void deleteServerThreadMemory(id).then(() => fetchMemoryVault());
    deletedThreadsRef.current.add(id);
    localStorageService.deleteInvestigation(id);
    setInvestigations(localStorageService.getInvestigations());
    refreshLocalStorageStats();
    if (activeThreadId === id) leaveDeletedChat();
  };

  /** Applies a history-storage preference, after a question when it deletes chats, and reloads the history. */
  const changeHistoryPrefs = async (next: Partial<HistoryPrefs>) => {
    const prefs = await changeHistory(localStorageService, next, askConfirm, desktop, threadId);
    setHistoryPrefs(prefs);
    setInvestigations(localStorageService.getInvestigations());
    // The open conversation stays on screen; one that was not saved yet is saved where chats are kept now.
    if (messages.length && !localStorageService.getMessages(threadId).length) localStorageService.saveMessages(threadId, messages);
    refreshLocalStorageStats();
  };

  const handleClearAllLocalHistory = async () => {
    const count = investigations.filter((i) => i.messageCount > 0).length;
    const agreed = await askConfirm({
      title: "Delete all chats saved on this device?",
      detail: [
        count > 0 && `${count === 1 ? "1 chat goes" : `${count} chats go`}, also pinned chats and chats in projects.`,
        !desktop && "So do chats that were kept for another server or access token.",
        abortRef.current && "The answer that is on screen now stops and is not kept.",
        localStorageService.databaseClosed() &&
          "Chats that could not be opened in this start are not deleted: start Tribos again and delete them then.",
        "This cannot be undone.",
      ].filter(Boolean).join(" "),
      confirmLabel: "Delete all chats",
    });
    if (!agreed) return;
    // An answer that is still on its way must not bring its chat back.
    for (const id of [threadId, ...localStorageService.getInvestigations().map((i) => i.id)]) deletedThreadsRef.current.add(id);
    stopDeletedRun();
    localStorageService.clearAllLocalData();
    setInvestigations([]);
    leaveDeletedChat();
  };

  /** Ends the running answer when its chat was deleted. A background job goes on: its answer stays in Jobs. */
  const stopDeletedRun = () => {
    if (streamingThreadId !== null && deletedThreadsRef.current.has(streamingThreadId)) abortRef.current?.abort();
  };

  // UI-007: saved history belongs to one backend + access token. It is (re)loaded once the stored credentials are
  // known and whenever either changes, so another user's token never shows (or deletes) this user's investigations.
  // Saved history lives in IndexedDB (no 5 MB localStorage ceiling); it is read only once that store has loaded.
  const [historyReady, setHistoryReady] = useState(false);
  useEffect(() => {
    let live = true;
    localStorageService.whenReady().finally(() => {
      if (live) setHistoryReady(true);
    });
    return () => {
      live = false;
    };
  }, []);

  // The Windows app has one history, whatever address and token its engine gets: an engine that starts late or again
  // must not load it a second time, which would open another empty chat under the text that is being typed.
  const historyUrl = desktop ? DESKTOP_HISTORY_KEY : backendUrl;
  const historyToken = desktop ? "" : authToken;
  useEffect(() => {
    if (!credentialsLoaded || !historyReady) return;
    localStorageService.configure(historyUrl, historyToken);
    setHistoryPrefs(localStorageService.getHistoryPrefs());
    // The address decides where the app opens: /c/<id> opens that conversation, /research[/<id>] the research view.
    const route = parseRoute(window.location.pathname);
    const routedChat = route.kind === "chat" && localStorageService.getInvestigations().some((i) => i.id === route.id)
      ? route.id : null;
    const initialActiveId = routedChat ?? localStorageService.getActiveThreadId();
    if (route.kind === "research") setResearch({ id: route.id });
    else if (route.kind === "chat" && !routedChat) showRoute({ kind: "home" }, false);
    if (routedChat) localStorageService.setActiveThreadId(routedChat);
    routeReadyRef.current = true;
    localStorageService.pruneEmptyThreads(initialActiveId);
    const savedInvs = localStorageService.getInvestigations();
    setInvestigations(savedInvs);
    activeThreadIdRef.current = initialActiveId;
    setActiveThreadId(initialActiveId);
    setThreadId(initialActiveId);
    setMessages(localStorageService.getMessages(initialActiveId));
    refreshLocalStorageStats();
  }, [credentialsLoaded, historyReady, historyUrl, historyToken, setInvestigations, setMessages, setThreadId]);

  // UI-008: slimming, pruning and expiry of saved history are announced, never silent.
  // The answer to a change in Settings is shown over the settings, which cover the composer.
  useEffect(() => localStorageService.subscribe((notice) => {
    if (notice.kind === "not_moved") pushAlert({ tone: "error", title: "Your chats were not moved", detail: notice.message });
    else setStorageNotice(notice);
  }), []);

  const handleResetSession = (projectForChat?: string | null) => {
    // If current conversation is already completely empty, reuse it
    const currentMsgs = localStorageService.getMessages(activeThreadId);
    const currentDraft = localStorageService.getDraft(activeThreadId);
    if (currentMsgs.length === 0 && !currentDraft.trim() && !projectViewId) {
      if (typeof projectForChat === "string") {
        localStorageService.setThreadProject(activeThreadId, projectForChat);
        setInvestigations(localStorageService.getInvestigations());
      }
      leavePages(activeThreadId);
      return;
    }
    // If previous conversation was empty and not pinned, clean it up
    if (currentMsgs.length === 0 && !currentDraft.trim()) {
      const prevInv = investigations.find((i) => i.id === activeThreadId);
      if (prevInv && !prevInv.pinned) {
        localStorageService.deleteInvestigation(activeThreadId);
      }
    }
    const newInv = localStorageService.createNewThread(
      "New chat",
      selectedFramework,
      modelInUse,
      typeof projectForChat === "string" ? projectForChat : null
    );
    leavePages(newInv.id);
    setInvestigations(localStorageService.getInvestigations());
    activeThreadIdRef.current = newInv.id;
    setActiveThreadId(newInv.id);
    setThreadId(newInv.id);
    setMessages([]);
    refreshLocalStorageStats();
  };

  // Ctrl/Cmd+N: the listener is installed once and calls the latest handleResetSession through a ref, so a new
  // thread records the current framework and model, not the ones of the first render.
  const resetSessionRef = useRef(handleResetSession);
  useEffect(() => {
    resetSessionRef.current = handleResetSession;
  });
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "n") {
        e.preventDefault();
        resetSessionRef.current();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  return {
    activeThreadId, setActiveThreadId, activeThreadIdRef, deletedThreadsRef, localStorageStats,
    refreshLocalStorageStats, historyPrefs, changeHistoryPrefs, storageNotice, setStorageNotice, research,
    projectViewId, setProjectViewId, handleSelectInvestigation, handleResetSession, handleDeleteInvestigation,
    handleClearAllLocalHistory, leaveDeletedChat, stopDeletedRun, openResearch, closeResearch, openProject, openRoute,
    leavePages,
  };
}
