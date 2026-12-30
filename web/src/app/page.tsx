"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  Clock,
  Globe,
  Loader2,
  Navigation,
  Send,
  Square,
  SquarePen,
  Sun,
  Moon,
  ImagePlus,
  X,
} from "lucide-react";
import { ChatMessage } from "@/components/chat/ChatMessage";
import { LiveAnswer } from "@/components/chat/LiveAnswer";
import { FrameworkGuide } from "@/components/FrameworkMenu";
import { ChatGPTEffortControl } from "@/components/ChatGPTEffortControl";
import { ComposerAddMenu } from "@/components/ComposerAddMenu";
import { ComposerAttachmentChips } from "@/components/ComposerAttachmentChips";
import { ComposerImages } from "@/components/ComposerImages";
import { mentionsMissingFile } from "@/lib/missingFile";
import { emitUi, isTypingTarget, onUi } from "@/lib/uiEvents";
import { CommandPalette, type PaletteAction } from "@/components/CommandPalette";
import { FirstRunTour } from "@/components/FirstRunTour";
import { finishNoticeEnabled } from "@/lib/finishNotice";
import {
  LatexInsert,
  RoutePreviewChip,
  SlashMenu,
  UnitHintsRow,
  applyTemplate,
  matchingCommands,
  slashQuery,
  type SlashCommand,
} from "@/components/ComposerAssist";
import { IMAGE_ACCEPT, MAX_IMAGES, imageContext, isAcceptedImage, isPdf } from "@/services/visionService";
import { JobsPanel } from "@/components/agentic/JobsPanel";
import { CodePanel } from "@/components/CodePanel";
import { ResearchProjects } from "@/components/campaigns/ResearchProjects";
import { parseRoute, showRoute, type AppRoute } from "@/lib/appRoute";
import { DESKTOP_HISTORY_KEY, desktopBackend, engineIsSlow, isDesktop, restartDesktopBackend, setDesktopKey } from "@/lib/desktop";
import { ConnectModel, HomeExamples } from "@/components/home/HomeStart";
import { PluckedString } from "@/components/home/PluckedString";
import { MemoryDialog } from "@/components/settings/MemoryDialog";
import { SettingsDialog } from "@/components/settings/SettingsDialog";
import { pageSettings } from "@/components/settings/pageSettings";
import { quoted, replacedTurns } from "@/lib/chatTurns";
import { changeHistory } from "@/lib/historyChange";
import { pushAlert } from "@/lib/alerts";
import { damagedFileAlerts } from "@/lib/healthNotices";
import { askConfirm } from "@/lib/confirm";
import { ProjectDialog } from "@/components/projects/ProjectDialog";
import { ProjectView } from "@/components/projects/ProjectView";
import { Sidebar } from "@/components/sidebar/Sidebar";
import { OpenSidebarButton } from "@/components/sidebar/OpenSidebarButton";
import { useProjects } from "@/hooks/useProjects";
import { useSidebarState } from "@/hooks/useSidebarState";
import { usePanelWidth } from "@/hooks/usePanelWidth";
import { useThreads } from "@/hooks/useThreads";
import { useTheme } from "@/hooks/useTheme";
import { useLiveAnswer } from "@/hooks/useLiveAnswer";
import { useChatRuns } from "@/hooks/useChatRuns";
import { useMemoryVault } from "@/hooks/useMemoryVault";
import { useComposerImages } from "@/hooks/useComposerImages";
import { useFileDrop } from "@/hooks/useFileDrop";
import {
  DEFAULT_HISTORY_PREFS,
  localStorageService,
  type HistoryPrefs,
  type InvestigationItem,
  type StorageNotice,
} from "@/services/localStorageService";
import { fetchFrameworks, normalizeAgentOptions, skipRunStep } from "@/services/agentService";
import { ApiError, errorMessage, requestJson, type RequestOptions } from "@/services/apiClient";
import { useFocusTrap } from "@/lib/useFocusTrap";
import { AUTH_TOKEN_STORAGE_KEY, BACKEND_URL_STORAGE_KEY, ENGINE_STARTING, parseBackendUrl } from "@/lib/backendAddress";
import { FALLBACK_DEFAULT_FRAMEWORK, FRAMEWORK_OPTIONS, ORCHESTRATION_FRAMEWORK } from "@/lib/frameworkOptions";
import { readModels } from "@/services/modelService";
import { DEFAULT_MODEL_ID, migrateSavedModel } from "@/lib/modelMigration";
import { activeModel, isUsable, modelAfterSetup, modelLabel, NO_KEYS, type SessionKeys } from "@/lib/models";
import { checkKey, fetchProviders, type AiProvider, type ProviderList } from "@/services/providerService";
import { memoryBadgeCount } from "@/lib/memoryVault";
import { Message, FrameworkOption } from "@/types/chat";
import type { MessageAttachment } from "@/types/datasets";
import type { AgentOptionsSettings as AgentOptionsState, FrameworkInfo, Project } from "@/types/agentic";
import type { BackendHealth, ModelInfo } from "@/types/api";

const SHOW_DETAILS_KEY = "tribos-show-research-details";
const DEFAULT_MODEL = process.env.NEXT_PUBLIC_DEFAULT_MODEL || DEFAULT_MODEL_ID;

export default function TribosAssistant() {
  const [messages, setMessages] = useState<Message[]>([]);

  const [inputMessage, setInputMessage] = useState("");
  // Datasets attached to the next question; they stay attached after sending until removed.
  const [attachedDatasets, setAttachedDatasets] = useState<MessageAttachment[]>([]);
  const imageInputRef = useRef<HTMLInputElement>(null);
  // Composer assists: the highlighted slash command and the formula editor (Ctrl+M).
  const [slashIndex, setSlashIndex] = useState(0);
  const [latexOpen, setLatexOpen] = useState(false);
  const [skipRequested, setSkipRequested] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  // A message to scroll to once its conversation has loaded (a history search result).
  const pendingScrollRef = useRef<string | null>(null);
  const [isWebSearchEnabled, setIsWebSearchEnabled] = useState(true);
  const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL);
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [serverDefaultModel, setServerDefaultModel] = useState("");
  const [providerList, setProviderList] = useState<ProviderList | null>(null);
  const modelInUse = activeModel(selectedModel, serverDefaultModel);
  const [selectedFramework, setSelectedFramework] = useState<string>(FALLBACK_DEFAULT_FRAMEWORK);
  // True once the user (or their saved settings) picked a framework; until then the backend default applies.
  const frameworkChosenRef = useRef(false);
  const [frameworkCatalog, setFrameworkCatalog] = useState<FrameworkInfo[] | null>(null);
  const [isFrameworkGuideOpen, setIsFrameworkGuideOpen] = useState(false);
  // Agentic settings (sent as agent_options) and background submission.
  const [agentOptions, setAgentOptions] = useState<AgentOptionsState>(() => normalizeAgentOptions(null));
  const [runInBackground, setRunInBackground] = useState(false);
  const [jobsRefreshKey, setJobsRefreshKey] = useState(0);

  useEffect(() => {
    // Keys saved before the tribos -> tribos rename move to their new names first (SUP-8). This is the page's
    // first effect, so every later read (settings, token, backend URL, theme, history) sees the migrated keys.
    localStorageService.migrateLegacyStorage();
    try {
      const savedSettings = localStorageService.getSettings();
      const saved = savedSettings.selectedFramework;
      // Settings saved before the agentic frameworks may hold an id the backend never ran; drop those.
      if (saved && FRAMEWORK_OPTIONS.some((fw) => fw.id === saved && fw.available)) {
        setSelectedFramework(saved);
        frameworkChosenRef.current = true;
      } else if (saved) {
        localStorageService.saveSettings({ ...savedSettings, selectedFramework: undefined });
      }
      if (savedSettings.selectedModel) {
        // Only an explicitly retired model id is replaced (LOG-33); every current model is kept as saved.
        const model = migrateSavedModel(savedSettings.selectedModel);
        setSelectedModel(model);
        if (model !== savedSettings.selectedModel) localStorageService.saveSettings({ ...savedSettings, selectedModel: model });
      }
      setAgentOptions(normalizeAgentOptions(savedSettings.agentOptions));
    } catch {
      // ignore
    }
  }, []);

  const updateAgentOptions = (next: AgentOptionsState) => {
    setAgentOptions(next);
    localStorageService.saveSettings({ agentOptions: next });
  };

  const [isProcessing, setIsProcessing] = useState(false);
  const [threadId, setThreadId] = useState("session_default");
  // "" in the Windows app until the shell names the engine's port: apiFetch then sends nothing, rather than asking
  // whatever else listens on the default port. Every request that depends on the address repeats once it is known.
  const [backendUrl, setBackendUrl] = useState(() =>
    isDesktop() ? "" : process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
  );
  // The URL field edits a draft; requests use backendUrl only after the draft is committed and valid,
  // so a half-typed host never receives the bearer token.
  const [backendUrlDraft, setBackendUrlDraft] = useState(backendUrl);
  const [backendUrlError, setBackendUrlError] = useState<string | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [settingsSection, setSettingsSection] = useState("general");
  const openSettings = (section = "general") => {
    setShowMemoryVault(false);
    setSettingsSection(section);
    setShowSettings(true);
  };
  // Provider keys typed on this page: in memory only, each sent only with a model of its own provider.
  const [sessionKeys, setSessionKeys] = useState<SessionKeys>(NO_KEYS);
  const [authToken, setAuthToken] = useState("");
  const [authTokenDraft, setAuthTokenDraft] = useState("");
  // The token is kept for this browser session only, unless the user chose "Remember on this device".
  const [rememberAuthToken, setRememberAuthToken] = useState(false);
  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [backendHealthError, setBackendHealthError] = useState<string | null>(null);
  // Set when the API answers 503 (no auth configured) or 401/403 (token missing or wrong).
  const [authProblem, setAuthProblem] = useState<string | null>(null);
  // Saved history is only read once the stored token and backend URL are known (UI-007).
  const [credentialsLoaded, setCredentialsLoaded] = useState(false);
  const [historyPrefs, setHistoryPrefs] = useState<HistoryPrefs>(DEFAULT_HISTORY_PREFS);
  const [notifyOnFinish, setNotifyOnFinish] = useState(true);
  // Clean answers (like Claude): only the answer, a collapsed "Worked for ..." line, Copy and Retry. The research
  // details (status notices, result cards, evidence, verification, trace, export) show when this is on.
  const [showDetails, setShowDetails] = useState(false);
  useEffect(() => {
    try {
      setShowDetails(localStorage.getItem(SHOW_DETAILS_KEY) === "1");
    } catch {
      // storage blocked: the clean view
    }
  }, []);
  const toggleShowDetails = (next: boolean) => {
    setShowDetails(next);
    try {
      localStorage.setItem(SHOW_DETAILS_KEY, next ? "1" : "0");
    } catch {
      // a convenience
    }
  };
  useEffect(() => setNotifyOnFinish(finishNoticeEnabled()), []);
  const [storageNotice, setStorageNotice] = useState<StorageNotice | null>(null);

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

  // Health is public (no token sent); it reports the auth mode and which providers are configured.
  const [healthRefresh, setHealthRefresh] = useState(0);
  useEffect(() => {
    if (!credentialsLoaded || !backendUrl) return; // the address is not known yet
    const controller = new AbortController();
    setBackendHealthError(null);
    requestJson<BackendHealth | null>(`${backendUrl}/api/health`, { signal: controller.signal }, { wrapNetworkErrors: false })
      .then((health) => {
        setBackendHealth(health);
        damagedFileAlerts(health).forEach(pushAlert);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setBackendHealth(null);
        setBackendHealthError(err instanceof ApiError ? `status ${err.status}` : errorMessage(err, "unreachable"));
      });
    fetchFrameworks(backendUrl, () => ({}), controller.signal)
      .then((data) => {
        const list = Array.isArray(data?.frameworks) ? data.frameworks.filter((f) => f && typeof f.id === "string") : [];
        setFrameworkCatalog(list.length ? list : null);
        const def = typeof data?.default === "string" ? data.default : "";
        if (!frameworkChosenRef.current && def && FRAMEWORK_OPTIONS.some((fw) => fw.id === def)) setSelectedFramework(def);
      })
      .catch(() => {
        // Optional: the static list and the documented default keep working.
      });
    readModels(backendUrl, controller.signal)
      .then(({ models, fallback }) => {
        setAvailableModels(models);
        setServerDefaultModel(fallback);
      })
      .catch(() => {
        // The model list is optional; the default model keeps working.
      });
    return () => controller.abort();
  }, [backendUrl, credentialsLoaded, healthRefresh]);

  useEffect(() => {
    if (!credentialsLoaded || !backendUrl) return;
    const controller = new AbortController();
    fetchProviders(backendUrl, (extra = {}) => (authToken ? { ...extra, Authorization: `Bearer ${authToken}` } : extra), controller.signal)
      .then((list) => setProviderList(Array.isArray(list?.providers) ? list : null))
      .catch(() => {
        if (!controller.signal.aborted) setProviderList(null); // an older server, or no access yet
      });
    return () => controller.abort();
  }, [backendUrl, credentialsLoaded, authToken, healthRefresh]);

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
  const { theme, toggleTheme } = useTheme();

  // Memory Vault State
  const [showMemoryVault, setShowMemoryVault] = useState(false);
  // The research view (null: closed; id null: the list and new-project form). Mirrored in the URL: /research[/<id>].
  const [research, setResearch] = useState<{ id: string | null } | null>(null);
  const routeReadyRef = useRef(false);

  /** Records an auth problem from any API response status so the banner can explain it. */
  const noteAuthStatus = (status: number, detail = "") => {
    // 503 is also the answer of a store that is busy or an engine that is starting: only its text says that it is about sign-in.
    if (status === 503 && /authenticat/i.test(detail)) setAuthProblem("The API reports that authentication is not configured on the server.");
    else if (status === 401 || status === 403) setAuthProblem("The API rejected the access token. Set it in Settings, under Connection.");
    else if (status >= 200 && status < 300) setAuthProblem(null);
  };

  // A new installation has no key at all: say so before the first question fails.
  const modelInfo = availableModels.find((m) => m.id === modelInUse);
  const keyMissing = modelInfo !== undefined && !isUsable(modelInfo, sessionKeys);
  // The server names some model even when no provider is set up: that is not the user's choice, so it is not shown.
  const noModel = keyMissing && !selectedModel;

  /** A provider was set up or changed: read the models again, and move to one that works when the one in use does not. */
  const providerChanged = async (providerId: string, keys: SessionKeys = sessionKeys): Promise<ModelInfo[]> => {
    const { models, fallback } = await readModels(backendUrl);
    setAvailableModels(models);
    setServerDefaultModel(fallback);
    const next = modelAfterSetup(models, keys, selectedModel, providerId);
    if (next !== selectedModel) chooseModel(next);
    setHealthRefresh((n) => n + 1);
    return models;
  };

  const chooseModel = (model: string) => {
    setSelectedModel(model);
    localStorageService.saveSettings({ selectedModel: model });
  };

  const saveProviderKey = async (provider: AiProvider, key: string) => {
    if (key) await checkKey(backendUrl, authHeaders, provider.id, key);
    if (!desktop) {
      const { [provider.id]: _old, ...others } = sessionKeys;
      const keys = key ? { ...others, [provider.id]: key } : others;
      setSessionKeys(keys);
      await providerChanged(provider.id, keys);
      return;
    }
    await setDesktopKey(provider.key_env, key);
    // The shell hands the key to the engine on another channel: wait until it has arrived.
    for (let tries = 0; tries < 10; tries += 1) {
      const list = await fetchProviders(backendUrl, authHeaders);
      const now = list.providers.find((p) => p.id === provider.id);
      if (!now?.needs_key || now.available === (key !== "")) break;
      await new Promise((resolve) => setTimeout(resolve, 150));
    }
    await providerChanged(provider.id);
  };
  // Page calls note auth problems and keep the browser's own network error text ("Failed to fetch").
  const pageApi: RequestOptions = { onStatus: noteAuthStatus, wrapNetworkErrors: false };
  const cardApi = { backendUrl, authHeaders, options: pageApi };
  const { composerImages, setComposerImages, addImages, editImage, removeImage, clearComposerImages } =
    useComposerImages({ backendUrl, authHeaders, noteAuthStatus });

  const {
    memoryStats, memoryEntities, memorySearchQuery, setMemorySearchQuery, memorySearchResults, setMemorySearchResults,
    isSearchingMemory, memoryError, fetchMemoryVault, handleSearchMemory, deleteServerThreadMemory,
    handleClearCurrentThreadMemory, handleClearAllMemory,
  } = useMemoryVault({ backendUrl, authToken, authHeaders, pageApi, credentialsLoaded, open: showMemoryVault, threadId });

  const live = useLiveAnswer(isProcessing);
  const {
    liveThoughts, liveElapsedSeconds, liveReasoning, liveContent, liveAnswerUi, liveShownRef, liveRunId, liveApproval,
    setLiveApproval, liveRevised, liveSteers, stoppingRun, liveAfterId, liveInsideRef,
  } = live;
  const streamHandoffRef = useRef<{ id: string; text: string; at: number } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const isNearBottomRef = useRef(true);
  const justStreamedIdRef = useRef<string | null>(null);
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  // A changed question that got no answer: its text is in the editor again, over the question as it was.
  const [unsentEdit, setUnsentEdit] = useState<{ id: string; text: string } | null>(null);
  // A question asked again shows without the turns it replaces; the saved chat keeps them until the answer arrives.
  const replacingRef = useRef<{ threadId: string; shown: Message[] } | null>(null);
  // Local storage usage and investigations state
  const [localStorageStats, setLocalStorageStats] = useState<{
    usedKb: number;
    threadCount: number;
    messageCount: number;
    isQuotaHealthy: boolean;
  }>({ usedKb: 0, threadCount: 0, messageCount: 0, isQuotaHealthy: true });

  const { investigations, setInvestigations, rename: renameThread, togglePin, moveToProject, exportThread } = useThreads();
  const [activeThreadId, setActiveThreadId] = useState<string>("session_default");
  // The thread on screen, readable from a stream callback that started under another thread.
  const activeThreadIdRef = useRef<string>("session_default");
  // The thread whose question is running; its live panel shows only while that thread is on screen.
  const [streamingThreadId, setStreamingThreadId] = useState<string | null>(null);
  const sidebar = useSidebarState();
  const sidebarPanel = usePanelWidth("sidebar", { initial: 260, min: 200, max: 440, maxViewport: 0.4 });
  const projectsApi = useProjects(backendUrl, authHeaders, credentialsLoaded && Boolean(backendUrl));
  // The project page on screen (instead of the conversation), and the create/edit dialog.
  const [projectViewId, setProjectViewId] = useState<string | null>(null);
  const [projectDialog, setProjectDialog] = useState<{ project: Project | null } | null>(null);
  const projectView = projectsApi.projects.find((p) => p.id === projectViewId) ?? null;
  // A chat in a project sends that project's id with every question.
  const activeProjectId = investigations.find((i) => i.id === activeThreadId)?.projectId ?? null;
  const activeProject = projectsApi.projects.find((p) => p.id === activeProjectId) ?? null;

  // Close modals when pressing Escape key
  useEffect(() => {
    if (!showSettings && !showMemoryVault) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setShowSettings(false);
        setShowMemoryVault(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showSettings, showMemoryVault]);
  // Modal dialogs keep Tab inside them and return focus to the opener when they close.
  const settingsDialogRef = useFocusTrap<HTMLDivElement>(showSettings);
  const memoryDialogRef = useFocusTrap<HTMLDivElement>(showMemoryVault);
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

  const chatEndRef = useRef<HTMLDivElement>(null);
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea dynamically based on text content to avoid cutting off or clipping text
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      // An empty box stays one line tall; measuring would count the wrapped placeholder.
      const scrollHeight = inputMessage ? textareaRef.current.scrollHeight : 0;
      const targetHeight = Math.min(Math.max(scrollHeight, 28), 240);
      textareaRef.current.style.height = `${targetHeight}px`;
    }
  }, [inputMessage]);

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
  }, [credentialsLoaded, historyReady, historyUrl, historyToken]);

  // UI-008: slimming, pruning and expiry of saved history are announced, never silent.
  // The answer to a change in Settings is shown over the settings, which cover the composer.
  useEffect(() => localStorageService.subscribe((notice) => {
    if (notice.kind === "not_moved") pushAlert({ tone: "error", title: "Your chats were not moved", detail: notice.message });
    else setStorageNotice(notice);
  }), []);

  const scrollToBottom = (_instant: boolean = false) => {
    // Scroll only the messages panel. scrollIntoView would also scroll every ancestor, including the
    // overflow-hidden <main>, pushing the header off screen and leaving a blank band under the composer.
    if (messagesContainerRef.current) {
      messagesContainerRef.current.scrollTop = messagesContainerRef.current.scrollHeight;
    }
  };

  useEffect(() => {
    // The welcome screen reads top-down; only follow the bottom once a conversation exists.
    if (messages.length === 0 && !isProcessing) {
      if (messagesContainerRef.current) messagesContainerRef.current.scrollTop = 0;
      return;
    }
    // Follow new output only while the reader is at the bottom; scrolling up to read pauses it.
    if (!isNearBottomRef.current) return;
    scrollToBottom(true);
    // Double-check scroll after DOM paint
    const t = setTimeout(() => scrollToBottom(true), 50);
    return () => clearTimeout(t);
  }, [messages, isProcessing, liveThoughts, liveReasoning, liveContent]);

  // The reveal grows the answer between stream events: keep following it while the reader is at the bottom.
  const handleLiveReveal = useCallback((text: string) => {
    liveShownRef.current = text;
    const el = messagesContainerRef.current;
    if (el && isNearBottomRef.current) el.scrollTop = el.scrollHeight;
  }, []);

  const handleSavedReveal = useCallback(() => {
    const el = messagesContainerRef.current;
    if (el && isNearBottomRef.current) el.scrollTop = el.scrollHeight;
  }, []);

  const handleMessagesScroll = () => {
    const el = messagesContainerRef.current;
    if (el) isNearBottomRef.current = !liveInsideRef.current && el.scrollHeight - el.scrollTop - el.clientHeight < 120;
  };

  // Index of the user message an answer replies to (-1 when none).
  const previousUserIndex = (idx: number): number => {
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i]?.sender === "user") return i;
    }
    return -1;
  };

  /** Asks before other turns go along with the one that is asked again. */
  const agreesToReplace = async (confirmLabel: string, at: number, answerAt?: number): Promise<boolean> => {
    const gone = replacedTurns(messages, at, answerAt);
    if (!gone) return true;
    const yes = await askConfirm({
      title: "Replace this part of the chat?",
      detail: `This also removes ${gone}. Nothing is removed before the new answer has arrived.`,
      confirmLabel,
    });
    return yes && abortRef.current === null && activeThreadIdRef.current === threadId; // still the same chat, and idle
  };

  // Regenerate: drop this answer (and its question, which is sent again) and ask once more; later turns go too.
  const regenerateAnswer = async (idx: number) => {
    const at = previousUserIndex(idx);
    if (at < 0 || isProcessing || !(await agreesToReplace("Regenerate answer", at, idx))) return;
    void handleSendMessage(messages[at].content, messages.slice(0, at), messages[at]);
  };

  // A question with no answer after it: the page reloaded or the connection dropped mid-run. The live question of a
  // run still streaming in this thread is not one.
  const isUnanswered = (idx: number): boolean => {
    if (messages[idx]?.sender !== "user") return false;
    const next = messages[idx + 1];
    if (next) return next.sender === "user";
    return !(isProcessing && streamingThreadId === threadId);
  };

  /** Removes a question that got no answer. */
  const removeMessage = async (msgId: string) => {
    const gone = messages.find((m) => m.id === msgId);
    if (!gone || !(await askConfirm({ title: "Remove this question?", detail: `${quoted(gone.content)} is deleted. This cannot be undone.`, confirmLabel: "Remove question" }))) return;
    const kept = messages.filter((m) => m.id !== msgId);
    setMessages(kept);
    localStorageService.saveMessages(threadId, kept);
  };

  // Edit a prompt: everything from that prompt on is replaced by the edited question and its new answer.
  const submitEditedPrompt = async (msgId: string, text: string) => {
    const at = messages.findIndex((m) => m.id === msgId);
    if (at < 0) return;
    if (isProcessing) {
      pushAlert({ tone: "info", title: "An answer is still being written", detail: "Send this when it is finished." });
      return; // the editor stays open with the text
    }
    if (!(await agreesToReplace("Send question", at))) return;
    setEditingMessageId(null);
    setUnsentEdit(null);
    void handleSendMessage(text, messages.slice(0, at), messages[at]);
  };

  // The question an answer replies to: the nearest earlier user message.
  const previousUserContent = (idx: number): string => {
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i]?.sender === "user") return messages[i].content;
    }
    return "";
  };

  const deletedThreadsRef = useRef(new Set<string>());

  /** Replaces the composer text and puts the cursor at `cursor`. */
  const setComposerText = (text: string, cursor = text.length) => {
    setInputMessage(text);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(cursor, cursor);
    });
  };

  const openThreadFromPalette = (id: string, messageId?: string) => {
    const inv = investigations.find((i) => i.id === id);
    if (!inv) return;
    leavePages(id);
    pendingScrollRef.current = messageId || null;
    if (id === activeThreadId && messageId) {
      document.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(messageId)}"]`)?.scrollIntoView({ behavior: "smooth", block: "start" });
      pendingScrollRef.current = null;
      return;
    }
    handleSelectInvestigation(inv);
  };

  const { handleSendMessage, handleOpenJob, handleStopRun, sendSteer, replacing } = useChatRuns({
    messages, setMessages, inputMessage, setInputMessage, setComposerText, textareaRef, attachedDatasets,
    composerImages, clearComposerImages, runInBackground, isWebSearchEnabled, selectedFramework, agentOptions,
    activeProjectId, modelInUse, availableModels, sessionKeys, backendUrl, authToken, authHeaders, pageApi, desktop,
    setAuthProblem, isProcessing, setIsProcessing, threadId, setThreadId, setActiveThreadId, activeThreadIdRef,
    setStreamingThreadId, setInvestigations, refreshLocalStorageStats, leavePages, openThreadFromPalette,
    deletedThreadsRef, abortRef, replacingRef, isNearBottomRef, pendingScrollRef, justStreamedIdRef, streamHandoffRef,
    setEditingMessageId, setUnsentEdit, jobsRefreshKey, setJobsRefreshKey, live,
  });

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

  // Static options, with the backend's own descriptions (and availability) once /api/frameworks answered.
  const frameworkOptions: FrameworkOption[] = FRAMEWORK_OPTIONS.map((fw) => {
    if (!frameworkCatalog) return fw;
    const info = frameworkCatalog.find((f) => f.id === fw.id);
    return info
      ? { ...fw, description: info.description || fw.description }
      : { ...fw, available: false, description: "Not offered by this backend" };
  });
  const chooseFramework = (id: string) => {
    frameworkChosenRef.current = true;
    setSelectedFramework(id);
    try {
      localStorageService.saveSettings({ ...localStorageService.getSettings(), selectedFramework: id });
    } catch {}
  };
  // While an agentic run streams in this thread, the composer steers it instead of asking a new question.
  const liveHere = isProcessing && streamingThreadId === activeThreadId;
  const canSteer = liveHere && !!liveRunId && !stoppingRun;
  useEffect(() => {
    if (!isProcessing) setSkipRequested(false);
  }, [isProcessing]);

  // Unsent text is kept per conversation and comes back when the conversation is opened again.
  const draftThreadRef = useRef(threadId);
  const filesByThreadRef = useRef(new Map<string, MessageAttachment[]>());
  useEffect(() => {
    if (draftThreadRef.current === threadId) return;
    const from = draftThreadRef.current;
    draftThreadRef.current = threadId;
    const draft = localStorageService.getDraft(threadId);
    if (from === "session_default") {
      // The history has just loaded: what was typed while the app was starting stays.
      setInputMessage((typed) => (typed.trim() ? typed : draft));
    } else {
      // The delayed save below may not have run yet. A deleted conversation keeps nothing.
      if (!deletedThreadsRef.current.has(from)) localStorageService.saveDraft(from, inputMessage);
      setInputMessage(draft);
    }
    // Data files belong to a conversation too: they never go along into another one.
    filesByThreadRef.current.set(from, attachedDatasets);
    const lastQuestion = localStorageService.getMessages(threadId).filter((m) => m.sender === "user").pop();
    const files = filesByThreadRef.current.get(threadId) ?? lastQuestion?.attachments ?? [];
    setAttachedDatasets((now) => (from === "session_default" && now.length ? now : files));
  }, [threadId]);
  useEffect(() => {
    const t = window.setTimeout(() => localStorageService.saveDraft(draftThreadRef.current, inputMessage), 400);
    return () => window.clearTimeout(t);
  }, [inputMessage]);

  const pickSlashCommand = (c: SlashCommand) => {
    if (c.framework) chooseFramework(c.framework);
    if (c.template) {
      const { text, cursor } = applyTemplate(c.template);
      setComposerText(text, cursor);
    } else {
      setComposerText("");
    }
    setSlashIndex(0);
  };

  const insertLatex = (latex: string, display: boolean) => {
    const el = textareaRef.current;
    const start = el?.selectionStart ?? inputMessage.length;
    const end = el?.selectionEnd ?? inputMessage.length;
    const snippet = display ? `\n$$${latex}$$\n` : `$${latex}$`;
    setComposerText(inputMessage.slice(0, start) + snippet + inputMessage.slice(end), start + snippet.length);
  };

  const lastUserQuestion = (): string => {
    for (let i = messages.length - 1; i >= 0; i--) if (messages[i].sender === "user") return messages[i].content;
    return "";
  };

  // Cards, value links and the palette ask for questions and card toggles through page-wide events.
  const sendRef = useRef(handleSendMessage);
  const setTextRef = useRef(setComposerText);
  useEffect(() => {
    sendRef.current = handleSendMessage;
    setTextRef.current = setComposerText;
  });
  useEffect(
    () =>
      onUi("tribos:ask", ({ text, send }) => {
        if (send) void sendRef.current(text);
        else setTextRef.current(text);
      }),
    []
  );
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
        return;
      }
      if (isTypingTarget(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "[" || e.key === "]") {
        if (document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]')) return; // the cards are behind it
        e.preventDefault();
        emitUi("tribos:cards", { open: e.key === "]" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => {
    const id = pendingScrollRef.current;
    if (!id) return;
    const el = document.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(id)}"]`);
    if (!el) return;
    pendingScrollRef.current = null;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    el.classList.remove("value-flash");
    void el.offsetWidth;
    el.classList.add("value-flash");
  }, [messages]);

  const paletteActions: PaletteAction[] = [
    { id: "new", label: "New chat", keywords: "chat conversation start", shortcut: "Ctrl N", run: () => handleResetSession() },
    { id: "theme", label: theme === "dark" ? "Switch to light theme" : "Switch to dark theme", keywords: "dark light mode appearance", run: () => toggleTheme() },
    {
      id: "web",
      label: isWebSearchEnabled ? "Turn web search off" : "Turn web search on",
      keywords: "internet search literature",
      run: () => setIsWebSearchEnabled((v) => !v),
    },
    { id: "auto", label: "Approach: Auto", hint: "chooses for each question", keywords: "route framework", run: () => chooseFramework("auto") },
    { id: "plan", label: "Approach: Plan & execute", keywords: "route framework planner", run: () => chooseFramework("agentic-plan-execute") },
    { id: "supervisor", label: "Approach: Supervisor", keywords: "route framework specialists", run: () => chooseFramework("multi-agent-supervisor") },
    { id: "debate", label: "Approach: Debate", keywords: "route framework critics", run: () => chooseFramework("multi-agent-debate") },
    { id: "image", label: "Add an image of the question", keywords: "photo picture screenshot upload", run: () => imageInputRef.current?.click() },
    {
      id: "background",
      label: runInBackground ? "Do not run the next question in the background" : "Run the next question in the background",
      keywords: "job queue later",
      run: () => setRunInBackground((v) => !v),
    },
    { id: "model", label: "Choose the AI model", keywords: "provider key llm", run: () => openSettings("model") },
    { id: "formula", label: "Insert a formula", keywords: "latex equation math", shortcut: "Ctrl M", run: () => setLatexOpen(true) },
    { id: "expand", label: "Expand all result cards", keywords: "open show", shortcut: "]", run: () => emitUi("tribos:cards", { open: true }) },
    { id: "collapse", label: "Collapse all result cards", keywords: "close hide", shortcut: "[", run: () => emitUi("tribos:cards", { open: false }) },
    { id: "settings", label: "Open settings", keywords: "preferences history storage", run: () => openSettings() },
    { id: "memory", label: "Open memory", keywords: "remember forget topics", run: () => setShowMemoryVault(true) },
    { id: "tour", label: "Show the tour", keywords: "help introduction tips", run: () => window.dispatchEvent(new Event("tribos:tour")) },
  ];

  const submitComposer = () => {
    if (canSteer) {
      const text = inputMessage.trim();
      if (!text) return;
      setInputMessage("");
      void sendSteer({ id: `steer_${Date.now()}`, text: text.slice(0, 2000), status: "sending" });
      return;
    }
    handleSendMessage();
  };
  const isAgenticFramework = selectedFramework !== ORCHESTRATION_FRAMEWORK;

  const { imageDragActive, droppedFiles, setDroppedFiles, droppedPdfs, setDroppedPdfs, droppedTaken } =
    useFileDrop({ addImages, blocked: canSteer, textareaRef });
  const filePickerRef = useRef<(() => void) | null>(null);

  const skipSearch = () => {
    if (!liveRunId) return;
    setSkipRequested(true);
    skipRunStep(backendUrl, authHeaders, liveRunId).catch(() => setSkipRequested(false));
  };

  const readyProviders = providerList?.providers.filter((p) => p.available || sessionKeys[p.id]) ?? [];
  // The start page: nothing asked yet in this chat.
  const liveAfter = liveAfterId === null ? -1 : messages.findIndex((m) => m.id === liveAfterId);
  const isHome = messages.length === 0 && !(isProcessing && streamingThreadId === activeThreadId);
  const bannerText =
    engineProblem ?? authProblem ?? (keyMissing && !isHome ? (providerList && readyProviders.length === 0 ? "No AI provider is set up yet." : `The selected model needs a key for ${modelInfo.provider_name || modelInfo.provider}.`) : null);

  const settingsSections = pageSettings({
    desktop, theme, toggleTheme, notifyOnFinish, setNotifyOnFinish, showDetails, toggleShowDetails, localStorageStats,
    historyPrefs, changeHistoryPrefs, handleClearAllLocalHistory, modelInfo, modelInUse, noModel, availableModels, chooseModel,
    providerList, readyProviders, sessionKeys, saveProviderKey, providerChanged, backendUrl, authHeaders,
    onKeysChanged: () => setHealthRefresh((n) => n + 1), agentOptions, updateAgentOptions, isAgenticFramework, connectDesktop,
    backendHealth, backendHealthError, authProblem, backendUrlDraft, setBackendUrlDraft, backendUrlError, setBackendUrlError,
    commitBackendUrl, authToken, authTokenDraft, setAuthTokenDraft, updateAuthToken, rememberAuthToken, updateRememberAuthToken,
  });

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "row",
        height: "100vh",
        width: "100vw",
        overflow: "clip",
        backgroundColor: "var(--bg-primary)",
        color: "var(--text-main)",
        transition: "background-color 0.25s ease, color 0.25s ease",
      }}
    >
      <Sidebar
        expanded={sidebar.expanded}
        narrow={sidebar.narrow}
        onToggle={sidebar.toggle}
        onCloseDrawer={sidebar.closeDrawer}
        threads={investigations}
        activeThreadId={projectViewId || research ? "" : activeThreadId}
        streamingThreadId={streamingThreadId}
        projects={projectsApi.projects}
        projectsAvailable={!projectsApi.unavailable}
        activeProjectId={projectViewId}
        onNewChat={() => handleResetSession()}
        onSearch={() => setPaletteOpen(true)}
        onNewProject={() => setProjectDialog({ project: null })}
        onOpenProject={openProject}
        onNewChatInProject={(id) => handleResetSession(id)}
        onOpenSettings={() => openSettings()}
        onOpenMemory={() => setShowMemoryVault(true)}
        memoryCount={memoryBadgeCount(memoryStats)}
        onOpenResearch={() => openResearch(null)}
        researchActive={research !== null}
        panel={sidebarPanel}
        onSelect={(inv) => {
          leavePages(inv.id);
          handleSelectInvestigation(inv);
        }}
        onRename={renameThread}
        onTogglePin={togglePin}
        onMove={moveToProject}
        onExport={exportThread}
        onDelete={handleDeleteInvestigation}
      />

      {/* Main Workspace Stage (Full 100vh) */}
      <main
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          height: "100vh",
          overflow: "clip", // not "hidden": a hidden box can still be scrolled by script and shift the whole layout
          position: "relative",
          minWidth: 0,
        }}
      >
        {/* Main Stage Top Header (Floating, transparent, 52px) */}
        <header
          className="app-topbar"
          data-tauri-drag-region="deep"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            height: "52px",
            minHeight: "52px",
            backgroundColor: "transparent",
            zIndex: 30,
            flexShrink: 0,
          }}
        >
          {/* Left: the open chat */}
          <div style={{ display: "flex", alignItems: "center", gap: "8px", minWidth: 0 }}>
            {sidebar.narrow && (
              <OpenSidebarButton label="Open sidebar" onClick={sidebar.toggle} />
            )}
            {activeProject && !projectViewId && (
              <button type="button" className="topbar-project" onClick={() => setProjectViewId(activeProject.id)} title="Open the project">
                {activeProject.icon ? `${activeProject.icon} ` : ""}{activeProject.name}
              </button>
            )}
            {!isHome && (
              <h1 className="topbar-title">{investigations.find((i) => i.id === activeThreadId)?.title || "New chat"}</h1>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "2px" }}>
            {sidebar.narrow && !isHome && (
              <button type="button" className="icon-btn" onClick={() => handleResetSession()} aria-label="New chat" title="New chat">
                <SquarePen style={{ width: 18, height: 18 }} />
              </button>
            )}
            <JobsPanel
              backendUrl={backendUrl}
              authHeaders={authHeaders}
              refreshKey={`${jobsRefreshKey}:${authToken}`}
              ready={credentialsLoaded && Boolean(backendUrl)}
              onOpen={(job) => void handleOpenJob(job)}
              openDisabled={isProcessing}
            />
            <button type="button" id="theme-toggle-btn" className="icon-btn" onClick={toggleTheme} aria-label="Switch between light and dark"
              title="Switch between light and dark">
              <Sun className="theme-icon-sun" style={{ width: 18, height: 18 }} />
              <Moon className="theme-icon-moon" style={{ width: 18, height: 18 }} />
            </button>
          </div>
        </header>

        {showSettings && (
          <SettingsDialog
            dialogRef={settingsDialogRef}
            sections={settingsSections}
            current={settingsSection}
            onSection={setSettingsSection}
            onClose={() => setShowSettings(false)}
          />
        )}

        {showMemoryVault && (
          <MemoryDialog
            dialogRef={memoryDialogRef}
            stats={memoryStats}
            entities={memoryEntities}
            error={memoryError}
            query={memorySearchQuery}
            results={memorySearchResults}
            searching={isSearchingMemory}
            onQuery={setMemorySearchQuery}
            onSearch={handleSearchMemory}
            onClearResults={() => setMemorySearchResults([])}
            onForgetChat={handleClearCurrentThreadMemory}
            onForgetAll={handleClearAllMemory}
            onClose={() => setShowMemoryVault(false)}
          />
        )}

          {bannerText && (
            <div className="backend-banner" role="alert">
              {bannerText}{" "}
              {engineProblem && engineProblem !== ENGINE_STARTING && (
                <>
                  <button type="button" className="link-btn" disabled={restartingEngine} onClick={() => void restartEngine()}>
                    {restartingEngine ? "Restarting…" : "Restart engine"}
                  </button>{" "}
                </>
              )}
              <button type="button" className="link-btn" onClick={() => openSettings(engineProblem ? "app" : keyMissing ? "model" : "connection")}>
                Open settings
              </button>
            </div>
          )}

          <div className="stage" data-home={isHome}>
          {/* A log: finished messages are announced politely; the live turn is silent until it completes (aria-busy). */}
          <div
            ref={messagesContainerRef}
            onScroll={handleMessagesScroll}
            role="log"
            aria-live="polite"
            aria-relevant="additions"
            aria-label="Conversation"
            aria-busy={isProcessing && streamingThreadId === activeThreadId ? true : undefined}
            className="stage-log"
          >
            {isHome ? (
              <>
                <h1 className="home-title">What do you want to work out?</h1>
                <PluckedString typed={inputMessage.length} />
              </>
            ) : (
              messages.map((msg, idx) => {
                const handoff = streamHandoffRef.current;
                return (
                  <ChatMessage
                    key={msg.id}
                    msg={msg}
                    question={idx > 0 && messages[idx - 1].sender === "user" ? messages[idx - 1].content : undefined}
                    askedFor={previousUserContent(idx)}
                    isLast={idx === messages.length - 1}
                    belowLive={liveAfter >= 0 && idx > liveAfter}
                    busy={isProcessing}
                    showDetails={showDetails}
                    justStreamed={justStreamedIdRef.current === msg.id}
                    handoffText={handoff?.id === msg.id && performance.now() - handoff.at < 1500 ? handoff.text : undefined}
                    onReveal={handleSavedReveal}
                    editing={editingMessageId === msg.id}
                    editorText={unsentEdit?.id === msg.id ? unsentEdit.text : msg.content}
                    onEdit={() => setEditingMessageId(msg.id)}
                    onCancelEdit={() => {
                      setEditingMessageId(null);
                      setUnsentEdit(null);
                    }}
                    onSubmitEdit={(text) => void submitEditedPrompt(msg.id, text)}
                    unanswered={isUnanswered(idx)}
                    onRetry={() => void handleSendMessage(msg.content, messages.slice(0, idx), msg)}
                    onRemove={() => void removeMessage(msg.id)}
                    onResend={() => void handleSendMessage(msg.content, undefined, msg)}
                    onAsk={(text) => void handleSendMessage(text)}
                    onRegenerate={() => void regenerateAnswer(idx)}
                    threadId={activeThreadId || threadId}
                    cardApi={cardApi}
                  />
                );
              })
            )}

            {/* Live turn: same layout as a finished assistant message, so nothing jumps on completion */}
            {isProcessing && streamingThreadId === activeThreadId && (
              <LiveAnswer
                inside={liveAfter >= 0}
                thoughts={liveThoughts}
                reasoning={liveReasoning}
                content={liveContent}
                elapsedSeconds={liveElapsedSeconds}
                answerUi={liveAnswerUi}
                runId={liveRunId}
                approval={liveApproval}
                onApprovalResolved={() => setLiveApproval(null)}
                revised={liveRevised}
                steers={liveSteers}
                onRetrySteer={(n) => void sendSteer(n)}
                skipRequested={skipRequested}
                onSkipSearch={skipSearch}
                shownRef={liveShownRef}
                onReveal={handleLiveReveal}
                backendUrl={backendUrl}
                authHeaders={authHeaders}
              />
            )}

            {/* Bottom spacer for clean scroll padding */}
            {!isHome && <div style={{ minHeight: "24px", height: "24px", order: 3 }} />}
            <div ref={chatEndRef} style={{ order: 3 }} />
          </div>

          {/* Composer */}
          <div className="composer-dock">
            {isHome && keyMissing && providerList && (
              <ConnectModel providers={providerList.providers.filter((p) => p.needs_key && p.models.length > 0)} desktop={desktop}
                onSave={saveProviderKey} onMore={() => openSettings("model")} />
            )}
            <form
              className="composer"
              data-steering={canSteer || undefined}
              onDragOver={(e) => {
                if (Array.from(e.dataTransfer.items).some((it) => it.kind === "file" && (it.type.startsWith("image/") || it.type === "application/pdf"))) {
                  e.preventDefault();
                }
              }}
              onDrop={(e) => {
                const files = Array.from(e.dataTransfer.files).filter(isAcceptedImage);
                // The page takes data files, and asks how a PDF is meant.
                if (!files.length || files.length < e.dataTransfer.files.length || files.some(isPdf) || canSteer) return;
                e.preventDefault();
                addImages(files);
              }}
              onSubmit={(e) => {
                e.preventDefault();
                submitComposer();
              }}
            >
              <ComposerAttachmentChips
                attached={attachedDatasets}
                onRemove={(id) => setAttachedDatasets((a) => a.filter((x) => x.id !== id))}
              />
              {slashQuery(inputMessage) !== null && !canSteer && (
                <SlashMenu
                  query={slashQuery(inputMessage) ?? ""}
                  active={slashIndex}
                  onPick={pickSlashCommand}
                  onHover={setSlashIndex}
                />
              )}
              {latexOpen && <LatexInsert onInsert={insertLatex} onClose={() => setLatexOpen(false)} />}
              <ComposerImages
                images={composerImages}
                onRemove={removeImage}
                onEdit={(key, edit) => void editImage(key, edit)}
                onChangeText={(key, text) =>
                  setComposerImages((prev) => prev.map((i) => (i.key === key ? { ...i, text } : i)))
                }
              />
              <textarea
                ref={textareaRef}
                value={inputMessage}
                onChange={(e) => {
                  setInputMessage(e.target.value);
                  setSlashIndex(0);
                }}
                onPaste={(e) => {
                  const files = Array.from(e.clipboardData.files).filter(isAcceptedImage);
                  if (!files.length || canSteer) return;
                  e.preventDefault();
                  addImages(files);
                }}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing) return; // Enter picks a character in an input method, it does not send
                  const slash = slashQuery(inputMessage);
                  const commands = slash !== null ? matchingCommands(slash) : [];
                  if (commands.length) {
                    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                      e.preventDefault();
                      const step = e.key === "ArrowDown" ? 1 : -1;
                      setSlashIndex((i) => (i + step + commands.length) % commands.length);
                      return;
                    }
                    if (e.key === "Enter" || e.key === "Tab") {
                      e.preventDefault();
                      pickSlashCommand(commands[Math.min(slashIndex, commands.length - 1)]);
                      return;
                    }
                    if (e.key === "Escape") {
                      e.preventDefault();
                      setComposerText("");
                      return;
                    }
                  }
                  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "m") {
                    e.preventDefault();
                    setLatexOpen((o) => !o);
                    return;
                  }
                  // An empty composer recalls the last question for editing (like a shell's history).
                  if (e.key === "ArrowUp" && !inputMessage && !canSteer) {
                    const last = lastUserQuestion();
                    if (last) {
                      e.preventDefault();
                      setComposerText(last);
                    }
                    return;
                  }
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submitComposer();
                  }
                }}
                aria-label={canSteer ? "Guidance for the running agent" : "Research question"}
                placeholder={
                  canSteer
                    ? "Guide this answer, for example: use the exact solution, not the approximation"
                    : liveHere
                      ? stoppingRun
                        ? "Stopping the run…"
                        : "Write your next question while this one finishes"
                      : "Ask a question, paste a photo of a problem, or type / for commands"
                }
                rows={1}
                style={{
                  width: "100%",
                  minHeight: "var(--composer-min)",
                  maxHeight: "240px",
                  backgroundColor: "transparent",
                  border: "none",
                  outline: "none",
                  color: "var(--text-main)",
                  lineHeight: "1.6",
                  padding: "2px 2px",
                  resize: "none",
                  fontFamily: "var(--font-sans)",
                  overflowY: "auto",
                  boxSizing: "border-box",
                  display: "block",
                }}
              />

              {!canSteer && inputMessage.trim() && (
                <div className="composer-assist">
                  <RoutePreviewChip
                    text={inputMessage}
                    enabled={selectedFramework === "auto"}
                    backendUrl={backendUrl}
                    authHeaders={authHeaders}
                  />
                  <UnitHintsRow text={inputMessage} />
                </div>
              )}
              {!canSteer && droppedPdfs.length > 0 && (
                <p className="composer-missing-file" role="status">
                  {droppedPdfs.length === 1 ? `What is ${droppedPdfs[0].name}?` : `What are these ${droppedPdfs.length} PDF files?`}
                  <button type="button" className="link-btn" onClick={() => { setDroppedFiles((waiting) => [...waiting, ...droppedPdfs]); setDroppedPdfs([]); }}>
                    {droppedPdfs.length === 1 ? "A document to read" : "Documents to read"}
                  </button>
                  <button type="button" className="link-btn" onClick={() => { addImages(droppedPdfs); setDroppedPdfs([]); }}>
                    {droppedPdfs.length === 1 ? "A picture of my question" : "Pictures of my question"}
                  </button>
                  <button type="button" className="link-btn" onClick={() => setDroppedPdfs([])}>Cancel</button>
                </p>
              )}
              {!canSteer && !droppedPdfs.length && !composerImages.length && mentionsMissingFile(inputMessage, attachedDatasets.length) && (
                <p className="composer-missing-file" role="status">
                  Your question mentions a file, but none is attached.
                  <button type="button" className="link-btn" onClick={() => filePickerRef.current?.()}>Attach a file</button>
                </p>
              )}
              <div className="composer-toolbar">
                <div className="composer-tools">
                  <ComposerAddMenu
                    attached={attachedDatasets}
                    dropped={droppedFiles[0] ?? null}
                    onDroppedTaken={droppedTaken}
                    pickerRef={filePickerRef}
                    onAttach={(a) => setAttachedDatasets((p) => (p.some((x) => x.id === a.id) ? p : [...p, a].slice(0, 5)))}
                    onDeleted={(id) => setAttachedDatasets((p) => p.filter((x) => x.id !== id))}
                    onUpdated={(a) => setAttachedDatasets((p) => p.map((x) => (x.id === a.id ? a : x)))}
                    backendUrl={backendUrl}
                    authHeaders={authHeaders}
                    filesDisabled={isProcessing}
                    onPickImages={() => imageInputRef.current?.click()}
                    imagesDisabled={canSteer || composerImages.length >= MAX_IMAGES}
                    background={runInBackground}
                    onBackground={setRunInBackground}
                  />
                  <input
                    ref={imageInputRef}
                    type="file"
                    accept={IMAGE_ACCEPT}
                    multiple
                    hidden
                    onChange={(e) => {
                      addImages(Array.from(e.target.files ?? []));
                      e.target.value = "";
                    }}
                  />

                  <button
                    type="button"
                    className="composer-pill"
                    data-active={isWebSearchEnabled}
                    aria-pressed={isWebSearchEnabled}
                    onClick={() => setIsWebSearchEnabled((prev) => !prev)}
                    title={isWebSearchEnabled ? "Papers and the web are searched. Click to turn off" : "Search papers and the web for this question"}
                    aria-label={`Toggle web search, currently ${isWebSearchEnabled ? "enabled" : "disabled"}`}
                  >
                    <Globe aria-hidden="true" />
                    <span className="composer-pill-label">Search</span>
                  </button>

                  {/* Chosen in the "+" menu; shown only while it is on. */}
                  {runInBackground && (
                    <button
                      type="button"
                      className="composer-pill composer-pill-background"
                      data-active="true"
                      onClick={() => setRunInBackground(false)}
                      title="The next question runs in the background. Click to turn off"
                      aria-label="The next question runs in the background. Turn off"
                    >
                      <Clock aria-hidden="true" />
                      <span className="composer-pill-label">Background</span>
                      <X className="composer-pill-off" aria-hidden="true" />
                    </button>
                  )}
                </div>

                <div className="composer-settings">
                  <ChatGPTEffortControl
                    effortLevel={agentOptions.effort_level || "medium"}
                    onEffortChange={(lvl) => updateAgentOptions({ ...agentOptions, effort_level: lvl })}
                    selectedFramework={selectedFramework}
                    onFrameworkChange={chooseFramework}
                    frameworkOptions={frameworkOptions}
                    onOpenGuide={() => setIsFrameworkGuideOpen(true)}
                    model={noModel ? "" : modelLabel(modelInfo ?? { id: modelInUse })}
                    onOpenModel={() => openSettings("model")}
                  />

                  {canSteer && inputMessage.trim() && (
                    <button type="submit" className="send-btn" aria-label="Send guidance to the running agent" title="Steer the run">
                      <Navigation style={{ width: 17, height: 17 }} />
                    </button>
                  )}
                  {/* Only the chat that runs shows Stop: in another one it would end that answer by mistake. */}
                  {liveHere ? (
                    <button
                      type="button"
                      className="send-btn send-btn-stop"
                      onClick={handleStopRun}
                      aria-label={stoppingRun ? "Stopping; click again to stop immediately" : "Stop the run"}
                      title={
                        stoppingRun
                          ? "Stopping… click again to stop immediately"
                          : liveRunId
                            ? replacing ? "Stop the run and bring back the chat as it was" : "Stop the run and keep the partial answer"
                            : "Stop"
                      }
                      data-stopping={stoppingRun || undefined}
                    >
                      {stoppingRun ? (
                        <Loader2 className="spin" style={{ width: 13, height: 13 }} />
                      ) : (
                        <Square style={{ width: 11, height: 11 }} fill="currentColor" />
                      )}
                    </button>
                  ) : (
                    <button
                      type="submit"
                      className="send-btn"
                      disabled={
                        isProcessing ||
                        composerImages.some((i) => i.status === "reading") ||
                        (!inputMessage.trim() && imageContext(composerImages) === undefined)
                      }
                      aria-label="Send question"
                      title={isProcessing ? "Wait for the answer in the other chat" : composerImages.some((i) => i.status === "reading") ? "Reading the image…" : "Send"}
                    >
                      <Send style={{ width: 18, height: 18 }} />
                    </button>
                  )}
                </div>
              </div>
            </form>
            {storageNotice && (
              <p className="composer-footnote storage-notice" role="status">
                {storageNotice.message}{" "}
                <button type="button" className="storage-notice-dismiss" onClick={() => setStorageNotice(null)}>
                  Dismiss
                </button>
              </p>
            )}
            {canSteer && (
              <p className="composer-footnote" role="status">
                What you send now guides this answer. {replacing ? "Stop brings the chat back as it was." : "Stop keeps the part already written."}
              </p>
            )}
            {isProcessing && streamingThreadId !== activeThreadId && (
              <p className="composer-footnote" role="status">
                A question is still running in another chat. Its answer is saved there.{" "}
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => {
                    const inv = investigations.find((i) => i.id === streamingThreadId);
                    if (inv) handleSelectInvestigation(inv);
                  }}
                >
                  Show it
                </button>
              </p>
            )}
            {!canSteer && !isHome && (
              <p className="composer-footnote">Each answer says what was checked. Check the sources yourself before you act on it.</p>
            )}
          </div>
          {isHome && (
            <div className="home-below">
              <HomeExamples onPick={(q) => setComposerText(q)} onPhoto={() => imageInputRef.current?.click()} />
            </div>
          )}
          </div>
        </main>
        <CodePanel />
        {research && (
          <div style={{ position: "fixed", inset: 0, left: sidebar.narrow ? 0 : sidebar.expanded ? sidebarPanel.width : 60, top: 0,
            background: "var(--bg-primary)", zIndex: 36, display: "flex" }}>
            <ResearchProjects
              backendUrl={backendUrl}
              authHeaders={authHeaders}
              model={modelInUse}
              projectId={research.id}
              onOpenProject={(id) => openResearch(id)}
              onOpenRoute={(route) => openRoute(route, true)}
              onClose={() => closeResearch()}
            />
          </div>
        )}
        {projectView && (
          <div data-tauri-drag-region style={{ position: "fixed", inset: 0, left: sidebar.narrow ? 0 : sidebar.expanded ? sidebarPanel.width : 60, top: 0,
            paddingTop: "var(--window-bar, 0px)", background: "var(--bg-primary)", zIndex: 35, overflowY: "auto", display: "flex" }}>
            <ProjectView
              key={projectView.id}
              project={projectView}
              backendUrl={backendUrl}
              auth={projectsApi.auth}
              threads={investigations}
              onOpenChat={(inv) => {
                setProjectViewId(null);
                handleSelectInvestigation(inv);
              }}
              onNewChat={() => handleResetSession(projectView.id)}
              onEdit={() => setProjectDialog({ project: projectView })}
              onUpdate={(patch) => projectsApi.update(projectView.id, patch)}
              onDelete={async (keepChats) => {
                await projectsApi.remove(projectView.id);
                const before = localStorageService.getInvestigations().map((i) => i.id);
                localStorageService.removeProject(projectView.id, keepChats);
                const left = localStorageService.getInvestigations();
                for (const id of before) if (!left.some((i) => i.id === id)) deletedThreadsRef.current.add(id);
                setInvestigations(left);
                stopDeletedRun();
                if (deletedThreadsRef.current.has(activeThreadId)) leaveDeletedChat();
                setProjectViewId(null);
              }}
              onLeft={() => {
                void projectsApi.refresh();
                setProjectViewId(null);
              }}
              onClose={() => setProjectViewId(null)}
            />
          </div>
        )}
        {projectDialog && (
          <ProjectDialog
            project={projectDialog.project}
            onClose={() => setProjectDialog(null)}
            onSave={async (input) => {
              if (projectDialog.project) return projectsApi.update(projectDialog.project.id, input);
              const created = await projectsApi.create(input);
              openProject(created.id);
              return created;
            }}
          />
        )}
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          actions={paletteActions}
          investigations={investigations}
          search={(q) => localStorageService.searchHistory(q)}
          onOpenThread={openThreadFromPalette}
          projects={projectsApi.projects}
          onOpenProject={openProject}
        />
        <FirstRunTour />
        {imageDragActive && (
          <div className="image-drop-overlay" aria-hidden="true">
            <div className="image-drop-target">
              <ImagePlus style={{ width: 26, height: 26 }} />
              <span className="image-drop-title">Drop the file to add it to your question</span>
              <span className="image-drop-hint">Pictures and PDF, or data: CSV, Excel, HDF5, MAT</span>
            </div>
          </div>
        )}
        <FrameworkGuide
          open={isFrameworkGuideOpen}
          options={frameworkOptions}
          selected={selectedFramework}
          onSelect={chooseFramework}
          onClose={() => setIsFrameworkGuideOpen(false)}
        />
    </div>
  );
}
