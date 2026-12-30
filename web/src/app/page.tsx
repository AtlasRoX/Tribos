"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  Clock,
  Cpu,
  GitBranch,
  Hourglass,
  Globe,
  Info,
  Loader2,
  MessagesSquare,
  Network,
  Workflow,
  RefreshCw,
  Navigation,
  Send,
  Route,
  Square,
  SquarePen,
  Sun,
  Moon,
  ImagePlus,
  SkipForward,
  X,
} from "lucide-react";
import { MarkdownRenderer } from "@/components/MarkdownRenderer";
import { SmoothMarkdown } from "@/components/SmoothMarkdown";
import { ThinkingProcess } from "@/components/ThinkingProcess";
import { AnswerTrust, TaskStatusNotice, VerificationNotice, stripVerificationBanner } from "@/components/VerificationNotice";
import { MessageArtifacts } from "@/components/MessageArtifacts";
import { AnswerActions, PromptActions, PromptEditor, UnansweredNotice } from "@/components/MessageActions";
import { FrameworkGuide } from "@/components/FrameworkMenu";
import { ChatGPTEffortControl } from "@/components/ChatGPTEffortControl";
import { ComposerAddMenu } from "@/components/ComposerAddMenu";
import { ComposerAttachmentChips } from "@/components/ComposerAttachmentChips";
import { MessageAttachmentChips } from "@/components/MessageAttachmentChips";
import { ComposerImages, MessageImages } from "@/components/ComposerImages";
import { expectedSeconds, recordDuration, remainingText } from "@/lib/routeTiming";
import { linkedValuesFrom } from "@/lib/mathInteractions";
import { mentionsMissingFile } from "@/lib/missingFile";
import { emitUi, isTypingTarget, onUi } from "@/lib/uiEvents";
import { CommandPalette, type PaletteAction } from "@/components/CommandPalette";
import { AnswerToc } from "@/components/AnswerToc";
import { FirstRunTour } from "@/components/FirstRunTour";
import { finishNoticeEnabled, noticeFinished, setFinishNotice } from "@/lib/finishNotice";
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
import {
  DEFAULT_IMAGE_QUESTION,
  IMAGE_ACCEPT,
  MAX_IMAGES,
  imageContext,
  isAcceptedImage,
  makeThumbnail,
  precheckImage,
  readImage,
  cropImage,
  rotateImage,
  sentImages,
  type ComposerImage,
} from "@/services/visionService";
import { messageImageContext } from "@/components/questionInputs";
import { AgentOptionsSettings } from "@/components/agentic/AgentOptionsSettings";
import { JobsPanel } from "@/components/agentic/JobsPanel";
import { jobTitle } from "@/lib/jobList";
import { CodePanel } from "@/components/CodePanel";
import { ResearchProjects } from "@/components/campaigns/ResearchProjects";
import { FilesStrip, type AnswerFile } from "@/components/FilesStrip";
import { parseRoute, showRoute, type AppRoute } from "@/lib/appRoute";
import { DESKTOP_HISTORY_KEY, desktopBackend, engineIsSlow, isDesktop, restartDesktopBackend, setDesktopKey } from "@/lib/desktop";
import { DesktopEngine, DesktopKeys } from "@/components/DesktopSettings";
import { ProviderSettings } from "@/components/providers/ProviderSettings";
import { ConnectModel, HomeExamples } from "@/components/home/HomeStart";
import { PluckedString } from "@/components/home/PluckedString";
import { MemoryDialog } from "@/components/settings/MemoryDialog";
import { Segmented, SettingRow, SettingsDialog, SwitchRow, type SettingsSection } from "@/components/settings/SettingsDialog";
import settingsStyles from "@/components/settings/Settings.module.css";
import { jobQuestion } from "@/lib/jobs";
import { JOB_NOTE_AGENT, finishedJobAnswer, jobAnswer, jobPlace, keepsJobAnswer, mayReplace, quoted, replacedTurns, replacesTurns, withJobMessage } from "@/lib/chatTurns";
import { changeHistory } from "@/lib/historyChange";
import { pushAlert } from "@/lib/alerts";
import { damagedFileAlerts } from "@/lib/healthNotices";
import { useJobAlerts } from "@/hooks/useJobAlerts";
import { askConfirm } from "@/lib/confirm";
import { ApprovalCard, ClarificationChips, SteeringNotes, type SteerNote } from "@/components/agentic/LiveRunControls";
import { ProjectDialog } from "@/components/projects/ProjectDialog";
import { ProjectView } from "@/components/projects/ProjectView";
import { Sidebar } from "@/components/sidebar/Sidebar";
import { OpenSidebarButton } from "@/components/sidebar/OpenSidebarButton";
import { useProjects } from "@/hooks/useProjects";
import { useSidebarState } from "@/hooks/useSidebarState";
import { usePanelWidth } from "@/hooks/usePanelWidth";
import { useThreads } from "@/hooks/useThreads";
import {
  DEFAULT_HISTORY_PREFS,
  localStorageService,
  type HistoryMode,
  type HistoryPrefs,
  type InvestigationItem,
  type StorageNotice,
} from "@/services/localStorageService";
import { JobFailedError, cancelRun, createJob, fetchConversationTitle, fetchFrameworks, getJob, normalizeAgentOptions, skipRunStep, steerRun, streamJobEvents, toAgentOptions } from "@/services/agentService";
import { ApiContext } from "@/components/ApiContext";
import { ApiError, apiFetch, errorMessage, errorStatus, jsonInit, readSseEvents, requestJson, type RequestOptions } from "@/services/apiClient";
import { ArtifactRenderFallback, ErrorBoundary, MessageRenderFallback } from "@/components/ErrorBoundary";
import { useFocusTrap } from "@/lib/useFocusTrap";
import { stepAfterDraft } from "@/lib/liveStep";
import { generateDynamicTitle, plainMath } from "@/lib/dynamicTitle";
import { normalizeThoughtAgents } from "@/lib/legacyNames";
import { DEFAULT_MODEL_ID, migrateSavedModel } from "@/lib/modelMigration";
import { activeModel, isUsable, keyFor, modelAfterSetup, modelGroups, modelLabel, NO_KEYS, type SessionKeys } from "@/lib/models";
import { checkKey, fetchProviders, type AiProvider, type ProviderList } from "@/services/providerService";
import { finalizeThoughts, mergeThought } from "@/components/agentic/thoughts";
import { renderableAnswer, resolveAnswer } from "@/lib/assistantAnswer";
import { parseAnswerUi, type AnswerUi } from "@/lib/genui";
import { AnswerUiPanel } from "@/components/genui/GenUI";
import { memoryBadgeCount } from "@/lib/memoryVault";
import { Message, ThoughtStep, FrameworkOption } from "@/types/chat";
import type { MessageAttachment } from "@/types/datasets";
import type { AgentOptionsSettings as AgentOptionsState, FrameworkInfo, JobSummary, PendingApproval, Project } from "@/types/agentic";
import type {
  BackendHealth,
  ChatResult,
  MemoryEntitiesResponse,
  MemoryEntity,
  MemorySearchResponse,
  MemorySearchResult,
  MemoryStats,
  ModelInfo,
  ModelsResponse,
  StreamEvent,
} from "@/types/api";

const ORCHESTRATION_FRAMEWORK = "authoritative-react-compiler";
// The API's default when TRIBOS_DEFAULT_FRAMEWORK is unset: Auto routing (docs/agentic/auto-routing.md).
const FALLBACK_DEFAULT_FRAMEWORK = "auto";

// Every framework the backend implements; descriptions are replaced by /api/frameworks when it answers.
const FRAMEWORK_OPTIONS: FrameworkOption[] = [
  {
    id: "auto",
    title: "Auto",
    thinkingBadge: "Auto routing",
    badgeColor: "var(--domain-sky)",
    icon: Route,
    description:
      "Reads each question and picks the best architecture for it, then brings in critics to debate the draft when the evidence conflicts or the question is safety-critical.",
    available: true,
    recommended: true,
  },
  {
    id: "agentic-plan-execute",
    title: "Plan & Execute",
    thinkingBadge: "Agentic Planner",
    badgeColor: "var(--domain-violet)",
    icon: Workflow,
    description:
      "Breaks complex questions into steps, runs search & analysis tools in parallel, and double-checks claims against counter-evidence for maximum accuracy.",
    available: true,
  },
  {
    id: "multi-agent-supervisor",
    title: "Supervisor",
    thinkingBadge: "Supervisor",
    badgeColor: "var(--domain-sky)",
    icon: Network,
    description:
      "A central manager coordinates and delegates tasks to domain specialists (symbolic math, computation, simulation, reference data, literature).",
    available: true,
  },
  {
    id: "multi-agent-swarm",
    title: "Swarm",
    thinkingBadge: "Decentralized Swarm",
    badgeColor: "var(--nvidia-green)",
    icon: GitBranch,
    description:
      "Specialist agents collaborate peer-to-peer, handing control directly to each other until the question is answered.",
    available: true,
  },
  {
    id: "multi-agent-debate",
    title: "Debate",
    thinkingBadge: "Debate",
    badgeColor: "var(--domain-s2)",
    icon: MessagesSquare,
    description:
      "Multiple agents cross-examine and challenge each other's reasoning and evidence to eliminate bias and ensure rigorous conclusions.",
    available: true,
  },
  {
    id: "authoritative-react-compiler",
    title: "Classic Pipeline",
    thinkingBadge: "Authoritative Supervisor",
    badgeColor: "var(--accent-strong)",
    icon: Cpu,
    description:
      "A fixed, predictable 6-stage workflow that systematically gathers evidence, runs simulations, and audits findings.",
    available: true,
  },
];

const FRAMEWORK_LABEL: Record<string, string> = {
  auto: "Auto",
  "authoritative-react-compiler": "Classic pipeline",
  "agentic-plan-execute": "Plan & execute",
  "multi-agent-supervisor": "Multi-agent supervisor",
  "multi-agent-swarm": "Multi-agent swarm",
  "multi-agent-debate": "Multi-agent debate",
  "conversational-direct": "Direct reply",
};

const AUTH_TOKEN_STORAGE_KEY = "tribos-auth-token";
const BACKEND_URL_STORAGE_KEY = "tribos-backend-url";
const SHOW_DETAILS_KEY = "tribos-show-research-details";
const ENGINE_STARTING = "The Tribos engine is still starting. After an update this can take a few minutes.";

/** The port of a backend URL, for the "start it with uvicorn --port N" hint (8000 when the URL names none). */
function backendPort(url: string): string {
  try {
    const u = new URL(url);
    return u.port || (u.protocol === "https:" ? "443" : "80");
  } catch {
    return "8000";
  }
}
const DEFAULT_MODEL = process.env.NEXT_PUBLIC_DEFAULT_MODEL || DEFAULT_MODEL_ID;

/** The models on offer and the one the server uses by default. */
async function readModels(backendUrl: string, signal?: AbortSignal): Promise<{ models: ModelInfo[]; fallback: string }> {
  const data = await requestJson<ModelsResponse | null>(`${backendUrl}/api/models`, { signal });
  const models = Array.isArray(data?.models) ? data.models : [];
  return {
    models: models.filter((m): m is ModelInfo => !!m && typeof m === "object" && typeof (m as { id?: unknown }).id === "string"),
    fallback: typeof data?.default === "string" ? data.default : "",
  };
}

/** A note or an answer as one line of plain text for an alert. */
function plainNote(note: string): string {
  const text = note.replace(/^>[ \t]?/gm, "").replace(/⚠️|\*\*|`/g, "").replace(/\s+/g, " ").trim();
  return text.length > 400 ? `${text.slice(0, 400).trimEnd()}…` : text;
}

/** A backend base URL the user typed, normalized, or null when it is not an http(s) URL. */
function parseBackendUrl(value: string): string | null {
  try {
    const url = new URL(value.trim());
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.origin + url.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

/** "about 2 min left" for a live run, from the approach its route step names ("Chose Direct workflow"). */
/** True while the literature or web search step of a live run is still running. */
const isPdf = (f: File) => f.type === "application/pdf" || /\.pdf$/i.test(f.name);

/** The server's own "error" event in a chat stream: its reason for ending the answer, not a dropped connection. */
class StreamServerError extends Error {
  name = "StreamServerError";
}

function searchRunning(thoughts: ThoughtStep[]): boolean {
  return thoughts.some(
    (t) => t.status === "running" && /archivon|websurfer|web search|literature/i.test(`${t.agent || ""} ${t.id || ""} ${t.title || ""}`)
  );
}

function liveRemaining(thoughts: ThoughtStep[], elapsed: number): string | null {
  const route = thoughts.find((t) => typeof t.title === "string" && t.title.startsWith("Chose "));
  return route ? remainingText(expectedSeconds(String(route.title).slice(6)), elapsed) : null;
}

export default function TribosAssistant() {
  const [messages, setMessages] = useState<Message[]>([]);

  const [inputMessage, setInputMessage] = useState("");
  // Datasets attached to the next question; they stay attached after sending until removed.
  const [attachedDatasets, setAttachedDatasets] = useState<MessageAttachment[]>([]);
  // Question images: each is read into text on the server and reviewed before sending (visionService).
  const [composerImages, setComposerImages] = useState<ComposerImage[]>([]);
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
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  // Memory Vault State
  const [showMemoryVault, setShowMemoryVault] = useState(false);
  // The research view (null: closed; id null: the list and new-project form). Mirrored in the URL: /research[/<id>].
  const [research, setResearch] = useState<{ id: string | null } | null>(null);
  const routeReadyRef = useRef(false);
  const [memoryStats, setMemoryStats] = useState<MemoryStats | null>(null);
  const [memoryEntities, setMemoryEntities] = useState<MemoryEntity[]>([]);
  const [memorySearchQuery, setMemorySearchQuery] = useState("");
  const [memorySearchResults, setMemorySearchResults] = useState<MemorySearchResult[]>([]);
  const [isSearchingMemory, setIsSearchingMemory] = useState(false);
  const [memoryError, setMemoryError] = useState<string | null>(null);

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

  /** "<what> (status N)." for an HTTP failure, "<what>: <reason>." for a network failure. */
  const describeFailure = (what: string, err: unknown): string =>
    err instanceof ApiError && err.status > 0 ? `${what} (status ${err.status}).` : `${what}: ${errorMessage(err, "backend unreachable")}.`;

  const fetchMemoryVault = async () => {
    const [stats, entities] = await Promise.allSettled([
      requestJson<MemoryStats | null>(`${backendUrl}/api/memory/stats`, { headers: authHeaders() }, pageApi),
      requestJson<MemoryEntitiesResponse | null>(`${backendUrl}/api/memory/entities`, { headers: authHeaders() }, pageApi),
    ]);
    if (stats.status === "fulfilled") setMemoryStats(stats.value);
    if (entities.status === "fulfilled") setMemoryEntities(entities.value?.entities || []);
    const failed = stats.status === "rejected" ? stats.reason : entities.status === "rejected" ? entities.reason : null;
    setMemoryError(failed ? describeFailure("Memory could not be loaded", failed) : null);
  };

  useEffect(() => {
    if (!credentialsLoaded || !backendUrl) return; // the address and the token are not known yet
    fetchMemoryVault();
  }, [backendUrl, authToken, credentialsLoaded]);

  useEffect(() => {
    if (showMemoryVault) {
      fetchMemoryVault();
    }
  }, [showMemoryVault]);

  const handleSearchMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!memorySearchQuery.trim()) return;
    setIsSearchingMemory(true);
    try {
      const data = await requestJson<MemorySearchResponse | null>(
        `${backendUrl}/api/memory/search`,
        jsonInit("POST", { query: memorySearchQuery }, authHeaders),
        pageApi
      );
      setMemorySearchResults(data?.results || []);
      setMemoryError(null);
    } catch (err: unknown) {
      setMemoryError(describeFailure("Memory search failed", err));
    } finally {
      setIsSearchingMemory(false);
    }
  };

  /** Deletes one thread's server-side memory; returns whether the server confirmed it. */
  const deleteServerThreadMemory = async (id: string): Promise<boolean> => {
    try {
      await apiFetch(`${backendUrl}/api/memory/thread/${encodeURIComponent(id)}`, { method: "DELETE", headers: authHeaders() }, pageApi);
      return true;
    } catch (err: unknown) {
      setMemoryError(describeFailure("This chat was not forgotten", err));
      return false;
    }
  };

  const handleClearCurrentThreadMemory = async () => {
    if (!(await askConfirm({ title: "Forget what Tribos remembers from this chat?", detail: "This cannot be undone. The chat itself stays.", confirmLabel: "Forget this chat" }))) return;
    if (!(await deleteServerThreadMemory(threadId))) return; // reading the memory again would clear the message
    setMemoryError(null);
    pushAlert({ tone: "success", title: "This chat was forgotten" });
    fetchMemoryVault();
  };

  const handleClearAllMemory = async () => {
    if (!(await askConfirm({ title: "Forget everything Tribos remembers?", detail: "This cannot be undone. Your chats stay.", confirmLabel: "Forget everything" }))) return;
    try {
      await apiFetch(`${backendUrl}/api/memory/clear`, { method: "DELETE", headers: authHeaders() }, pageApi);
      setMemorySearchResults([]);
      setMemoryError(null);
      pushAlert({ tone: "success", title: "Tribos has forgotten everything" });
      fetchMemoryVault();
    } catch (err: unknown) {
      setMemoryError(describeFailure("Memory was not cleared", err));
    }
  };

  // Sync theme with localStorage & document root
  useEffect(() => {
    try {
      const active = (document.documentElement.getAttribute("data-theme") as "dark" | "light") ||
        (localStorage.getItem("tribos-theme") as "dark" | "light") ||
        "dark";
      setTheme(active);
    } catch {
      // Fallback
    }
  }, []);

  const toggleTheme = () => {
    const current = (document.documentElement.getAttribute("data-theme") as "dark" | "light") || theme;
    const nextTheme = current === "dark" ? "light" : "dark";
    setTheme(nextTheme);
    try {
      localStorage.setItem("tribos-theme", nextTheme);
    } catch {
      // ignore storage error
    }
    document.documentElement.classList.remove("light", "dark");
    document.documentElement.classList.add(nextTheme);
    document.documentElement.setAttribute("data-theme", nextTheme);
  };

  // Live thinking state during active streaming
  const [liveThoughts, setLiveThoughts] = useState<ThoughtStep[]>([]);
  const [liveStartTime, setLiveStartTime] = useState<number | null>(null);
  const [liveElapsedSeconds, setLiveElapsedSeconds] = useState<number>(0);
  // Streamed tokens accumulate in refs and are flushed to state at most once per animation frame.
  const [liveReasoning, setLiveReasoning] = useState("");
  const [liveContent, setLiveContent] = useState("");
  // The results panel computed before drafting (answer_ui event): shown above the live answer, so the final
  // message, which renders the same panel, does not push the text down when it replaces the live view.
  const [liveAnswerUi, setLiveAnswerUi] = useState<AnswerUi | null>(null);
  const liveReasoningRef = useRef("");
  const liveContentRef = useRef("");
  const liveFlushRef = useRef<number | null>(null);
  // After a content_reset the old answer stays on screen until the replacement arrives (no blank flash).
  const liveResetPendingRef = useRef(false);
  // What the smooth reveal has on screen; handed to the saved message so it finishes from there.
  const liveShownRef = useRef("");
  const streamHandoffRef = useRef<{ id: string; text: string; at: number } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  // Agentic run of the streaming answer: run id (run_control event), a pending approval, and whether the
  // agent rewrote the answer after new evidence (content_reset reason "agent_round").
  const [liveRunId, setLiveRunId] = useState<string | null>(null);
  const liveRunIdRef = useRef<string | null>(null);
  const [liveApproval, setLiveApproval] = useState<PendingApproval | null>(null);
  const [liveRevised, setLiveRevised] = useState(false);
  const liveRevisedRef = useRef(false);
  // Guidance typed into the composer while an agentic run streams, and a graceful stop in flight.
  const [liveSteers, setLiveSteers] = useState<SteerNote[]>([]);
  const [stoppingRun, setStoppingRun] = useState(false);
  const isNearBottomRef = useRef(true);
  const justStreamedIdRef = useRef<string | null>(null);
  const activeRunSessionRef = useRef<number>(0);
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  // A changed question that got no answer: its text is in the editor again, over the question as it was.
  const [unsentEdit, setUnsentEdit] = useState<{ id: string; text: string } | null>(null);
  // A question asked again shows without the turns it replaces; the saved chat keeps them until the answer arrives.
  const replacingRef = useRef<{ threadId: string; shown: Message[] } | null>(null);
  const [replacing, setReplacing] = useState(false);
  // The user pressed Stop: what the run still sends does not replace earlier turns.
  const stopAskedRef = useRef(false);
  // A background job's live answer stands below its own question: the message it follows, when others come after it.
  const [liveAfterId, setLiveAfterId] = useState<string | null>(null);
  const liveInsideRef = useRef(false);
  const showLiveAfter = (id: string | null) => {
    liveInsideRef.current = id !== null;
    setLiveAfterId(id);
  };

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

  // Live timer tick during processing
  useEffect(() => {
    let interval: NodeJS.Timeout | null = null;
    if (isProcessing && liveStartTime) {
      interval = setInterval(() => {
        setLiveElapsedSeconds(Math.round(((Date.now() - liveStartTime) / 1000) * 10) / 10);
      }, 100);
    } else {
      setLiveElapsedSeconds(0);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [isProcessing, liveStartTime]);

  const flushLiveText = () => {
    liveFlushRef.current = null;
    setLiveReasoning(liveReasoningRef.current);
    if (!liveResetPendingRef.current) setLiveContent(liveContentRef.current);
  };

  const scheduleLiveFlush = () => {
    if (liveFlushRef.current === null) {
      liveFlushRef.current = requestAnimationFrame(flushLiveText);
    }
  };

  const resetLiveState = () => {
    if (liveFlushRef.current !== null) {
      cancelAnimationFrame(liveFlushRef.current);
      liveFlushRef.current = null;
    }
    liveReasoningRef.current = "";
    liveContentRef.current = "";
    liveResetPendingRef.current = false;
    liveShownRef.current = "";
    setLiveThoughts([]);
    setLiveReasoning("");
    setLiveContent("");
    setLiveAnswerUi(null);
    liveRunIdRef.current = null;
    liveRevisedRef.current = false;
    setLiveRunId(null);
    setLiveApproval(null);
    setLiveRevised(false);
    setLiveSteers([]);
    setStoppingRun(false);
    showLiveAfter(null);
  };

  // Only agent labels are renamed; titles and text stay exactly as the server sent them (LOG-31).
  const sanitizeThoughts = (thoughts: ThoughtStep[]): ThoughtStep[] => normalizeThoughtAgents(thoughts);

  // Instant local title for a new conversation; refineConversationTitleAsync replaces it with the server's.
  const conversationTitle = (text: string, max = 52) => generateDynamicTitle(text, max);

  /** Refines the conversation title via background AI endpoint without blocking user interaction */
  const refineConversationTitleAsync = (targetThreadId: string, queryText: string, modelToUse?: string) => {
    if (!queryText.trim() || !targetThreadId) return;
    void fetchConversationTitle(backendUrl, authHeaders, queryText, modelToUse || undefined, keyFor(availableModels, modelToUse ?? "", sessionKeys))
      .then((res) => {
        if (res?.title) {
          const updated = localStorageService.updateInvestigationTitle(targetThreadId, plainMath(res.title).trim(), false);
          if (updated) {
            setInvestigations(localStorageService.getInvestigations());
            refreshLocalStorageStats();
          }
        }
      })
      .catch(() => {
        // Fallback dynamic title is already set instantly
      });
  };

  const nowTimestamp = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  const buildAssistantMessage = (res: ChatResult, model: string): Message => {
    // UI-009: an empty or missing answer is a failure, never a fabricated "completed" line.
    const answer = resolveAnswer(res);
    const routeLabel = res.execution_artifacts?.framework_routing?.label;
    if (routeLabel && typeof res.duration_seconds === "number") recordDuration(routeLabel, res.duration_seconds);
    noticeFinished(
      "Your answer is ready",
      String(answer.content || "").replace(/[#*$`>|]/g, "").replace(/\s+/g, " ").trim(),
      Number(res.duration_seconds) || 0
    );
    return {
      id: `ast_${Date.now()}`,
      sender: "assistant",
      content: answer.content,
      agent: "Tribos Orchestrator",
      model: res.model_used || model,
      steps: res.steps || [],
      // The run is done: a step the backend left "running" must not spin forever.
      thoughts: finalizeThoughts(sanitizeThoughts(res.thoughts || [])),
      reasoning: res.reasoning || "",
      selected_agents: res.selected_agents || [],
      duration_seconds: res.duration_seconds,
      verification_report: res.verification_report,
      task_status: answer.task_status,
      framework_used: res.framework_used || undefined,
      execution_artifacts: res.execution_artifacts,
      citations: res.citations && Object.keys(res.citations.entries || {}).length ? res.citations : undefined,
      run_manifest: res.run_manifest || undefined,
      query_context: res.query_context || undefined,
      run_id: liveRunIdRef.current || (res.execution_artifacts?.agent_run?.run_id as string | undefined) || undefined,
      answer_revised: liveRevisedRef.current || undefined,
      timestamp: nowTimestamp(),
    };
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

  /**
   * Saves an answer to the thread it was asked in. The view only changes if that thread is still on
   * screen: switching investigations mid-run must not paint the old thread into the new one.
   */
  const saveAnswer = (assistantMessage: Message, allMessages: Message[], forThreadId: string, title?: string) => {
    if (deletedThreadsRef.current.has(forThreadId)) return; // saving would bring the deleted chat back
    // The answer was already on screen while streaming; don't replay the entrance animation.
    if (liveContentRef.current) {
      justStreamedIdRef.current = assistantMessage.id;
      // The saved message picks up the reveal where the live view left it and finishes it smoothly.
      streamHandoffRef.current = { id: assistantMessage.id, text: liveShownRef.current, at: performance.now() };
    }
    localStorageService.saveMessages(forThreadId, allMessages, title);
    if (activeThreadIdRef.current === forThreadId) {
      // An answer above later turns is brought into view; at the end of the chat the view follows it by itself.
      if (allMessages[allMessages.length - 1] !== assistantMessage) {
        isNearBottomRef.current = false;
        pendingScrollRef.current = assistantMessage.id;
      }
      setMessages(allMessages);
    }
    setInvestigations(localStorageService.getInvestigations());
    refreshLocalStorageStats();
  };
  const appendAssistantMessage = (assistantMessage: Message, baseMessages: Message[], forThreadId: string, title?: string) =>
    saveAnswer(assistantMessage, [...baseMessages, assistantMessage], forThreadId, title);

  const handleStopGenerating = () => {
    abortRef.current?.abort();
  };

  /**
   * Stop button: an agentic run is cancelled on the server so the partial answer is kept; a second click,
   * a failed cancel, or a run without a run id drops the connection instead.
   */
  const handleStopRun = () => {
    const runId = liveRunIdRef.current;
    stopAskedRef.current = true;
    if (!runId || stoppingRun) {
      handleStopGenerating();
      return;
    }
    setStoppingRun(true);
    cancelRun(backendUrl, authHeaders, runId).catch(() => handleStopGenerating());
  };

  const sendSteer = async (note: SteerNote) => {
    const runId = liveRunIdRef.current;
    if (!runId) return;
    setLiveSteers((prev) => [...prev.filter((n) => n.id !== note.id), { ...note, status: "sending" }]);
    let status: SteerNote["status"] = "sent";
    try {
      await steerRun(backendUrl, authHeaders, runId, note.text);
    } catch {
      status = "failed";
    }
    setLiveSteers((prev) => prev.map((n) => (n.id === note.id ? { ...n, status } : n)));
  };

  /**
   * Handler for one stream event (chat stream or a background job's event log). Thoughts accumulate in
   * `accumulatedThoughts`; the final result is passed to onDone; an error event throws.
   */
  const createStreamEventHandler = (
    accumulatedThoughts: ThoughtStep[],
    onDone: (result: ChatResult | null | undefined) => void,
    sessionId?: number
  ) => (event: unknown) => {
    if (typeof sessionId === "number" && activeRunSessionRef.current !== sessionId) return;
    const parsed = event as StreamEvent | null;
    switch (parsed?.type) {
      case "thought": {
        const [th] = sanitizeThoughts([parsed.data]);
        const idx = th.id ? accumulatedThoughts.findIndex((t) => t.id === th.id) : -1;
        // A late or replayed "running" update never reopens a step that already finished.
        if (idx >= 0) accumulatedThoughts[idx] = mergeThought(accumulatedThoughts[idx], th);
        else accumulatedThoughts.push(th);
        setLiveThoughts([...accumulatedThoughts]);
        break;
      }
      case "reasoning_delta":
        liveReasoningRef.current += parsed.delta || "";
        scheduleLiveFlush();
        break;
      case "content_delta":
        liveContentRef.current += parsed.delta || "";
        liveResetPendingRef.current = false;
        scheduleLiveFlush();
        break;
      case "answer_ui":
        setLiveAnswerUi(parseAnswerUi(parsed.ui));
        break;
      case "content_reset":
        liveContentRef.current = "";
        liveResetPendingRef.current = true;
        if (parsed.reason === "agent_round") {
          liveRevisedRef.current = true;
          setLiveRevised(true);
        }
        scheduleLiveFlush();
        break;
      case "run_control":
        if (typeof parsed.run_id === "string" && parsed.run_id) {
          liveRunIdRef.current = parsed.run_id;
          setLiveRunId(parsed.run_id);
        }
        break;
      case "approval_request":
        if (typeof parsed.approval_id === "string" && parsed.approval_id) {
          const runId = typeof parsed.run_id === "string" && parsed.run_id ? parsed.run_id : liveRunIdRef.current;
          if (runId) setLiveApproval({ ...parsed, type: "approval_request", run_id: runId, received_at: Date.now() });
        }
        break;
      case "done":
        setLiveApproval(null);
        onDone(parsed.result);
        break;
      case "error":
        throw new StreamServerError(parsed.detail || "The orchestrator reported an error.");
    }
  };

  const newClientRequestId = (): string =>
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `req_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;

  /** The request body for a chat or job; a chat in a project sends its project_id (instructions, files, memory). */
  const buildRequestPayload = (
    text: string,
    sendThreadId: string,
    sendModel: string,
    datasets: MessageAttachment[],
    images: { name: string; text: string }[] | undefined
  ): Record<string, unknown> => {
    const body: Record<string, unknown> = {
      message: text,
      thread_id: sendThreadId,
      model: sendModel || undefined,
      enable_web_search: isWebSearchEnabled,
      api_key: keyFor(availableModels, sendModel, sessionKeys),
      dataset_ids: datasets.length ? datasets.map((d) => d.id) : undefined,
      image_context: images,
      framework: selectedFramework,
      // UI-021: one id per question, reused by the JSON fallback retry. The server answers 409 for an id whose first
      // request is still running, so a retry after a dropped stream never starts a second run (LOG-38).
      client_request_id: newClientRequestId(),
      // The effort level applies to every framework, the classic pipeline included (LOG-34); the classic pipeline has
      // no plan, critics or budget, so it gets only the effort level.
      agent_options:
        selectedFramework === ORCHESTRATION_FRAMEWORK ? { effort_level: agentOptions.effort_level || "medium" } : toAgentOptions(agentOptions),
    };
    if (activeProjectId) body.project_id = activeProjectId;
    return body;
  };

  /**
   * Asks a question: the composer's, or `textToSend`. A question asked again (`source`) goes out with its own files and
   * images, and the files attached since; text and images waiting in the composer are neither sent with it nor cleared.
   */
  const handleSendMessage = async (textToSend?: string, baseOverride?: Message[], source?: Message) => {
    if (!textToSend && composerImages.some((i) => i.status === "reading")) return; // wait until every image has been read
    const withImages = !textToSend && imageContext(composerImages) !== undefined;
    const text = textToSend || inputMessage || (withImages ? DEFAULT_IMAGE_QUESTION : "");
    if (!text.trim()) return;
    if (isProcessing) {
      if (textToSend && !inputMessage.trim()) setComposerText(textToSend); // a request from a card or a section
      pushAlert({ tone: "info", title: "An answer is still being written", detail: "Send this when it is finished." });
      return;
    }
    if (runInBackground && !textToSend) {
      void handleSubmitJob(text);
      return;
    }
    const sendThreadId = threadId;
    deletedThreadsRef.current.delete(sendThreadId);
    stopAskedRef.current = false;
    const sendModel = modelInUse;
    // A file attached after the question (its chip is in the composer) goes along when the question is asked again.
    const datasets = source
      ? [...(source.attachments ?? []), ...attachedDatasets].filter((d, i, all) => all.findIndex((x) => x.id === d.id) === i).slice(0, 5)
      : attachedDatasets;
    const images = source ? source.images : withImages ? sentImages(composerImages) : undefined;

    const userMessage: Message = {
      id: `usr_${Date.now()}`,
      sender: "user",
      content: text,
      attachments: datasets.length ? [...datasets] : undefined,
      images: images?.length ? images : undefined,
      timestamp: nowTimestamp(),
    };

    const currentMessages = [...(baseOverride ?? messages), userMessage];
    setMessages(currentMessages);
    const dynamicTitle = conversationTitle(text);
    // Asked again: the chat stays saved as it is, and comes back when no new answer arrives.
    const previous = baseOverride && replacesTurns(messages, baseOverride.length) ? messages : null;
    setReplacing(previous !== null);
    if (previous) {
      replacingRef.current = { threadId: sendThreadId, shown: currentMessages };
    } else {
      localStorageService.saveMessages(sendThreadId, currentMessages, dynamicTitle);
      setInvestigations(localStorageService.getInvestigations());
      refreshLocalStorageStats();
      refineConversationTitleAsync(sendThreadId, text, sendModel);
    }

    if (!textToSend) setInputMessage("");
    const startedAt = Date.now();
    const runSessionId = ++activeRunSessionRef.current;
    setIsProcessing(true);
    setStreamingThreadId(sendThreadId);
    resetLiveState();
    setLiveStartTime(startedAt);
    isNearBottomRef.current = true;

    const controller = new AbortController();
    abortRef.current = controller;
    const accumulatedThoughts: ThoughtStep[] = [];
    let streamOpened = false;

    const requestBody = JSON.stringify(
      buildRequestPayload(text, sendThreadId, sendModel, datasets, source ? messageImageContext(source.images) : withImages ? imageContext(composerImages) : undefined)
    );
    if (withImages) clearComposerImages();
    // A reload ends the run and its answer is lost (a background job goes on): the browser asks first.
    const beforeUnload = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", beforeUnload);
    document.documentElement.setAttribute("data-answering", ""); // the window's close button asks first

    const systemMessage = (content: string): Message => ({
      id: `err_${Date.now()}`,
      sender: "assistant",
      content,
      agent: "System",
      model: sendModel,
      steps: [],
      thoughts: [],
      selected_agents: [],
      timestamp: nowTimestamp(),
    });

    /** No new answer: the turns it was to replace are shown again, and a changed question is back in its editor. */
    const restorePrevious = (before: Message[], note: string, stopped = stopAskedRef.current || controller.signal.aborted) => {
      if (deletedThreadsRef.current.has(sendThreadId)) return; // there is no chat to go back to
      const edited = source !== undefined && text !== source.content;
      if (edited) {
        setUnsentEdit({ id: source.id, text });
        setEditingMessageId(source.id);
      }
      if (activeThreadIdRef.current === sendThreadId) {
        if (source) {
          isNearBottomRef.current = false; // back to the question that was asked again, not to the end of the chat
          pendingScrollRef.current = source.id;
        }
        setMessages(before);
      }
      pushAlert({
        tone: stopped ? "info" : "error",
        title: "No new answer: your chat is as it was before",
        detail: `${edited ? "Your changed question is still in its editor. " : ""}${stopped ? "You stopped the new answer before it was finished." : plainNote(note)}`,
      });
    };
    const reportFailure = (note: string) => {
      if (previous) restorePrevious(previous, note);
      else appendAssistantMessage(systemMessage(note), currentMessages, sendThreadId);
    };
    const showAnswer = (result: ChatResult) => {
      const answer = resolveAnswer(result);
      if (previous && (stopAskedRef.current || !mayReplace(answer))) {
        const status = answer.task_status?.task_status;
        const note = status === "needs_input"
          ? `Tribos asked back: ${answer.content} Add this to your question and send it again.`
          : answer.task_status?.reason || answer.content;
        restorePrevious(previous, note, stopAskedRef.current || status === "cancelled");
        return;
      }
      appendAssistantMessage(buildAssistantMessage(result, sendModel), currentMessages, sendThreadId, previous ? dynamicTitle : undefined);
      if (previous) refineConversationTitleAsync(sendThreadId, text, sendModel);
    };

    try {
      // An HTTP answer is final (auth, validation, rate limit, server error): the JSON endpoint would say the same.
      const response = await apiFetch(
        `${backendUrl}/api/chat/stream`,
        { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }), body: requestBody, signal: controller.signal },
        { ...pageApi, style: "detailed" }
      );
      if (!response.body) throw new Error("The streaming response had no body");
      streamOpened = true;

      let finalResult: ChatResult | null = null;
      const handleEvent = createStreamEventHandler(
        accumulatedThoughts,
        (result) => {
          finalResult = result ?? null;
        },
        runSessionId
      );
      // Heartbeat comments (": ping") keep the stall timer alive; a silent connection throws "Connection stalled".
      await readSseEvents(response.body, (ev) => {
        handleEvent(ev);
        return !!finalResult;
      });

      if (!finalResult) {
        throw new Error("The connection closed before the answer finished.");
      }
      showAnswer(finalResult);
    } catch (err: unknown) {
      const aborted = controller.signal.aborted;
      if (err instanceof ApiError && err.status > 0) {
        reportFailure(`> ⚠️ **Request not accepted.** ${err.message}`);
      } else if (!streamOpened && !aborted && err instanceof TypeError) {
        // Only a network failure (fetch TypeError, e.g. a proxy that blocks streaming) retries the JSON endpoint once.
        try {
          const result = await requestJson<ChatResult | null>(
            `${backendUrl}/api/chat`,
            { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }), body: requestBody, signal: controller.signal },
            { ...pageApi, style: "detailed" }
          );
          showAnswer(result ?? {});
        } catch (jsonErr: unknown) {
          if (controller.signal.aborted) {
            reportFailure("> Stopped before the answer started.");
          } else if (jsonErr instanceof ApiError && jsonErr.status === 409) {
            // LOG-38: the server is still answering the first request (same client_request_id) and refused to start a
            // second run. Its answer cannot be reattached to this page; the question is not run twice.
            reportFailure(
              "> ⚠️ **The connection to the answer was lost.** The server is still working on this question from the " +
                "first attempt, so it was not started again. Wait for it to finish, then ask again. Long questions can run " +
                "as background jobs (**Run in the background**, in the **+** menu), which you can reopen from **Jobs** after a dropped connection."
            );
          } else if (jsonErr instanceof ApiError && jsonErr.status > 0) {
            reportFailure(`> ⚠️ **Request not accepted.** ${jsonErr.message}`);
          } else {
            // Honest error handling without fabricating simulated outputs
            reportFailure(
              (desktop
                ? "> ⚠️ **The Tribos engine is not answering.**\n>\n"
                : `> ⚠️ **Tribos backend unreachable** at \`${backendUrl}\`.\n>\n`) +
                `> ${errorMessage(jsonErr) || errorMessage(err) || "The server is offline, unreachable, or timed out"}.\n>\n` +
                (desktop
                  ? "> Choose **Restart engine** in Settings, then send your question again."
                  : `> Start it with \`uvicorn app.backend.main:app --port ${backendPort(backendUrl)}\`, or change the ` +
                    "backend URL in Settings, then send your question again.")
            );
          }
        }
      } else {
        // The run started: keep what already arrived instead of discarding the work.
        const partial = liveContentRef.current.trim();
        const note = aborted
          ? partial
            ? "> Stopped. The answer above is incomplete and was not verified."
            : "> Stopped before the answer started."
          : `> ⚠️ **The answer stopped early**: ${errorMessage(err, "connection lost")}`;
        // Half an answer never replaces the turns before it, also when the user stopped it there.
        if (previous) restorePrevious(previous, note);
        else appendAssistantMessage(
          {
            id: `ast_${Date.now()}`,
            sender: "assistant",
            content: partial ? `${partial}\n\n${note}` : note,
            agent: "Tribos Orchestrator",
            model: sendModel,
            steps: [],
            thoughts: sanitizeThoughts(accumulatedThoughts).map((th) =>
              th.status === "running" ? { ...th, status: "error", text: aborted ? "Stopped" : "Interrupted" } : th
            ),
            reasoning: liveReasoningRef.current,
            selected_agents: [],
            duration_seconds: Math.round((Date.now() - startedAt) / 100) / 10,
            task_status: {
              task_status: aborted ? "cancelled" : "failed",
              reason: aborted
                ? "Stopped by you before the answer finished."
                : err instanceof StreamServerError
                  ? err.message
                  : "The connection ended before the answer finished.",
            },
            timestamp: nowTimestamp(),
          },
          currentMessages,
          sendThreadId
        );
      }
    } finally {
      window.removeEventListener("beforeunload", beforeUnload);
      document.documentElement.removeAttribute("data-answering");
      replacingRef.current = null;
      setReplacing(false);
      abortRef.current = null;
      setIsProcessing(false);
      setStreamingThreadId(null);
      resetLiveState();
    }
  };

  /** The background job last shown as a live answer: its end is seen on screen and needs no alert, unless the user left it. */
  const followedJobRef = useRef<string | null>(null);
  useJobAlerts({
    backendUrl,
    authHeaders,
    refreshKey: `${jobsRefreshKey}:${authToken}`,
    onOpen: (job) => (job.job_id === followedJobRef.current ? undefined : () => void handleOpenJob(job)),
  });

  /** Queues the question as a background job (POST /api/jobs); the answer is read later from the Jobs panel. */
  const handleSubmitJob = async (text: string) => {
    const sendThreadId = threadId;
    deletedThreadsRef.current.delete(sendThreadId);
    const sendModel = modelInUse;
    const withImages = imageContext(composerImages) !== undefined;
    const userMessage: Message = {
      id: `usr_${Date.now()}`,
      sender: "user",
      content: text,
      attachments: attachedDatasets.length ? [...attachedDatasets] : undefined,
      images: withImages ? sentImages(composerImages) : undefined,
      timestamp: nowTimestamp(),
    };
    const currentMessages = [...messages, userMessage];
    setMessages(currentMessages);
    const dynamicTitle = conversationTitle(text);
    localStorageService.saveMessages(sendThreadId, currentMessages, dynamicTitle);
    setInvestigations(localStorageService.getInvestigations());
    refreshLocalStorageStats();
    refineConversationTitleAsync(sendThreadId, text, sendModel);
    setInputMessage("");
    if (textareaRef.current) textareaRef.current.style.height = "28px";
    isNearBottomRef.current = true;

    let content: string;
    let jobId: string | undefined;
    try {
      const payload = buildRequestPayload(text, sendThreadId, sendModel, attachedDatasets, imageContext(composerImages));
      if (withImages) clearComposerImages();
      const res = await createJob(backendUrl, authHeaders, payload);
      jobId = res.job_id;
      // A repeated client_request_id returns the job the first submission created (duplicate: true), never a second one.
      content =
        (res.duplicate
          ? `> This question is already queued as background job \`${res.job_id}\`; it was not started again. `
          : `> Queued as background job \`${res.job_id}\`. ${
              desktop
                ? "It goes on while you use other chats. Closing Tribos stops it; you can resume it from **Jobs** after the next start. "
                : "It keeps running on the server, even if you close this tab. "}`) +
        "Open it from **Jobs** to follow it live or to read the answer.";
      setJobsRefreshKey((k) => k + 1);
    } catch (err: unknown) {
      const status = errorStatus(err);
      if (status === 401 || status === 403) setAuthProblem("The API rejected the access token. Set it in Settings, under Connection.");
      content =
        status === 409
          ? "> ⚠️ **Background job not started again.** The server is still storing the first submission of this question; open it from **Jobs** in a moment."
          : `> ⚠️ **Background job not started.** ${errorMessage(err, "The backend did not accept the job.")}`;
    }
    appendAssistantMessage(
      {
        id: `job_${Date.now()}`,
        sender: "assistant",
        content,
        agent: JOB_NOTE_AGENT,
        model: sendModel,
        steps: [],
        thoughts: [],
        selected_agents: [],
        job_id: jobId,
        timestamp: nowTimestamp(),
      },
      currentMessages,
      sendThreadId
    );
  };

  /** Reattaches to a background job's event log (replay, then follow) and renders it as a live answer. */
  const handleOpenJob = async (job: JobSummary) => {
    if (isProcessing) {
      pushAlert({ tone: "info", title: "An answer is still being written", detail: "Open the background job from Jobs when it is finished." });
      return;
    }
    // UI-014: a job's answer belongs to the investigation it was asked in (its server memory is that thread's), not to
    // whatever investigation is on screen. Switch to it, creating its record if this browser no longer has it.
    const jobThreadId = typeof job.request?.thread_id === "string" && job.request.thread_id ? job.request.thread_id : threadId;
    const sendThreadId = jobThreadId;
    deletedThreadsRef.current.delete(sendThreadId);
    leavePages(sendThreadId);
    const sendModel = (typeof job.request?.model === "string" && job.request.model) || modelInUse;
    // The typed text without image transcriptions (LOG-37); older servers only store `message`.
    const question = jobQuestion(job);
    let baseMessages = sendThreadId === threadId ? [...messages] : localStorageService.getMessages(sendThreadId);
    // The chat already holds this answer: show it, never add it again. Copies that an older version added go.
    const shown = finishedJobAnswer(baseMessages, job);
    if (shown) {
      const once = withJobMessage(baseMessages, shown, question);
      if (once.length !== baseMessages.length) {
        localStorageService.saveMessages(sendThreadId, once);
        if (sendThreadId === threadId) {
          isNearBottomRef.current = false;
          pendingScrollRef.current = shown.id;
          setMessages(once);
          return;
        }
      }
      openThreadFromPalette(sendThreadId, shown.id);
      return;
    }
    followedJobRef.current = job.job_id;
    if (sendThreadId !== threadId) {
      if (!localStorageService.getInvestigations().some((i) => i.id === sendThreadId)) {
        const now = new Date().toISOString();
        localStorageService.saveInvestigation({
          id: sendThreadId,
          title: conversationTitle(jobTitle(job)),
          createdAt: now,
          updatedAt: now,
          messageCount: 0,
          preview: "Background job",
        });
      }
      activeThreadIdRef.current = sendThreadId;
      setActiveThreadId(sendThreadId);
      setThreadId(sendThreadId);
      localStorageService.setActiveThreadId(sendThreadId);
      setMessages(baseMessages);
      setInvestigations(localStorageService.getInvestigations());
    }
    if (question && !baseMessages.some((m) => m.job_id === job.job_id || (m.sender === "user" && m.content === question))) {
      baseMessages = [...baseMessages, { id: `usr_${Date.now()}`, sender: "user", content: question, timestamp: nowTimestamp() }];
      setMessages(baseMessages);
      localStorageService.saveMessages(sendThreadId, baseMessages, conversationTitle(jobTitle(job)));
      setInvestigations(localStorageService.getInvestigations());
    }

    const startedAt = Date.now();
    const runSessionId = ++activeRunSessionRef.current;
    setIsProcessing(true);
    setStreamingThreadId(sendThreadId);
    resetLiveState();
    setLiveStartTime(startedAt);
    // The live answer stands below its own question, also when others were asked since.
    const place = jobPlace(baseMessages, job.job_id, question);
    const above = baseMessages[place.replace ? place.index : place.index - 1];
    const inside = above !== undefined && above !== baseMessages[baseMessages.length - 1];
    showLiveAfter(inside ? above.id : null);
    isNearBottomRef.current = !inside;
    if (inside) {
      pendingScrollRef.current = above.id;
      setMessages([...baseMessages]);
    }
    const controller = new AbortController();
    abortRef.current = controller;
    const accumulatedThoughts: ThoughtStep[] = [];
    let finalResult: ChatResult | null = null;
    let doneSeen = false;

    try {
      const handleEvent = createStreamEventHandler(
        accumulatedThoughts,
        (result) => {
          doneSeen = true;
          finalResult = result ?? null;
        },
        runSessionId
      );
      // Replay from the start (the live view was just reset); a dropped connection resumes from the last seq.
      // The stream ends after the newest run: the log of a resumed job also holds the answer of the run that was stopped.
      await streamJobEvents(
        backendUrl,
        authHeaders,
        job.job_id,
        0,
        (ev) => {
          const e = ev as { type?: string; resumed?: boolean } | null;
          if (e?.type === "job" && e.resumed && activeRunSessionRef.current === runSessionId) {
            doneSeen = false;
            finalResult = null;
            accumulatedThoughts.length = 0;
            resetLiveState();
            showLiveAfter(inside ? above.id : null);
          }
          handleEvent(ev);
        },
        controller.signal
      );
      if (!finalResult && doneSeen) {
        // The done event may not repeat the result; the job record holds it.
        const record = await getJob(backendUrl, authHeaders, job.job_id, controller.signal).catch(() => null);
        finalResult = (record?.result as ChatResult | null | undefined) ?? null;
      }
      if (!finalResult) throw new Error("The job's event stream ended before the answer finished.");
      const result = resolveAnswer(finalResult);
      if (keepsJobAnswer(baseMessages, job.job_id, result)) {
        const stopped = result.task_status?.task_status === "cancelled";
        pushAlert({ tone: stopped ? "info" : "error", title: "The earlier answer of this job is kept", detail: plainNote(result.task_status?.reason || result.content) });
        return;
      }
      const answer: Message = { ...buildAssistantMessage(finalResult, sendModel), job_id: job.job_id };
      saveAnswer(answer, withJobMessage(baseMessages, answer, question), sendThreadId);
    } catch (err: unknown) {
      const aborted = controller.signal.aborted;
      const partial = liveContentRef.current.trim();
      if (aborted) followedJobRef.current = null;
      if (deletedThreadsRef.current.has(sendThreadId)) return; // nothing to put a note in
      // The job's own error event (LOG-35): the server's reason, not a dropped connection.
      const jobFailed = !aborted && err instanceof JobFailedError ? err : null;
      const note = aborted
        ? "> Detached from the background job; it goes on. Open it again from **Jobs**."
        : jobFailed
          ? jobFailed.cancelled
            ? `> The background job was cancelled. ${jobFailed.message}`
            : `> ⚠️ **The background job failed**: ${jobFailed.message}`
          : `> ⚠️ **Could not follow the background job**: ${errorMessage(err, "connection lost")}`;
      if (jobAnswer(baseMessages, job.job_id)) {
        // An answer of an earlier run of this job stays: a note says less than it.
        pushAlert({ tone: aborted ? "info" : "error", title: "The earlier answer of this job is kept", detail: plainNote(note) });
        return;
      }
      const jobNote: Message = {
        id: `ast_${Date.now()}`,
        sender: "assistant",
        content: partial ? `${partial}\n\n${note}` : note,
        agent: JOB_NOTE_AGENT,
        model: sendModel,
        steps: [],
        thoughts: sanitizeThoughts(accumulatedThoughts).map((th) =>
          th.status === "running" ? { ...th, status: "error", text: aborted ? "Detached" : "Interrupted" } : th
        ),
        reasoning: liveReasoningRef.current,
        selected_agents: [],
        duration_seconds: Math.round((Date.now() - startedAt) / 100) / 10,
        job_id: job.job_id,
        // Detaching leaves the job running on the server; any other failure means no answer was shown (UI-014).
        task_status: aborted
          ? undefined
          : jobFailed
            ? { task_status: jobFailed.cancelled ? "cancelled" : "failed", reason: jobFailed.message }
            : { task_status: "failed", reason: `Could not follow the background job: ${errorMessage(err, "connection lost")}` },
        timestamp: nowTimestamp(),
      };
      saveAnswer(jobNote, withJobMessage(baseMessages, jobNote, question), sendThreadId);
    } finally {
      abortRef.current = null;
      setIsProcessing(false);
      setStreamingThreadId(null);
      resetLiveState();
      setJobsRefreshKey((k) => k + 1);
    }
  };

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
  /** Adds images to the question and reads each one into text on the server. */
  const addImages = (files: File[]) => {
    const room = MAX_IMAGES - composerImages.length;
    const picked = files.filter(isAcceptedImage).slice(0, Math.max(0, room));
    const left = files.filter((f) => !picked.includes(f));
    if (left.length) {
      pushAlert({
        tone: "error",
        title: left.length === 1 ? `${left[0].name} was not added` : `${left.length} files were not added`,
        detail: left.some(isAcceptedImage) ? `A question takes at most ${MAX_IMAGES} images.` : "Use a PNG, JPEG, WebP, BMP or TIFF image, or a PDF.",
      });
    }
    for (const file of picked) {
      const problem = precheckImage(file);
      const key = `img_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const name =
        file.name && file.name !== "image.png"
          ? file.name
          : `pasted-${new Date().toISOString().slice(11, 19).replace(/:/g, "")}.png`;
      const item: ComposerImage = {
        key,
        name,
        kind: file.type === "application/pdf" ? "pdf" : "image",
        file,
        previewUrl: URL.createObjectURL(file),
        thumbUrl: "",
        status: problem ? "error" : "reading",
        text: "",
        error: problem ?? undefined,
      };
      setComposerImages((prev) => [...prev, item]);
      const patch = (p: Partial<ComposerImage>) =>
        setComposerImages((prev) => prev.map((i) => (i.key === key ? { ...i, ...p } : i)));
      void makeThumbnail(file).then((thumbUrl) => patch({ thumbUrl }));
      if (item.kind === "image") void makeThumbnail(file, 1400).then((viewUrl) => patch({ viewUrl }));
      if (problem) continue;
      readImage(backendUrl, authHeaders, file, { onStatus: noteAuthStatus })
        .then((reading) => patch({ status: "ready", reading, text: reading.text }))
        .catch((err: unknown) => patch({ status: "error", error: err instanceof Error ? err.message : String(err) }));
    }
  };

  /** Rotates or crops an attached image in the browser and reads the result again. */
  const editImage = async (key: string, edit: { rotate: true } | { crop: { x: number; y: number; w: number; h: number } }) => {
    const current = composerImages.find((i) => i.key === key);
    if (!current?.file || current.kind === "pdf") return;
    const file = "rotate" in edit ? await rotateImage(current.file) : await cropImage(current.file, edit.crop);
    const previewUrl = URL.createObjectURL(file);
    URL.revokeObjectURL(current.previewUrl);
    const patch = (p: Partial<ComposerImage>) =>
      setComposerImages((prev) => prev.map((i) => (i.key === key ? { ...i, ...p } : i)));
    patch({ file, previewUrl, status: "reading", reading: undefined, text: "", error: undefined });
    void makeThumbnail(file).then((thumbUrl) => patch({ thumbUrl }));
    void makeThumbnail(file, 1400).then((viewUrl) => patch({ viewUrl }));
    readImage(backendUrl, authHeaders, file, { onStatus: noteAuthStatus })
      .then((reading) => patch({ status: "ready", reading, text: reading.text }))
      .catch((err: unknown) => patch({ status: "error", error: err instanceof Error ? err.message : String(err) }));
  };

  const removeImage = (key: string) =>
    setComposerImages((prev) => {
      const gone = prev.find((i) => i.key === key);
      if (gone) URL.revokeObjectURL(gone.previewUrl);
      return prev.filter((i) => i.key !== key);
    });

  const clearComposerImages = () =>
    setComposerImages((prev) => {
      prev.forEach((i) => URL.revokeObjectURL(i.previewUrl));
      return [];
    });

  useEffect(() => {
    if (!isProcessing) setSkipRequested(false);
  }, [isProcessing]);

  // Unsent text is kept per conversation and comes back when the conversation is opened again.
  const draftThreadRef = useRef(threadId);
  const deletedThreadsRef = useRef(new Set<string>());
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

  // Images can be dropped anywhere on the page and pasted while focus is outside the composer; the latest addImages
  // is read through a ref so the window listeners are installed once.
  const addImagesRef = useRef(addImages);
  const imageInputBlockedRef = useRef(canSteer);
  useEffect(() => {
    addImagesRef.current = addImages;
    imageInputBlockedRef.current = canSteer;
  });
  const [imageDragActive, setImageDragActive] = useState(false);
  // Dropped data files, taken one after the other: each has its own form.
  const [droppedFiles, setDroppedFiles] = useState<File[]>([]);
  const droppedTaken = useCallback(() => setDroppedFiles((files) => files.slice(1)), []);
  // A dropped PDF is a paper to read or a scanned problem: only the user knows, and the two are read differently.
  const [droppedPdfs, setDroppedPdfs] = useState<File[]>([]);
  const filePickerRef = useRef<(() => void) | null>(null);
  useEffect(() => {
    let depth = 0;
    // Any file: Windows gives a CSV the type of Excel and an HDF5 file none, so the name decides after the drop.
    const hasFile = (e: DragEvent) => Array.from(e.dataTransfer?.items ?? []).some((it) => it.kind === "file");
    const onEnter = (e: DragEvent) => {
      if (!hasFile(e) || imageInputBlockedRef.current) return;
      depth += 1;
      setImageDragActive(true);
    };
    const onOver = (e: DragEvent) => {
      if (hasFile(e)) e.preventDefault(); // also while blocked: the browser would open the file instead
    };
    const onLeave = () => {
      depth = Math.max(0, depth - 1);
      if (!depth) setImageDragActive(false);
    };
    const onDrop = (e: DragEvent) => {
      depth = 0;
      setImageDragActive(false);
      if (e.defaultPrevented) return; // the composer handled it
      const dropped = Array.from(e.dataTransfer?.files ?? []);
      if (!dropped.length) return;
      e.preventDefault();
      if (imageInputBlockedRef.current) {
        pushAlert({ tone: "info", title: "An answer is still being written", detail: "Add the file when it is finished." });
        return;
      }
      const files = dropped.filter((f) => isAcceptedImage(f) && !isPdf(f));
      if (files.length) addImagesRef.current(files);
      setDroppedPdfs(dropped.filter(isPdf));
      const data = dropped.filter((f) => !isAcceptedImage(f) && !isPdf(f));
      if (data.length) setDroppedFiles((waiting) => [...waiting, ...data]);
      textareaRef.current?.focus();
    };
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.closest("input, textarea, [contenteditable='true']") || imageInputBlockedRef.current)) return;
      const files = Array.from(e.clipboardData?.files ?? []).filter(isAcceptedImage);
      if (!files.length) return;
      e.preventDefault();
      addImagesRef.current(files);
      textareaRef.current?.focus();
    };
    window.addEventListener("dragenter", onEnter);
    window.addEventListener("dragover", onOver);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("drop", onDrop);
    document.addEventListener("paste", onPaste);
    return () => {
      window.removeEventListener("dragenter", onEnter);
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("drop", onDrop);
      document.removeEventListener("paste", onPaste);
    };
  }, []);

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

  const connectionStatus = (
    <SettingRow
      label="Status"
      hint={
        <span aria-live="polite">
          {backendHealthError
            ? `${desktop ? "The engine" : "The server"} does not answer (${backendHealthError}).`
            : !backendHealth
              ? "Checking…"
              : authProblem
                ? authProblem
                : [
                    desktop ? "The engine is running." : "Connected.",
                    !desktop && (backendHealth.auth?.mode === "disabled" ? "No token is needed (local development)." : "An access token is needed."),
                    providerList && (readyProviders.length ? `AI providers ready: ${readyProviders.map((p) => p.name).join(", ")}.` : "No AI provider is set up."),
                  ]
                    .filter(Boolean)
                    .join(" ")}
        </span>
      }
    >
      {() => null}
    </SettingRow>
  );
  const settingsSections: SettingsSection[] = [
    {
      id: "general",
      label: "General",
      content: (
        <>
          <SettingRow label="Appearance">
            {() => (
              <Segmented label="Appearance" value={theme} options={[{ value: "light", label: "Light" }, { value: "dark", label: "Dark" }]}
                onChange={(next) => next !== theme && toggleTheme()} />
            )}
          </SettingRow>
          <SwitchRow label="Tell me when an answer is ready" hint="A sound and a notification, when Tribos is in the background."
            checked={notifyOnFinish}
            onChange={(on) => {
              setNotifyOnFinish(on);
              void setFinishNotice(on);
            }}
          />
          <SwitchRow label="Show research details" hint="Under every answer: the evidence, each check, the solver results and the steps taken."
            checked={showDetails} onChange={toggleShowDetails} />
          <h4 className={settingsStyles.group}>Chats</h4>
          <p className={settingsStyles.note}>
            {localStorageStats.threadCount} {localStorageStats.threadCount === 1 ? "chat" : "chats"} saved on this device,{" "}
            {localStorageStats.usedKb} KB, not encrypted.
            {!localStorageStats.isQuotaHealthy && " Storage is almost full: delete old chats or keep them for a shorter time."}
          </p>
          <SettingRow label="Keep chats">
            {({ id }) => (
              <select id={id} className="field" value={historyPrefs.mode}
                onChange={(e) => void changeHistoryPrefs({ mode: e.target.value as HistoryMode })}>
                <option value="device">On this device</option>
                <option value="session">{desktop ? "Until Tribos closes" : "Until the browser closes"}</option>
                <option value="off">Don&apos;t keep them</option>
              </select>
            )}
          </SettingRow>
          <SettingRow label="Delete a chat after" hint="Pinned chats and chats in a project are never deleted this way.">
            {({ id }) => (
              <select id={id} className="field" value={String(historyPrefs.retentionDays)} disabled={historyPrefs.mode === "off"}
                onChange={(e) => void changeHistoryPrefs({ retentionDays: Number(e.target.value) })}>
                <option value="1">1 day without a new message</option>
                <option value="7">7 days without a new message</option>
                <option value="30">30 days without a new message</option>
                <option value="90">90 days without a new message</option>
                <option value="0">Never</option>
              </select>
            )}
          </SettingRow>
          <SettingRow label="Delete all chats" hint="Removes every chat from this device. What Tribos remembers is kept in Memory.">
            {({ id }) => <button id={id} type="button" className="btn btn-danger" onClick={handleClearAllLocalHistory}>Delete all chats</button>}
          </SettingRow>
        </>
      ),
    },
    {
      id: "model",
      label: "AI model",
      content: (
        <>
          <SettingRow label="Model" hint={noModel ? undefined : modelInfo?.description} stacked>
            {({ id }) => (
              <select id={id} className="field" value={noModel ? "" : modelInUse} onChange={(e) => chooseModel(e.target.value)}>
                {noModel && <option value="">None yet: set up a provider below</option>}
                {!modelInfo && <option value={modelInUse}>{modelInUse || "The server's default"}</option>}
                {modelGroups(availableModels, sessionKeys, noModel ? "" : modelInUse).map((g) => (
                  <optgroup key={g.provider} label={g.label}>
                    {g.models.map((m) => (
                      <option key={m.id} value={m.id}>{m.name || m.id}{isUsable(m, sessionKeys) ? "" : " (needs a key)"}</option>
                    ))}
                  </optgroup>
                ))}
              </select>
            )}
          </SettingRow>
          <ProviderSettings list={providerList} backendUrl={backendUrl} authHeaders={authHeaders} desktop={desktop} sessionKeys={sessionKeys}
            onKey={saveProviderKey} onChanged={providerChanged} />
          {desktop && <DesktopKeys onKeysChanged={() => setHealthRefresh((n) => n + 1)} />}
        </>
      ),
    },
    {
      id: "answers",
      label: "Answers",
      content: <AgentOptionsSettings value={agentOptions} onChange={updateAgentOptions} agentic={isAgenticFramework} />,
    },
    desktop
      ? {
          id: "app",
          label: "This app",
          content: (
            <>
              <DesktopEngine onRestarted={connectDesktop} />
              {connectionStatus}
            </>
          ),
        }
      : {
          id: "connection",
          label: "Connection",
          content: (
            <>
              <SettingRow label="Server address" stacked>
                {({ id }) => (
                  <>
                    <input
                      id={id}
                      type="url"
                      inputMode="url"
                      className="field"
                      value={backendUrlDraft}
                      onChange={(e) => {
                        setBackendUrlDraft(e.target.value);
                        setBackendUrlError(null);
                      }}
                      onBlur={commitBackendUrl}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitBackendUrl();
                      }}
                      aria-invalid={backendUrlError ? true : undefined}
                      aria-describedby={backendUrlError ? "settings-backend-url-error" : undefined}
                    />
                    {backendUrlError && (
                      <div id="settings-backend-url-error" className="settings-field-error" role="alert">{backendUrlError}</div>
                    )}
                  </>
                )}
              </SettingRow>
              <SettingRow label="Access token" stacked
                hint={
                  rememberAuthToken
                    ? "Issued by whoever runs your Tribos server. Kept in this browser until you clear it, so use only a device you trust."
                    : "Issued by whoever runs your Tribos server. Forgotten when this tab is closed."
                }
              >
                {({ id, hintId }) => (
                  <>
                    <input
                      id={id}
                      type="password"
                      autoComplete="off"
                      className="field"
                      value={authTokenDraft}
                      onChange={(e) => setAuthTokenDraft(e.target.value.trim())}
                      onBlur={() => {
                        if (authTokenDraft !== authToken) updateAuthToken(authTokenDraft);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && authTokenDraft !== authToken) updateAuthToken(authTokenDraft);
                      }}
                      aria-describedby={hintId}
                    />
                    <label className={settingsStyles.checkLine}>
                      <input type="checkbox" checked={rememberAuthToken} onChange={(e) => updateRememberAuthToken(e.target.checked)} />
                      Remember on this device
                    </label>
                  </>
                )}
              </SettingRow>
              {connectionStatus}
            </>
          ),
        },
  ];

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
              const isAssistant = msg.sender === "assistant";
              const answerUi = isAssistant ? parseAnswerUi(msg.execution_artifacts?.answer_ui) : null;
              const hasThoughts = (msg.thoughts && msg.thoughts.length > 0) || !!msg.reasoning;

              return (
                <ErrorBoundary key={msg.id} name={`Message ${msg.id}`} resetKey={msg.content} fallback={<MessageRenderFallback content={msg.content} />}>
                <div
                  data-message-id={msg.id}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    alignItems: isAssistant ? "flex-start" : "flex-end",
                    width: "100%",
                    order: liveAfter >= 0 && idx > liveAfter ? 2 : undefined,
                  }}
                >
                  {/* Who is speaking: the logo for Tribos; the user's bubble needs no name, only one for screen readers. */}
                  {isAssistant ? (
                    <div className="msg-meta" title={msg.timestamp}>
                      <span className="msg-avatar" aria-hidden="true">
                        <img src="/tribos/icon.png" alt="" className="tribos-icon" style={{ width: "13px", height: "13px", objectFit: "contain" }} />
                      </span>
                      <span className="msg-author">Tribos</span>
                      {showDetails && msg.framework_used ? (
                        <span
                          title={
                            msg.execution_artifacts?.framework_routing?.reason
                              ? `Auto chose ${msg.execution_artifacts.framework_routing.label || FRAMEWORK_LABEL[msg.framework_used] || msg.framework_used}: ${msg.execution_artifacts.framework_routing.reason}`
                              : `Ran: ${FRAMEWORK_LABEL[msg.framework_used] || msg.framework_used}`
                          }
                        >
                          {(msg.execution_artifacts?.framework_routing?.requested === "auto" &&
                            msg.execution_artifacts.framework_routing.label) ||
                            FRAMEWORK_LABEL[msg.framework_used] ||
                            msg.framework_used}
                          {msg.execution_artifacts?.framework_routing?.requested === "auto" ? ", chosen by Auto" : ""}
                        </span>
                      ) : null}
                      {showDetails && <span>{msg.timestamp}</span>}
                    </div>
                  ) : (
                    <span className="sr-only">You, {msg.timestamp}</span>
                  )}

                  {/* Message Bubble Container */}
                  <div
                    className={isAssistant ? undefined : "msg-user-column"}
                    style={{
                      maxWidth: isAssistant ? "100%" : "min(600px, 85%)",
                      width: isAssistant ? "100%" : editingMessageId === msg.id ? "min(600px, 85%)" : "auto",
                      display: "flex",
                      flexDirection: "column",
                      gap: "10px",
                    }}
                  >
                    {/* Collapsible Thinking Process for Assistant Messages (Claude / ChatGPT Style) */}
                    {isAssistant && hasThoughts && (
                      <ThinkingProcess
                        thoughts={msg.thoughts || []}
                        reasoning={msg.reasoning}
                        durationSeconds={msg.duration_seconds}
                        compact={!showDetails}
                      />
                    )}

                    {/* Main Content Bubble */}
                    <div
                      className={
                        isAssistant
                          ? `msg-assistant-card${justStreamedIdRef.current === msg.id ? " msg-no-enter" : ""}`
                          : "msg-user"
                      }
                      style={{ position: "relative" }}
                    >
                      {/* Content: Markdown rendering for Assistant, pre-wrap text for User */}
                      {isAssistant ? (
                        <>
                          {/* The clean view keeps only notices that change what the reader can do: a failed run or a
                              question back. Partial-coverage and verification notices are research details. */}
                          {(showDetails || msg.task_status?.task_status === "failed" ||
                            msg.task_status?.task_status === "needs_input") && <TaskStatusNotice outcome={msg.task_status} />}
                          {showDetails && <VerificationNotice report={msg.verification_report} />}
                          <div
                            style={
                              (showDetails &&
                                ((msg.verification_report && !msg.verification_report.passed) ||
                                  (msg.task_status && msg.task_status.task_status !== "completed"))) ||
                              msg.task_status?.task_status === "failed" ||
                              msg.task_status?.task_status === "needs_input"
                                ? { marginTop: 14 }
                                : undefined
                            }
                          >
                            {showDetails && msg.answer_revised && (
                              <div className="answer-revised-note" role="note">
                                <RefreshCw style={{ width: 12, height: 12 }} aria-hidden="true" />
                                Answer revised after new evidence or critique
                              </div>
                            )}
                            {answerUi && (
                              <ErrorBoundary name={`Results panel ${msg.id}`} resetKey={msg.execution_artifacts} fallback={null}>
                                {/* The panel was already on screen in the live view: no second entrance. */}
                                <AnswerUiPanel ui={answerUi} animate={justStreamedIdRef.current !== msg.id} />
                              </ErrorBoundary>
                            )}
                            <ErrorBoundary name={`Answer ${msg.id}`} resetKey={msg.content} fallback={<MessageRenderFallback content={msg.content} />}>
                            {justStreamedIdRef.current === msg.id ? (
                              <SmoothMarkdown
                                content={renderableAnswer(stripVerificationBanner(msg.content), msg.execution_artifacts)}
                                streaming={false}
                                citations={msg.citations}
                                initialText={
                                  streamHandoffRef.current?.id === msg.id &&
                                  performance.now() - streamHandoffRef.current.at < 1500
                                    ? streamHandoffRef.current.text
                                    : undefined
                                }
                                onReveal={handleSavedReveal}
                                sectionActions={msg.agent !== "System"}
                                linkedValues={linkedValuesFrom(msg.execution_artifacts)}
                              />
                            ) : (
                              <>
                                {showDetails && <AnswerToc content={msg.content} messageId={msg.id} />}
                                <MarkdownRenderer
                                  content={renderableAnswer(stripVerificationBanner(msg.content), msg.execution_artifacts)}
                                  citations={msg.citations}
                                  linkedValues={linkedValuesFrom(msg.execution_artifacts)}
                                  sectionActions={msg.agent !== "System"}
                                />
                              </>
                            )}
                            </ErrorBoundary>
                          </div>
                          {msg.task_status?.task_status === "needs_input" && msg.execution_artifacts?.clarification && (
                            <ClarificationChips
                              data={msg.execution_artifacts.clarification}
                              onSelect={(option) => handleSendMessage(option)}
                              disabled={isProcessing || idx !== messages.length - 1}
                            />
                          )}
                          {msg.storage_slimmed === "plots" && (
                            <p className="message-storage-note" role="note">
                              <Info aria-hidden="true" />
                              Plots and source passages of this answer were not kept: browser storage was full when it was saved.
                            </p>
                          )}
                          {/* Each card has its own boundary inside MessageArtifacts (with a visible fallback); this outer one only
                              catches a failure of the list itself (UI-001, UI-006). */}
                          {/* The clean view keeps the interactive results (simulations, fields, distributions); the
                              research details add the evidence, verification, solver and trace cards. */}
                          {(
                          <ErrorBoundary
                            name={`Artifacts of ${msg.id}`}
                            resetKey={msg.execution_artifacts}
                            fallback={<ArtifactRenderFallback label="result cards" data={msg.execution_artifacts} />}
                          >
                            <ApiContext.Provider value={cardApi}>
                              <MessageArtifacts
                                artifacts={msg.execution_artifacts}
                                question={idx > 0 && messages[idx - 1].sender === "user" ? messages[idx - 1].content : undefined}
                                taskStatus={msg.task_status}
                                visualOnly={!showDetails}
                              />
                            </ApiContext.Provider>
                          </ErrorBoundary>
                          )}
                          {/* The files of the answer, after the figures and cards they belong to; shown in every view. */}
                          {(msg.execution_artifacts?.files?.length || msg.execution_artifacts?.files_notes?.length) ? (
                            <FilesStrip
                              files={(msg.execution_artifacts.files || []) as AnswerFile[]}
                              notes={msg.execution_artifacts.files_notes as string[] | undefined}
                              backendUrl={backendUrl}
                              authHeaders={authHeaders}
                            />
                          ) : null}
                        </>
                      ) : (
                        <>
                          {editingMessageId === msg.id ? (
                            <PromptEditor
                              initial={unsentEdit?.id === msg.id ? unsentEdit.text : msg.content}
                              onCancel={() => {
                                setEditingMessageId(null);
                                setUnsentEdit(null);
                              }}
                              onSubmit={(text) => void submitEditedPrompt(msg.id, text)}
                            />
                          ) : (
                            <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>
                          )}
                          {msg.attachments?.length ? <MessageAttachmentChips attachments={msg.attachments} /> : null}
                          {msg.images?.length ? <MessageImages images={msg.images} /> : null}
                        </>
                      )}
                    </div>

                    {!isAssistant && editingMessageId !== msg.id && isUnanswered(idx) && (
                      <UnansweredNotice
                        isLast={idx === messages.length - 1}
                        busy={isProcessing}
                        onRetry={() => void handleSendMessage(msg.content, messages.slice(0, idx), msg)}
                        onRemove={() => void removeMessage(msg.id)}
                      />
                    )}

                    {!isAssistant && editingMessageId !== msg.id && (
                      <PromptActions
                        text={msg.content}
                        busy={isProcessing}
                        onEdit={() => setEditingMessageId(msg.id)}
                        onResend={() => void handleSendMessage(msg.content, undefined, msg)}
                      />
                    )}

                    {isAssistant && !showDetails && (hasThoughts || Boolean(msg.verification_report) || msg.task_status?.task_status === "partial") && msg.agent !== "System" && msg.task_status?.task_status !== "failed" &&
                      msg.task_status?.task_status !== "needs_input" && <AnswerTrust report={msg.verification_report} outcome={msg.task_status} />}

                    {isAssistant && (
                      <AnswerActions
                        message={msg}
                        question={previousUserContent(idx)}
                        text={stripVerificationBanner(msg.content)}
                        threadId={activeThreadId || threadId}
                        backendUrl={backendUrl}
                        authHeaders={authHeaders}
                        busy={isProcessing}
                        showDetails={showDetails}
                        onRegenerate={() => void regenerateAnswer(idx)}
                      />
                    )}
                  </div>
                </div>
                </ErrorBoundary>
              );
            })
          )}

            {/* Live Streaming Thinking (shown while processing in Claude/ChatGPT style) */}
            {/* Live turn: same layout as a finished assistant message, so nothing jumps on completion */}
            {isProcessing && streamingThreadId === activeThreadId && (
              <div
                aria-busy="true"
                aria-live="off"
                style={{
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "flex-start",
                  width: "100%",
                  order: liveAfter >= 0 ? 1 : undefined,
                }}
              >
                <div className="msg-meta">
                  <span className="msg-avatar" aria-hidden="true">
                    <img
                      src="/tribos/icon.png"
                      alt=""
                      className="tribos-icon"
                      style={{ width: "13px", height: "13px", objectFit: "contain" }}
                    />
                  </span>
                  <span className="msg-author">Tribos</span>
                </div>

                <div
                  style={{
                    maxWidth: "100%",
                    width: "100%",
                    display: "flex",
                    flexDirection: "column",
                    gap: "10px",
                  }}
                >
                  <ThinkingProcess
                    thoughts={liveThoughts}
                    reasoning={liveReasoning}
                    isStreaming={true}
                    elapsedSeconds={liveElapsedSeconds}
                    answerStarted={liveContent.trim().length > 0}
                    remaining={liveRemaining(liveThoughts, liveElapsedSeconds)}
                  />
                  {liveRunId && searchRunning(liveThoughts) && (
                    <button
                      type="button"
                      className="skip-search-btn"
                      disabled={skipRequested}
                      onClick={skipSearch}
                      title="Stop the literature and web search now; the answer is written from the evidence gathered so far"
                    >
                      <SkipForward style={{ width: 12, height: 12 }} aria-hidden="true" />
                      {skipRequested ? "Skipping the search…" : "Skip the search"}
                    </button>
                  )}

                  {liveApproval && (
                    <ApprovalCard
                      key={liveApproval.approval_id}
                      request={liveApproval}
                      backendUrl={backendUrl}
                      authHeaders={authHeaders}
                      onResolved={() => setLiveApproval(null)}
                    />
                  )}

                  {liveAnswerUi && (
                    <ErrorBoundary name="Live results panel" fallback={null}>
                      <AnswerUiPanel ui={liveAnswerUi} />
                    </ErrorBoundary>
                  )}
                  {!liveContent.trim() && !liveApproval && liveAnswerUi && (() => {
                    // The results panel pushes the step list out of view: the step under way is named here, where the
                    // reader is looking, and cross-fades as the run moves on.
                    const current = [...liveThoughts].reverse().find((t) => t.status === "running") || liveThoughts[liveThoughts.length - 1];
                    return current ? (
                      <div className="answer-wait-status" role="status" aria-live="polite">
                        <span className="answer-wait-dot" aria-hidden="true" />
                        <span key={current.id || current.title} className="answer-wait-title">{current.title}</span>
                      </div>
                    ) : null;
                  })()}
                  {!liveContent.trim() && !liveApproval && !liveThoughts.length && !liveReasoning && (
                    // Until the first step arrives: a quiet skeleton, so the click is answered at once.
                    <div className="answer-skeleton" aria-hidden="true">
                      <span style={{ width: "62%" }} />
                      <span style={{ width: "94%" }} />
                      <span style={{ width: "88%" }} />
                      <span style={{ width: "40%" }} />
                    </div>
                  )}
                  {liveContent.trim() && (
                    <div className="msg-assistant-card answer-arrive" style={{ position: "relative" }}>
                      {/* UI-003: the live text has not been checked yet; the verifier may still remove or revise claims. */}
                      <div className="verify-draft-label" role="status">
                        <Hourglass style={{ width: 12, height: 12 }} aria-hidden="true" />
                        Not checked yet. Parts may still change.
                      </div>
                      {liveRevised && (
                        <div className="answer-revised-note" role="status">
                          <RefreshCw style={{ width: 12, height: 12 }} aria-hidden="true" />
                          Answer revised after new evidence or critique
                        </div>
                      )}
                      {/* Remounting (e.g. after switching back to this thread) resumes from what was already shown. */}
                      <ErrorBoundary name="Live answer" fallback={<MessageRenderFallback content={liveContent} />}>
                        <SmoothMarkdown
                          content={liveContent}
                          streaming
                          initialText={liveShownRef.current || undefined}
                          onReveal={handleLiveReveal}
                        />
                      </ErrorBoundary>
                      {(() => {
                        // The text can be complete minutes before the run is: high effort looks for more evidence and
                        // rewrites. Without this line the answer looks stuck.
                        const after = stepAfterDraft(liveThoughts);
                        return after ? (
                          <div className="answer-wait-status" role="status" aria-live="polite">
                            <span className="answer-wait-dot" aria-hidden="true" />
                            <span key={after} className="answer-wait-title">Still working: {after}</span>
                            {liveRunId && searchRunning(liveThoughts) && !skipRequested && (
                              <button type="button" className="link-btn" onClick={skipSearch}>Skip the search</button>
                            )}
                          </div>
                        ) : null;
                      })()}
                    </div>
                  )}

                  <SteeringNotes items={liveSteers} onRetry={(n) => void sendSteer(n)} />
                </div>
              </div>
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
