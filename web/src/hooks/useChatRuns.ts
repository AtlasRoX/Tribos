"use client";

// Asking: a question goes to the server as a live answer or as a background job, a job is followed again, a run is
// guided or stopped. What arrives is saved in the chat it was asked in, also when another one is on screen by then.

import { useRef, useState, type Dispatch, type RefObject, type SetStateAction } from "react";
import { messageImageContext } from "@/components/questionInputs";
import { finalizeThoughts } from "@/components/agentic/thoughts";
import type { SteerNote } from "@/components/agentic/LiveRunControls";
import { useJobAlerts } from "@/hooks/useJobAlerts";
import type { useLiveAnswer } from "@/hooks/useLiveAnswer";
import { pushAlert } from "@/lib/alerts";
import { resolveAnswer } from "@/lib/assistantAnswer";
import { backendPort } from "@/lib/backendAddress";
import { JOB_NOTE_AGENT, finishedJobAnswer, jobAnswer, jobPlace, keepsJobAnswer, mayReplace, plainNote, replacesTurns, withJobMessage } from "@/lib/chatTurns";
import { generateDynamicTitle, plainMath } from "@/lib/dynamicTitle";
import { noticeFinished } from "@/lib/finishNotice";
import { ORCHESTRATION_FRAMEWORK } from "@/lib/frameworkOptions";
import { jobTitle } from "@/lib/jobList";
import { jobQuestion } from "@/lib/jobs";
import { normalizeThoughtAgents } from "@/lib/legacyNames";
import { keyFor, type SessionKeys } from "@/lib/models";
import { recordDuration } from "@/lib/routeTiming";
import { JobFailedError, StreamServerError, cancelRun, createJob, fetchConversationTitle, getJob, steerRun, streamJobEvents, toAgentOptions } from "@/services/agentService";
import { ApiError, apiFetch, errorMessage, errorStatus, readSseEvents, requestJson, type AuthHeaders, type RequestOptions } from "@/services/apiClient";
import { localStorageService, type InvestigationItem } from "@/services/localStorageService";
import { DEFAULT_IMAGE_QUESTION, imageContext, sentImages, type ComposerImage } from "@/services/visionService";
import type { AgentOptionsSettings as AgentOptionsState, JobSummary } from "@/types/agentic";
import type { ChatResult, ModelInfo } from "@/types/api";
import type { Message, ThoughtStep } from "@/types/chat";
import type { MessageAttachment } from "@/types/datasets";

type Setter<T> = Dispatch<SetStateAction<T>>;

/** What the page owns and a run reads or changes. */
interface ChatRuns {
  messages: Message[];
  setMessages: Setter<Message[]>;
  // The composer
  inputMessage: string;
  setInputMessage: Setter<string>;
  setComposerText: (text: string) => void;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  attachedDatasets: MessageAttachment[];
  composerImages: ComposerImage[];
  clearComposerImages: () => void;
  runInBackground: boolean;
  // What goes along with a question
  isWebSearchEnabled: boolean;
  selectedFramework: string;
  agentOptions: AgentOptionsState;
  activeProjectId: string | null;
  modelInUse: string;
  availableModels: ModelInfo[];
  sessionKeys: SessionKeys;
  // The server
  backendUrl: string;
  authToken: string;
  authHeaders: AuthHeaders;
  pageApi: RequestOptions;
  desktop: boolean;
  setAuthProblem: Setter<string | null>;
  // The chat on screen and the one that runs
  isProcessing: boolean;
  setIsProcessing: Setter<boolean>;
  threadId: string;
  setThreadId: Setter<string>;
  setActiveThreadId: Setter<string>;
  activeThreadIdRef: RefObject<string>;
  setStreamingThreadId: Setter<string | null>;
  setInvestigations: Setter<InvestigationItem[]>;
  refreshLocalStorageStats: () => void;
  leavePages: (chatId: string | null) => void;
  openThreadFromPalette: (id: string, messageId?: string) => void;
  /** Chats deleted since the start: an answer still on its way must not bring one back. */
  deletedThreadsRef: RefObject<Set<string>>;
  abortRef: RefObject<AbortController | null>;
  replacingRef: RefObject<{ threadId: string; shown: Message[] } | null>;
  // The view
  isNearBottomRef: RefObject<boolean>;
  pendingScrollRef: RefObject<string | null>;
  justStreamedIdRef: RefObject<string | null>;
  streamHandoffRef: RefObject<{ id: string; text: string; at: number } | null>;
  setEditingMessageId: Setter<string | null>;
  setUnsentEdit: Setter<{ id: string; text: string } | null>;
  jobsRefreshKey: number;
  setJobsRefreshKey: Setter<number>;
  live: ReturnType<typeof useLiveAnswer>;
}

export function useChatRuns({
  messages, setMessages, inputMessage, setInputMessage, setComposerText, textareaRef, attachedDatasets, composerImages,
  clearComposerImages, runInBackground, isWebSearchEnabled, selectedFramework, agentOptions, activeProjectId,
  modelInUse, availableModels, sessionKeys, backendUrl, authToken, authHeaders, pageApi, desktop, setAuthProblem,
  isProcessing, setIsProcessing, threadId, setThreadId, setActiveThreadId, activeThreadIdRef, setStreamingThreadId,
  setInvestigations, refreshLocalStorageStats, leavePages, openThreadFromPalette, deletedThreadsRef, abortRef,
  replacingRef, isNearBottomRef, pendingScrollRef, justStreamedIdRef, streamHandoffRef, setEditingMessageId,
  setUnsentEdit, jobsRefreshKey, setJobsRefreshKey, live,
}: ChatRuns) {
  const {
    setLiveStartTime, liveReasoningRef, liveContentRef, liveShownRef, liveRunIdRef, liveRevisedRef, setLiveSteers,
    stoppingRun, setStoppingRun, activeRunSessionRef, showLiveAfter, resetLiveState, createStreamEventHandler,
  } = live;
  const [replacing, setReplacing] = useState(false);
  // The user pressed Stop: what the run still sends does not replace earlier turns.
  const stopAskedRef = useRef(false);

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
      thoughts: finalizeThoughts(normalizeThoughtAgents(res.thoughts || [])),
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
            thoughts: normalizeThoughtAgents(accumulatedThoughts).map((th) =>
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
        thoughts: normalizeThoughtAgents(accumulatedThoughts).map((th) =>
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

  return { handleSendMessage, handleOpenJob, handleStopRun, sendSteer, replacing };
}
