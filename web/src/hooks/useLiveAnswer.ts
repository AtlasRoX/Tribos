"use client";

// The answer that is being written: its steps, reasoning and text as they arrive, the run behind it (guidance,
// approval, stop), and the handler of the stream's events. The page decides what a finished answer replaces.

import { useEffect, useRef, useState } from "react";
import { mergeThought } from "@/components/agentic/thoughts";
import type { SteerNote } from "@/components/agentic/LiveRunControls";
import { parseAnswerUi, type AnswerUi } from "@/lib/genui";
import { normalizeThoughtAgents } from "@/lib/legacyNames";
import { StreamServerError } from "@/services/agentService";
import type { PendingApproval } from "@/types/agentic";
import type { ChatResult, StreamEvent } from "@/types/api";
import type { ThoughtStep } from "@/types/chat";

export function useLiveAnswer(isProcessing: boolean) {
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
  const activeRunSessionRef = useRef<number>(0);
  // A background job's live answer stands below its own question: the message it follows, when others come after it.
  const [liveAfterId, setLiveAfterId] = useState<string | null>(null);
  const liveInsideRef = useRef(false);
  const showLiveAfter = (id: string | null) => {
    liveInsideRef.current = id !== null;
    setLiveAfterId(id);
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
        const [th] = normalizeThoughtAgents([parsed.data]);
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

  return {
    liveThoughts, setLiveStartTime, liveElapsedSeconds, liveReasoning, liveContent, liveAnswerUi,
    liveReasoningRef, liveContentRef, liveShownRef, liveRunId, liveRunIdRef, liveApproval, setLiveApproval,
    liveRevised, liveRevisedRef, liveSteers, setLiveSteers, stoppingRun, setStoppingRun, activeRunSessionRef,
    liveAfterId, liveInsideRef, showLiveAfter, resetLiveState, createStreamEventHandler,
  };
}
