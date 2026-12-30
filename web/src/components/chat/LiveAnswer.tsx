"use client";

// The answer that is being written: its steps, the results panel, an approval to give, and the text as it arrives.

import type { RefObject } from "react";
import { Hourglass, RefreshCw, SkipForward } from "lucide-react";
import { ApprovalCard, SteeringNotes, type SteerNote } from "@/components/agentic/LiveRunControls";
import { ErrorBoundary, MessageRenderFallback } from "@/components/ErrorBoundary";
import { AnswerUiPanel } from "@/components/genui/GenUI";
import { SmoothMarkdown } from "@/components/SmoothMarkdown";
import { ThinkingProcess } from "@/components/ThinkingProcess";
import type { AnswerUi } from "@/lib/genui";
import { liveRemaining, searchRunning, stepAfterDraft } from "@/lib/liveStep";
import type { AuthHeaders } from "@/services/apiClient";
import type { PendingApproval } from "@/types/agentic";
import type { ThoughtStep } from "@/types/chat";

interface Props {
  /** Later turns follow the question of this answer (a background job): it stands between them. */
  inside: boolean;
  thoughts: ThoughtStep[];
  reasoning: string;
  content: string;
  elapsedSeconds: number;
  answerUi: AnswerUi | null;
  runId: string | null;
  approval: PendingApproval | null;
  onApprovalResolved: () => void;
  /** The agent rewrote the answer after new evidence. */
  revised: boolean;
  steers: SteerNote[];
  onRetrySteer: (note: SteerNote) => void;
  skipRequested: boolean;
  onSkipSearch: () => void;
  /** What the smooth reveal has on screen already. */
  shownRef: RefObject<string>;
  onReveal: (text: string) => void;
  backendUrl: string;
  authHeaders: AuthHeaders;
}

export function LiveAnswer({
  inside, thoughts, reasoning, content, elapsedSeconds, answerUi, runId, approval, onApprovalResolved, revised, steers, onRetrySteer,
  skipRequested, onSkipSearch, shownRef, onReveal, backendUrl, authHeaders,
}: Props) {
  return (
    <div
      aria-busy="true"
      aria-live="off"
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "flex-start",
        width: "100%",
        order: inside ? 1 : undefined,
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
          thoughts={thoughts}
          reasoning={reasoning}
          isStreaming={true}
          elapsedSeconds={elapsedSeconds}
          answerStarted={content.trim().length > 0}
          remaining={liveRemaining(thoughts, elapsedSeconds)}
        />
        {runId && searchRunning(thoughts) && (
          <button
            type="button"
            className="skip-search-btn"
            disabled={skipRequested}
            onClick={onSkipSearch}
            title="Stop the literature and web search now; the answer is written from the evidence gathered so far"
          >
            <SkipForward style={{ width: 12, height: 12 }} aria-hidden="true" />
            {skipRequested ? "Skipping the search…" : "Skip the search"}
          </button>
        )}

        {approval && (
          <ApprovalCard
            key={approval.approval_id}
            request={approval}
            backendUrl={backendUrl}
            authHeaders={authHeaders}
            onResolved={onApprovalResolved}
          />
        )}

        {answerUi && (
          <ErrorBoundary name="Live results panel" fallback={null}>
            <AnswerUiPanel ui={answerUi} />
          </ErrorBoundary>
        )}
        {!content.trim() && !approval && answerUi && (() => {
          // The results panel pushes the step list out of view: the step under way is named here, where the
          // reader is looking, and cross-fades as the run moves on.
          const current = [...thoughts].reverse().find((t) => t.status === "running") || thoughts[thoughts.length - 1];
          return current ? (
            <div className="answer-wait-status" role="status" aria-live="polite">
              <span className="answer-wait-dot" aria-hidden="true" />
              <span key={current.id || current.title} className="answer-wait-title">{current.title}</span>
            </div>
          ) : null;
        })()}
        {!content.trim() && !approval && !thoughts.length && !reasoning && (
          // Until the first step arrives: a quiet skeleton, so the click is answered at once.
          <div className="answer-skeleton" aria-hidden="true">
            <span style={{ width: "62%" }} />
            <span style={{ width: "94%" }} />
            <span style={{ width: "88%" }} />
            <span style={{ width: "40%" }} />
          </div>
        )}
        {content.trim() && (
          <div className="msg-assistant-card answer-arrive" style={{ position: "relative" }}>
            {/* UI-003: the live text has not been checked yet; the verifier may still remove or revise claims. */}
            <div className="verify-draft-label" role="status">
              <Hourglass style={{ width: 12, height: 12 }} aria-hidden="true" />
              Not checked yet. Parts may still change.
            </div>
            {revised && (
              <div className="answer-revised-note" role="status">
                <RefreshCw style={{ width: 12, height: 12 }} aria-hidden="true" />
                Answer revised after new evidence or critique
              </div>
            )}
            {/* Remounting (e.g. after switching back to this thread) resumes from what was already shown. */}
            <ErrorBoundary name="Live answer" fallback={<MessageRenderFallback content={content} />}>
              <SmoothMarkdown
                content={content}
                streaming
                initialText={shownRef.current || undefined}
                onReveal={onReveal}
              />
            </ErrorBoundary>
            {(() => {
              // The text can be complete minutes before the run is: high effort looks for more evidence and
              // rewrites. Without this line the answer looks stuck.
              const after = stepAfterDraft(thoughts);
              return after ? (
                <div className="answer-wait-status" role="status" aria-live="polite">
                  <span className="answer-wait-dot" aria-hidden="true" />
                  <span key={after} className="answer-wait-title">Still working: {after}</span>
                  {runId && searchRunning(thoughts) && !skipRequested && (
                    <button type="button" className="link-btn" onClick={onSkipSearch}>Skip the search</button>
                  )}
                </div>
              ) : null;
            })()}
          </div>
        )}

        <SteeringNotes items={steers} onRetry={onRetrySteer} />
      </div>
    </div>
  );
}
