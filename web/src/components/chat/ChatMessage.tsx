"use client";

// One turn of the chat: the user's question with its editor and actions, or an answer with its steps, notices, result
// cards, files and actions.

import { Info, RefreshCw } from "lucide-react";
import { ApiContext } from "@/components/ApiContext";
import { AnswerToc } from "@/components/AnswerToc";
import { ClarificationChips } from "@/components/agentic/LiveRunControls";
import { MessageImages } from "@/components/ComposerImages";
import { ArtifactRenderFallback, ErrorBoundary, MessageRenderFallback } from "@/components/ErrorBoundary";
import { FilesStrip, type AnswerFile } from "@/components/FilesStrip";
import { AnswerUiPanel } from "@/components/genui/GenUI";
import { MarkdownRenderer } from "@/components/MarkdownRenderer";
import { AnswerActions, PromptActions, PromptEditor, UnansweredNotice } from "@/components/MessageActions";
import { MessageArtifacts } from "@/components/MessageArtifacts";
import { MessageAttachmentChips } from "@/components/MessageAttachmentChips";
import { SmoothMarkdown } from "@/components/SmoothMarkdown";
import { ThinkingProcess } from "@/components/ThinkingProcess";
import { AnswerTrust, TaskStatusNotice, VerificationNotice, stripVerificationBanner } from "@/components/VerificationNotice";
import { renderableAnswer } from "@/lib/assistantAnswer";
import { FRAMEWORK_LABEL } from "@/lib/frameworkOptions";
import { parseAnswerUi } from "@/lib/genui";
import { linkedValuesFrom } from "@/lib/mathInteractions";
import type { AuthHeaders, RequestOptions } from "@/services/apiClient";
import type { Message } from "@/types/chat";

interface Props {
  msg: Message;
  /** The question right before this answer, for its cards. */
  question: string | undefined;
  /** The nearest earlier question, for the answer's actions (export, feedback). */
  askedFor: string;
  isLast: boolean;
  /** A background job's live answer stands above this turn. */
  belowLive: boolean;
  busy: boolean;
  /** The evidence, checks and steps under an answer (a setting). */
  showDetails: boolean;
  /** The answer was on screen while it was written: no second entrance. */
  justStreamed: boolean;
  /** What the live view had shown of it, to go on from there. */
  handoffText: string | undefined;
  onReveal: () => void;
  editing: boolean;
  editorText: string;
  onEdit: () => void;
  onCancelEdit: () => void;
  onSubmitEdit: (text: string) => void;
  unanswered: boolean;
  onRetry: () => void;
  onRemove: () => void;
  onResend: () => void;
  onAsk: (text: string) => void;
  onRegenerate: () => void;
  threadId: string;
  cardApi: { backendUrl: string; authHeaders: AuthHeaders; options: RequestOptions };
}

export function ChatMessage({
  msg, question, askedFor, isLast, belowLive, busy, showDetails, justStreamed, handoffText, onReveal, editing, editorText, onEdit,
  onCancelEdit, onSubmitEdit, unanswered, onRetry, onRemove, onResend, onAsk, onRegenerate, threadId, cardApi,
}: Props) {
  const { backendUrl, authHeaders } = cardApi;
  const isAssistant = msg.sender === "assistant";
  const answerUi = isAssistant ? parseAnswerUi(msg.execution_artifacts?.answer_ui) : null;
  const hasThoughts = (msg.thoughts && msg.thoughts.length > 0) || !!msg.reasoning;

  return (
    <ErrorBoundary name={`Message ${msg.id}`} resetKey={msg.content} fallback={<MessageRenderFallback content={msg.content} />}>
    <div
      data-message-id={msg.id}
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: isAssistant ? "flex-start" : "flex-end",
        width: "100%",
        order: belowLive ? 2 : undefined,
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
          width: isAssistant ? "100%" : editing ? "min(600px, 85%)" : "auto",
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
              ? `msg-assistant-card${justStreamed ? " msg-no-enter" : ""}`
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
                    <AnswerUiPanel ui={answerUi} animate={!justStreamed} />
                  </ErrorBoundary>
                )}
                <ErrorBoundary name={`Answer ${msg.id}`} resetKey={msg.content} fallback={<MessageRenderFallback content={msg.content} />}>
                {justStreamed ? (
                  <SmoothMarkdown
                    content={renderableAnswer(stripVerificationBanner(msg.content), msg.execution_artifacts)}
                    streaming={false}
                    citations={msg.citations}
                    initialText={handoffText}
                    onReveal={onReveal}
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
                  onSelect={onAsk}
                  disabled={busy || !isLast}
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
                    question={question}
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
              {editing ? (
                <PromptEditor
                  initial={editorText}
                  onCancel={onCancelEdit}
                  onSubmit={onSubmitEdit}
                />
              ) : (
                <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>
              )}
              {msg.attachments?.length ? <MessageAttachmentChips attachments={msg.attachments} /> : null}
              {msg.images?.length ? <MessageImages images={msg.images} /> : null}
            </>
          )}
        </div>

        {!isAssistant && !editing && unanswered && (
          <UnansweredNotice
            isLast={isLast}
            busy={busy}
            onRetry={onRetry}
            onRemove={onRemove}
          />
        )}

        {!isAssistant && !editing && (
          <PromptActions
            text={msg.content}
            busy={busy}
            onEdit={onEdit}
            onResend={onResend}
          />
        )}

        {isAssistant && !showDetails && (hasThoughts || Boolean(msg.verification_report) || msg.task_status?.task_status === "partial") && msg.agent !== "System" && msg.task_status?.task_status !== "failed" &&
          msg.task_status?.task_status !== "needs_input" && <AnswerTrust report={msg.verification_report} outcome={msg.task_status} />}

        {isAssistant && (
          <AnswerActions
            message={msg}
            question={askedFor}
            text={stripVerificationBanner(msg.content)}
            threadId={threadId}
            backendUrl={backendUrl}
            authHeaders={authHeaders}
            busy={busy}
            showDetails={showDetails}
            onRegenerate={onRegenerate}
          />
        )}
      </div>
    </div>
    </ErrorBoundary>
  );
}
