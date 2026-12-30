// Which turns of a chat an action replaces, and where the answer of a background job belongs in it.

import type { Message, TaskOutcome } from "../types/chat";
import type { JobSummary } from "../types/agentic";
import { EMPTY_ANSWER_TEXT, type ResolvedAnswer } from "./assistantAnswer.ts";

/** The sender name of the notes about a job ("Queued", "Detached", "failed"); its answer has another one. */
export const JOB_NOTE_AGENT = "Background jobs";

/** The start of a question in quotation marks, to name it in a sentence. */
export function quoted(content: string): string {
  const text = content.replace(/\s+/g, " ").trim();
  return `“${text.length > 60 ? `${text.slice(0, 60).trimEnd()}…` : text}”`;
}

/** A failed or stopped run: its text, if it has one, is a notice and no answer. */
const endedWithoutAnswer = (outcome: TaskOutcome | undefined): boolean =>
  outcome?.task_status === "failed" || outcome?.task_status === "cancelled";

/** True when a result may take the place of earlier turns. A question back to the user is not an answer yet. */
export function mayReplace(result: ResolvedAnswer): boolean {
  return !result.empty && !endedWithoutAnswer(result.task_status) && result.task_status?.task_status !== "needs_input";
}

/** The index of the user message at `from` or after it, or the length of the list. */
function nextQuestion(messages: Message[], from: number): number {
  const at = messages.findIndex((m, i) => i >= from && m.sender === "user");
  return at < 0 ? messages.length : at;
}

/**
 * What else goes when the question at `at` is asked again, in words, or "" when nothing does. `answerAt` is the answer
 * the user wants to replace; without it, every answer to that question may go (the question itself was changed).
 */
export function replacedTurns(messages: Message[], at: number, answerAt?: number): string {
  const next = nextQuestion(messages, at + 1);
  const later = messages.slice(next).filter((m) => m.sender === "user");
  const others = answerAt === undefined ? 0
    : messages.slice(at + 1, next).filter((m, i) => at + 1 + i !== answerAt && m.agent !== "System" && m.agent !== JOB_NOTE_AGENT).length;
  const parts: string[] = [];
  if (others) parts.push(others === 1 ? "the other answer to this question" : `the ${others} other answers to this question`);
  if (later.length === 1) parts.push(`the question after it (${quoted(later[0].content)}) with its answer`);
  else if (later.length) parts.push(`the ${later.length} questions after it with their answers`);
  return parts.join(" and ");
}

/** A message that only says why there is no answer: a failed or stopped run without any text of its own. */
function onlyNotice(m: Message): boolean {
  if (m.agent === "System") return true;
  if (m.sender === "user" || !endedWithoutAnswer(m.task_status)) return false;
  const text = m.content.trim();
  return text === EMPTY_ANSWER_TEXT || text.split("\n").every((line) => !line.trim() || line.startsWith(">"));
}

/** True when asking again from `base` (the list up to the question) replaces something that is worth keeping. */
export function replacesTurns(messages: Message[], baseLength: number): boolean {
  return messages.slice(baseLength + 1).some((m) => !onlyNotice(m));
}

/** The answer of a job in the chat, whatever its outcome; its notes do not count. */
export function jobAnswer(messages: Message[], jobId: string): Message | undefined {
  return messages.find((m) => m.job_id === jobId && m.sender === "assistant" && m.agent !== JOB_NOTE_AGENT);
}

/** The same when the run gave an answer: a failed or stopped later run must not replace it. */
export function goodJobAnswer(messages: Message[], jobId: string): Message | undefined {
  const answer = jobAnswer(messages, jobId);
  return answer && !endedWithoutAnswer(answer.task_status) ? answer : undefined;
}

/** True when the saved answer of a job stays although a later run ended with `result`: a stopped answer has text too. */
export function keepsJobAnswer(messages: Message[], jobId: string, result: ResolvedAnswer): boolean {
  if (mayReplace(result)) return false;
  if (goodJobAnswer(messages, jobId)) return true;
  const earlier = jobAnswer(messages, jobId);
  return earlier?.task_status?.task_status === "cancelled" && !onlyNotice(earlier) && earlier.content !== result.content;
}

/** The finished answer of a job that the chat already shows. A job that ran again since then has a new one. */
export function finishedJobAnswer(messages: Message[], job: Pick<JobSummary, "job_id" | "run_id" | "status">): Message | null {
  if (job.status === "queued" || job.status === "running" || job.status === "waiting_approval") return null;
  const answer = goodJobAnswer(messages, job.job_id);
  if (!answer) return null;
  return answer.run_id && job.run_id && answer.run_id !== job.run_id ? null : answer;
}

/**
 * Where a message of a job goes: in place of the job's earlier message, else after the answers to its question, else at
 * the end. `replace` is false when it is put in between.
 */
export function jobPlace(messages: Message[], jobId: string, question: string): { index: number; replace: boolean } {
  const own = messages.findIndex((m) => m.sender === "assistant" && m.job_id === jobId);
  if (own >= 0) return { index: own, replace: true };
  const asked = messages.flatMap((m, i) => (question && m.sender === "user" && m.content === question ? [i] : []));
  if (!asked.length) return { index: messages.length, replace: false };
  // The same question asked twice: the one without an answer waits for this one.
  const at = asked.find((i) => nextQuestion(messages, i + 1) === i + 1) ?? asked[asked.length - 1];
  return { index: nextQuestion(messages, at + 1), replace: false };
}

/** The chat with a job's message in its place, once: other copies of the job's messages go. */
export function withJobMessage(messages: Message[], message: Message, question: string): Message[] {
  const { index, replace } = jobPlace(messages, message.job_id ?? "", question);
  const placed = [...messages.slice(0, index), message, ...messages.slice(replace ? index + 1 : index)];
  return placed.filter((m, i) => i === index || m.sender === "user" || !message.job_id || m.job_id !== message.job_id);
}

/** A note or an answer as one line of plain text for an alert. */
export function plainNote(note: string): string {
  const text = note.replace(/^>[ \t]?/gm, "").replace(/⚠️|\*\*|`/g, "").replace(/\s+/g, " ").trim();
  return text.length > 400 ? `${text.slice(0, 400).trimEnd()}…` : text;
}
