// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// The newest answer of a job that ran again, text typed while the engine starts, and a retry of a failed answer.
import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { Tree, MapStorage, fakeBrowser, settle } from "./renderTree.mts";
import { keepsJobAnswer, replacesTurns } from "../src/lib/chatTurns.ts";
import { EMPTY_ANSWER_TEXT } from "../src/lib/assistantAnswer.ts";
import { streamJobEvents } from "../src/services/agentService.ts";

const { LocalStorageService } = await import("../src/services/localStorageService.ts");
const confirm = await import("../src/lib/confirm.ts");
const alerts = await import("../src/lib/alerts.ts");
const BACKEND = "http://127.0.0.1:8000";

let close: (() => void)[] = [];
function reset() {
  for (const f of close.reverse()) f();
  close = [];
  confirm.currentConfirm()?.answer(false);
  for (const a of alerts.currentAlerts()) alerts.dismissAlert(a.id);
}
afterEach(reset);

const user = (id: string, content: string): any => ({ id, sender: "user", content, timestamp: "10:00" });
const answer = (id: string, content: string, more: object = {}): any =>
  ({ id, sender: "assistant", content, agent: "Tribos Orchestrator", timestamp: "10:01", steps: [], thoughts: [], selected_agents: [], ...more });
const status = (task_status: string, reason?: string) => ({ task_status: { task_status, reason } });
const done = (response: string, more: object = {}) => ({ type: "done", result: { response, thoughts: [], ...more } });
const FAILED = "> ⚠️ **Run Failed (Synthesis Error)**: No answer could be produced.";
const body = (events: object[]) => events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
const sse = (...events: object[]) => new Response(body(events), { headers: { "content-type": "text/event-stream" } });
const titles = () => alerts.currentAlerts().map((a) => a.title);

/** The page over a saved chat t1 (or none), with `stream` for the chat stream and job events. */
async function page(messages: any[], stream: (init: any) => Response, before?: (local: MapStorage) => void) {
  const local = new MapStorage();
  close.push(fakeBrowser(local, new MapStorage(), async (url, init) => {
    if (url.includes("/api/chat/stream") || url.includes("/api/jobs/")) return stream(init);
    return new Response('{"detail":"not found"}', { status: 404 });
  }));
  if (messages.length) {
    const setup = new LocalStorageService();
    setup.configure(BACKEND, "");
    setup.saveMessages("t1", messages, "The chat");
    setup.setActiveThreadId("t1");
  }
  before?.(local);
  const { default: Home } = await import("../src/app/page.tsx");
  const tree = new Tree(createElement(Home as any));
  close.push(() => tree.unmount());
  await settle();
  return {
    tree, local,
    saved() {
      const svc = new LocalStorageService();
      svc.configure(BACKEND, "");
      return svc.getMessages("t1").map((m) => m.content);
    },
    box: () => tree.find((el) => el.type === "textarea" && el.props.onChange && "value" in el.props),
    async regenerate() {
      tree.named("AnswerActions")[0].props.onRegenerate();
      await settle();
      confirm.currentConfirm()?.answer(true);
      await settle(60);
    },
    async openJob(job: object) {
      tree.named("JobsPanel")[0].props.onOpen(job);
      await settle(100);
    },
  };
}

// A job that was cancelled and resumed -------------------------------------------------------------------------------

const job = { job_id: "j1", run_id: "run_2", status: "succeeded", request: { message: "Q1", thread_id: "t1" } };
const queued = answer("n1", "> Queued", { agent: "Background jobs", job_id: "j1" });
const FIRST = [
  { type: "job", job_id: "j1", status: "queued", run_id: "run_1" },
  { type: "run_control", run_id: "run_1" },
  { type: "content_delta", delta: "Half" },
  { type: "job", job_id: "j1", status: "cancelled", run_id: "run_1" },
  done("Half (stopped)", status("cancelled")),
];
const second = (...end: object[]) => [
  { type: "job", job_id: "j1", status: "queued", run_id: "run_2", resumed: true },
  { type: "run_control", run_id: "run_2" },
  { type: "content_delta", delta: "Full" },
  ...end,
];

test("a job that was cancelled and resumed shows the answer of its newest run", async () => {
  for (const before of [queued, answer("a1", "Half (stopped)", { job_id: "j1", run_id: "run_1", ...status("cancelled") })]) {
    const p = await page([user("q1", "Q1"), before, user("q2", "Q2"), answer("a2", "A2")], () => sse(...FIRST, ...second(done("The full answer", status("completed")))));
    for (let i = 0; i < 2; i++) {
      await p.openJob(job);
      assert.deepEqual(p.saved(), ["Q1", "The full answer", "Q2", "A2"]);
      assert.deepEqual(titles(), []);
    }
    reset();
  }
});

test("a job that was only cancelled shows what it had, and the text of a stopped run is not added to the next one", async () => {
  let p = await page([user("q1", "Q1"), queued], () => sse(...FIRST));
  await p.openJob({ ...job, run_id: "run_1", status: "cancelled" });
  assert.deepEqual(p.saved(), ["Q1", "Half (stopped)"]);
  reset();
  p = await page([user("q1", "Q1"), queued], () => sse(...FIRST, ...second({ type: "error", detail: "No key." })));
  await p.openJob({ ...job, status: "failed" });
  assert.match(p.saved()[1], /^Full\n\n> .*No key\./);
});

test("a resumed run that ends without an answer does not take the place of the stopped one", async () => {
  const half = answer("a1", "Half (stopped)", { job_id: "j1", run_id: "run_1", ...status("cancelled") });
  for (const end of [done(FAILED, status("failed")), done("Less", status("cancelled")), { type: "error", detail: "No key." }]) {
    const p = await page([user("q1", "Q1"), half], () => sse(...FIRST, ...second(end)));
    await p.openJob(job);
    assert.deepEqual(p.saved(), ["Q1", "Half (stopped)"]);
    assert.deepEqual(titles(), ["The earlier answer of this job is kept"]);
    reset();
  }
  const result = (content: string, more = {}) => ({ content, empty: false, ...more });
  assert.equal(keepsJobAnswer([half], "j1", result("Full")), false);
  assert.equal(keepsJobAnswer([half], "j1", result("Half (stopped)", status("cancelled"))), false); // the same run again
  assert.equal(keepsJobAnswer([{ ...half, content: "> Stopped before the answer started." }], "j1", result(FAILED, status("failed"))), false);
});

test("the job stream goes on after a drop behind the first answer, and asks no more after the last one", async () => {
  const asked: string[] = [];
  close.push(fakeBrowser(new MapStorage(), new MapStorage(), async (url) => {
    asked.push(new URL(url).search);
    const numbered = [...FIRST, ...second(done("The full answer"))].map((e, i) => ({ seq: i + 1, ...e }));
    if (asked.length > 1) return sse(...numbered.slice(FIRST.length));
    const chunks = [body(numbered.slice(0, FIRST.length))];
    return new Response(new ReadableStream({
      pull(c) {
        const next = chunks.shift();
        if (next) c.enqueue(new TextEncoder().encode(next));
        else c.error(new TypeError("network error"));
      },
    }), { headers: { "content-type": "text/event-stream" } });
  }));
  const seen: any[] = [];
  await streamJobEvents(BACKEND, (h) => ({ ...h }) as any, "j1", 0, (e) => void seen.push(e), undefined, { reconnectDelayMs: 1 });
  assert.deepEqual(asked, ["?after=0", `?after=${FIRST.length}`]);
  assert.equal(seen.at(-1).result.response, "The full answer");
});

// A slow engine ------------------------------------------------------------------------------------------------------

test("text typed while the engine of a new installation starts stays when the engine is there", async () => {
  let reply: () => Promise<unknown> = () => Promise.reject("The Tribos engine did not start in time.");
  const p = await page([], () => sse(), () => {
    (globalThis as any).window.__TAURI__ = { core: { invoke: (c: string) => (c === "backend_info" ? reply() : Promise.resolve([])) } };
  });
  const text = "My long first question about a beam";
  p.box().props.onChange({ target: { value: text, style: {}, selectionStart: 5 } });
  await settle(600);
  assert.equal(p.box().props.value, text);
  reply = () => Promise.resolve({ url: BACKEND, token: "t" });
  await settle(1200);
  assert.equal(p.box().props.value, text);
  assert.equal([...p.local.map.keys()].filter((k) => k.includes("draft")).length, 1);
});

// A retry of a failed answer -----------------------------------------------------------------------------------------

test("a question back or half an answer takes the place of a mere failure notice", async () => {
  const failed = [user("q1", "Q1"), answer("a1", FAILED, status("failed", "rate limit"))];
  const clarification = { question: "Which steel?", options: ["S235", "S355"] };
  let p = await page(failed, () => sse(done("Which steel?", { ...status("needs_input"), execution_artifacts: { clarification } })));
  await p.regenerate();
  assert.deepEqual(p.saved(), ["Q1", "Which steel?"]);
  assert.equal(p.tree.named("ClarificationChips").length, 1);
  assert.deepEqual(titles(), []);
  reset();
  p = await page(failed, (init) => new Response(new ReadableStream({
    start(c) {
      c.enqueue(new TextEncoder().encode(body([{ type: "content_delta", delta: "A long useful part" }])));
      init.signal.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
    },
  }), { headers: { "content-type": "text/event-stream" } }));
  await p.regenerate();
  p.tree.find((el) => el.props?.["aria-label"] === "Stop the run" && el.props.onClick).props.onClick();
  await settle(100);
  assert.match(p.saved()[1], /^A long useful part\n\n> Stopped/);
});

test("what is worth keeping when a question is asked again", () => {
  const keeps = (...after: any[]) => replacesTurns([user("q1", "Q1"), ...after], 0);
  assert.equal(keeps(answer("a", FAILED, status("failed"))), false);
  assert.equal(keeps(answer("a", EMPTY_ANSWER_TEXT, status("failed"))), false);
  assert.equal(keeps(answer("a", "> Request not accepted.", { agent: "System" })), false);
  assert.equal(keeps(answer("a", "Half\n\n> The answer stopped early", status("failed"))), true);
  assert.equal(keeps(answer("a", "Half", status("cancelled"))), true);
  assert.equal(keeps(answer("a", "> A quotation is an answer")), true);
  assert.equal(keeps(answer("a", FAILED, status("failed")), user("q2", "Q2")), true);
});

// A database that did not open ---------------------------------------------------------------------------------------

test("deleting all chats says when saved ones could not be opened and stay", async () => {
  for (const seen of [true, false]) {
    const p = await page([user("q1", "Q1"), answer("a1", "A1")], () => sse(), (local) => seen && local.setItem("tribos-history-db", "1"));
    p.tree.named("CommandPalette")[0].props.actions.find((a: any) => a.id === "settings").run();
    await settle();
    p.tree.named("SettingRow").find((el) => el.props.label === "Delete all chats")!.props.children({ id: "x" }).props.onClick();
    await settle();
    assert.equal(/could not be opened in this start are not deleted/.test(confirm.currentConfirm()!.detail!), seen);
    reset();
  }
});
