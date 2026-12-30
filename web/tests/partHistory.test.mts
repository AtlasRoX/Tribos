// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// What the user wrote stays: where and how long chats are kept, questions asked again, and answers of background jobs.
import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { Tree, MapStorage, fakeBrowser, settle } from "./renderTree.mts";
import { chatNames } from "../src/lib/historyChange.ts";
import { finishedJobAnswer, jobPlace, replacedTurns, withJobMessage } from "../src/lib/chatTurns.ts";

const { LocalStorageService } = await import("../src/services/localStorageService.ts");
const confirm = await import("../src/lib/confirm.ts");
const alerts = await import("../src/lib/alerts.ts");
const PREFS = "tribos_history_prefs_v1";
const DAY = 86_400_000;

let close: (() => void)[] = [];
afterEach(() => {
  for (const f of close.reverse()) f();
  close = [];
  confirm.currentConfirm()?.answer(false);
  for (const a of alerts.currentAlerts()) alerts.dismissAlert(a.id);
});

const noServer = () => Promise.reject(new TypeError("Failed to fetch"));
function browser(options: { room?: number; fetch?: (url: string, init?: any) => Promise<Response> } = {}) {
  const local = new MapStorage();
  const session = new MapStorage(options.room);
  close.push(fakeBrowser(local, session, options.fetch ?? noServer));
  return { local, session };
}

const user = (id: string, content: string, more: object = {}): any => ({ id, sender: "user", content, timestamp: "10:00", ...more });
const answer = (id: string, content: string, more: object = {}): any =>
  ({ id, sender: "assistant", content, agent: "Tribos Orchestrator", timestamp: "10:01", steps: [], thoughts: [], selected_agents: [], ...more });

/** Saves a chat that was last changed `days` ago. */
function chat(svc: InstanceType<typeof LocalStorageService>, store: MapStorage, id: string, days: number, more: object = {}, text = "x") {
  svc.saveMessages(id, [user(`${id}q`, `Question ${id}`), answer(`${id}a`, text)], `Chat ${id}`);
  const key = [...store.map.keys()].find((k) => k.startsWith("tribos_investigations_v2"))!;
  const at = new Date(Date.now() - days * DAY).toISOString();
  store.setItem(key, JSON.stringify(JSON.parse(store.getItem(key)!).map((i: any) => (i.id === id ? { ...i, updatedAt: at, ...more } : i))));
}
const ids = (svc: InstanceType<typeof LocalStorageService>) => svc.getInvestigations().map((i) => i.id).sort();

// How long chats are kept -------------------------------------------------------------------------------------------

test("without a chosen period no chat is ever deleted, also when the old default of 30 days is stored", () => {
  for (const stored of [null, { mode: "device", retentionDays: 30 }]) {
    const { local } = browser();
    if (stored) local.setItem(PREFS, JSON.stringify(stored));
    const svc = new LocalStorageService();
    svc.configure("http://127.0.0.1:8000", "");
    chat(svc, local, "old", 400);
    svc.configure("http://127.0.0.1:8000", "");
    assert.deepEqual(ids(svc), ["old"]);
    assert.equal(svc.getHistoryPrefs().retentionDays, 0);
    // Another setting must not bring the period back.
    svc.setHistoryPrefs({ mode: "session" });
    assert.equal(svc.getHistoryPrefs().retentionDays, 0);
  }
});

test("a chosen period is kept, 30 days included, and spares pinned chats and chats in a project", () => {
  const { local } = browser();
  const svc = new LocalStorageService();
  svc.configure("http://127.0.0.1:8000", "");
  svc.setHistoryPrefs({ retentionDays: 30 });
  assert.equal(new LocalStorageService().getHistoryPrefs().retentionDays, 30);
  chat(svc, local, "pinned", 31, { pinned: true });
  chat(svc, local, "project", 45, { projectId: "prj_0123456789abcdef" });
  chat(svc, local, "plain", 31);
  chat(svc, local, "fresh", 29);
  svc.configure("http://127.0.0.1:8000", "");
  assert.deepEqual(ids(svc), ["fresh", "pinned", "project"]);
  local.setItem(PREFS, JSON.stringify({ mode: "device", retentionDays: 7 })); // never a default: the user chose it
  assert.equal(svc.getHistoryPrefs().retentionDays, 7);
});

// Where chats are kept ----------------------------------------------------------------------------------------------

test("a history that does not fit until closing stays on the device, whole, and a notice says so", () => {
  const { local, session } = browser({ room: 5000 });
  session.setItem("tribos_other", "stays");
  const svc = new LocalStorageService();
  svc.configure("http://127.0.0.1:8000", "");
  for (const id of ["a", "b", "c", "d"]) chat(svc, local, id, 0, {}, "z".repeat(2000));
  const before = new Map(local.map);
  const notices: string[] = [];
  svc.subscribe((n) => notices.push(n.kind));
  assert.equal(svc.setHistoryPrefs({ mode: "session" }).mode, "device");
  assert.deepEqual(notices, ["not_moved"]);
  assert.deepEqual([...local.map].sort(), [...before].sort());
  assert.deepEqual([...session.map], [["tribos_other", "stays"]]);
  for (const id of ["a", "b", "c", "d"]) assert.equal(svc.getMessages(id).length, 2);
});

test("a history that fits moves whole, and back again", () => {
  const { local, session } = browser();
  const svc = new LocalStorageService();
  svc.configure("http://127.0.0.1:8000", "");
  chat(svc, local, "a", 0);
  svc.saveDraft("a", "half a question");
  svc.setHistoryPrefs({ mode: "session" });
  assert.equal([...local.map.keys()].some((k) => k.includes("messages") || k.includes("draft")), false);
  assert.equal(svc.getMessages("a").length, 2);
  svc.setHistoryPrefs({ mode: "device" });
  assert.equal(session.map.size, 0);
  assert.equal(svc.getMessages("a").length, 2);
  assert.equal(svc.getDraft("a"), "half a question");
});

// The page ----------------------------------------------------------------------------------------------------------

/** The page over a saved chat, with a server that answers `/api/chat/stream` and the jobs as given. */
async function page(messages: any[], stream: () => Response | Promise<Response>, prefs?: object) {
  const local = browser({
    fetch: async (url, init) => {
      if (url.includes("/api/chat/stream") || url.includes("/api/jobs/")) {
        const response = await stream();
        if (init?.signal?.aborted) throw new DOMException("aborted", "AbortError");
        return response;
      }
      if (url.endsWith("/api/chat")) throw new TypeError("Failed to fetch");
      return new Response('{"detail":"not found"}', { status: 404 });
    },
  }).local;
  const setup = new LocalStorageService();
  setup.configure("http://127.0.0.1:8000", "");
  setup.saveMessages("t1", messages, "The chat");
  chat(setup, local, "old", 14);
  setup.setActiveThreadId("t1");
  if (prefs) local.setItem(PREFS, JSON.stringify(prefs));
  const { default: Home } = await import("../src/app/page.tsx");
  const tree = new Tree(createElement(Home as any));
  close.push(() => tree.unmount());
  await settle();
  tree.named("CommandPalette")[0].props.actions.find((a: any) => a.id === "settings").run();
  await settle();
  return {
    tree,
    saved: (id = "t1") => new LocalStorageServiceAt().getMessages(id).map((m) => m.content),
    shown: () => tree.filter((el) => el.props?.["data-message-id"]).map((el) => el.props["data-message-id"] as string),
    regenerate: (i: number) => tree.named("AnswerActions")[i].props.onRegenerate(),
    select: (label: string) => tree.named("SettingRow").find((el) => el.props.label === label)!.props.children({ id: "x" }),
  };
}
class LocalStorageServiceAt extends LocalStorageService {
  constructor() {
    super();
    this.configure("http://127.0.0.1:8000", "");
  }
}
const sse = (...events: object[]) => new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""), { headers: { "content-type": "text/event-stream" } });
const done = (response: string, more: object = {}) => ({ type: "done", result: { response, thoughts: [], ...more } });
const three = [user("q1", "Q1"), answer("a1", "A1"), user("q2", "Q2"), answer("a2", "A2"), user("q3", "Q3"), answer("a3", "A3")];
const THREE = ["Q1", "A1", "Q2", "A2", "Q3", "A3"];

test("regenerating an earlier answer asks first, names what goes, and changes nothing on no", async () => {
  const p = await page(three, () => sse(done("New")));
  p.regenerate(0);
  await settle();
  assert.match(confirm.currentConfirm()!.detail!, /the 2 questions after it with their answers/);
  confirm.currentConfirm()!.answer(false);
  await settle();
  assert.deepEqual(p.saved(), THREE);
  assert.deepEqual(p.shown(), ["q1", "a1", "q2", "a2", "q3", "a3"]);
});

test("a refused, dropped, cut or empty new answer leaves every turn stored and shown", async () => {
  const failures: [string, () => Response | Promise<Response>][] = [
    ["503", () => new Response('{"detail":"The engine is starting."}', { status: 503 })],
    ["dropped", () => { throw new TypeError("Failed to fetch"); }],
    ["cut before any text", () => sse({ type: "thought", data: { id: "1", title: "Plan", status: "running" } })],
    ["cut in the text", () => sse({ type: "content_delta", delta: "Half an" })],
    ["empty", () => sse(done(""))],
    ["error event", () => sse({ type: "error", detail: "The model failed." })],
  ];
  for (const [name, stream] of failures) {
    const p = await page(three, stream);
    p.regenerate(0);
    await settle();
    confirm.currentConfirm()!.answer(true);
    await settle(80);
    assert.deepEqual(p.saved(), THREE, name);
    assert.deepEqual(p.shown(), ["q1", "a1", "q2", "a2", "q3", "a3"], name);
    assert.ok(alerts.currentAlerts().some((a) => a.tone === "error" && a.title === "No new answer: your chat is as it was before"), name);
    for (const f of close.reverse()) f();
    close = [];
    for (const a of alerts.currentAlerts()) alerts.dismissAlert(a.id);
  }
});

test("the old turns stay saved until the new answer has arrived, then it replaces them", async () => {
  let arrive = (_: Response) => {};
  const p = await page(three, () => new Promise((resolve) => (arrive = resolve)));
  p.regenerate(0);
  await settle();
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.deepEqual(p.saved(), THREE); // a reload now loses nothing
  assert.equal(p.shown().length, 1);
  arrive(sse(done("New")));
  await settle(80);
  assert.deepEqual(p.saved(), ["Q1", "New"]);
});

test("the last answer is regenerated without a question, and comes back when that fails", async () => {
  const p = await page(three, () => new Response("{}", { status: 503 }));
  p.regenerate(2);
  await settle(80);
  assert.equal(confirm.currentConfirm(), null);
  assert.deepEqual(p.saved(), THREE);
});

test("a changed question asks before later questions go, and its text is not lost when it fails", async () => {
  const p = await page(three, () => new Response("{}", { status: 503 }));
  p.tree.named("PromptActions")[1].props.onEdit();
  await settle();
  p.tree.named("PromptEditor")[0].props.onSubmit("Q2 for steel");
  await settle();
  assert.match(confirm.currentConfirm()!.detail!, /the question after it \(“Q3”\) with its answer/);
  confirm.currentConfirm()!.answer(false);
  await settle();
  assert.equal(p.tree.named("PromptEditor").length, 1); // the editor stays open with its text
  p.tree.named("PromptEditor")[0].props.onSubmit("Q2 for steel");
  await settle();
  confirm.currentConfirm()!.answer(true);
  await settle(80);
  assert.deepEqual(p.saved(), THREE);
  assert.equal(p.tree.named("PromptEditor")[0].props.initial, "Q2 for steel");
});

test("a shorter period deletes nothing before the user agreed to the number of chats", async () => {
  const p = await page(three, () => sse(), { mode: "device", retentionDays: 90 });
  const choose = (days: string) => p.select("Delete a chat after").props.onChange({ target: { value: days } });
  choose("7");
  await settle();
  assert.equal(confirm.currentConfirm()!.title, "Delete 1 chat now?");
  assert.match(confirm.currentConfirm()!.detail!, /“Chat old”/);
  assert.equal(p.saved("old").length, 2);
  confirm.currentConfirm()!.answer(false);
  await settle();
  assert.equal(p.saved("old").length, 2);
  assert.equal(p.select("Delete a chat after").props.value, "90");
  choose("30"); // nothing is that old: no question
  await settle();
  assert.equal(confirm.currentConfirm(), null);
  assert.equal(p.select("Delete a chat after").props.value, "30");
  choose("1");
  await settle();
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.equal(p.saved("old").length, 0);
  assert.deepEqual(p.saved(), THREE);
});

test("keeping chats for a shorter time than on the device is asked first", async () => {
  const p = await page(three, () => sse());
  const choose = (mode: string) => p.select("Keep chats").props.onChange({ target: { value: mode } });
  for (const [mode, title] of [["session", /^Keep 2 chats only until/], ["off", /^Stop keeping 2 chats\?/]] as const) {
    choose(mode);
    await settle();
    assert.match(confirm.currentConfirm()!.title, title);
    confirm.currentConfirm()!.answer(false);
    await settle();
    assert.equal(p.select("Keep chats").props.value, "device");
  }
  choose("session");
  await settle();
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.equal(p.select("Keep chats").props.value, "session");
  assert.deepEqual(p.saved(), THREE);
});

// Background jobs ---------------------------------------------------------------------------------------------------

const queued = answer("n1", "> Queued", { agent: "Background jobs", job_id: "j1" });
const job = { job_id: "j1", run_id: "run_1", status: "succeeded", request: { message: "Q1", thread_id: "t1" } };

test("the answer of a background job stands below its own question, once", async () => {
  const p = await page([user("q1", "Q1"), queued, user("q2", "Q2"), answer("a2", "A2")], () => sse({ type: "run_control", run_id: "run_1" }, done("A1")));
  const open = async () => {
    p.tree.named("JobsPanel")[0].props.onOpen(job);
    await settle(80);
  };
  await open();
  assert.deepEqual(p.saved(), ["Q1", "A1", "Q2", "A2"]);
  await open();
  await open();
  assert.deepEqual(p.saved(), ["Q1", "A1", "Q2", "A2"]);
  assert.equal(p.shown().length, 4);
});

test("a job that cannot be followed leaves a note in the same place, never at the end", async () => {
  const p = await page([user("q1", "Q1"), queued, user("q2", "Q2"), answer("a2", "A2")], () => sse({ type: "error", detail: "No key." }));
  p.tree.named("JobsPanel")[0].props.onOpen({ ...job, status: "failed" });
  await settle(80);
  const saved = p.saved();
  assert.equal(saved.length, 4);
  assert.match(saved[1], /The background job failed/);
});

test("copies that an older version added go, and the kept one moves to its question", () => {
  const a1 = answer("a1", "A1", { job_id: "j1", run_id: "run_1" });
  const list = [user("q1", "Q1"), queued, user("q2", "Q2"), answer("a2", "A2"), a1, { ...a1, id: "a1b" }];
  assert.equal(finishedJobAnswer(list, job), a1);
  assert.deepEqual(withJobMessage(list, a1, "Q1").map((m) => m.id), ["q1", "a1", "q2", "a2"]);
});

test("a job without a note goes to its question; a job that ran again gets its new answer", () => {
  const list = [user("q1", "Same"), answer("a1", "A1"), user("q2", "Same"), user("q3", "Q3")];
  assert.deepEqual(jobPlace(list, "j1", "Same"), { index: 3, replace: false }); // the one still without an answer
  assert.deepEqual(jobPlace(list, "j1", "Q3"), { index: 4, replace: false });
  assert.deepEqual(jobPlace(list, "j1", "Not here"), { index: 4, replace: false });
  assert.deepEqual(jobPlace([user("q1", "Q1"), answer("a1", "A1"), user("q2", "Q2")], "j1", "Q1"), { index: 2, replace: false });
  const old = [user("q1", "Q1"), answer("a1", "A1", { job_id: "j1", run_id: "run_0" })];
  assert.equal(finishedJobAnswer(old, job), null);
  assert.equal(finishedJobAnswer([queued], job), null);
  assert.equal(finishedJobAnswer([answer("a1", "Half", { job_id: "j1", task_status: { task_status: "cancelled" } })], job), null);
  assert.equal(finishedJobAnswer([answer("a1", "A1", { job_id: "j1" })], { ...job, status: "running" }), null);
});

test("what goes is named in words", () => {
  assert.equal(replacedTurns(three, 4, 5), "");
  assert.equal(replacedTurns([user("q", "Q"), answer("a", "A"), answer("b", "B")], 0, 2), "the other answer to this question");
  assert.equal(replacedTurns([user("q", "Q"), answer("a", "A"), answer("b", "B")], 0), "");
  assert.equal(chatNames([{ title: "A" }, { title: "B" }]), "“A” and “B”");
  assert.equal(chatNames("ABCDE".split("").map((title) => ({ title }))), "“A”, “B”, “C” and 2 more");
});
