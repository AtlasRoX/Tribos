// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// Nothing a user has goes away by surprise: runs that fail, are stopped or ask back, deleted chats, a database that does
// not open; and what the app says when it starts slowly or closes while something runs.
import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Tree, MapStorage, fakeBrowser, settle } from "./renderTree.mts";
import { goodJobAnswer, mayReplace } from "../src/lib/chatTurns.ts";
import { activeJobs, interruptedNews } from "../src/lib/jobList.ts";
import { engineIsSlow } from "../src/lib/desktop.ts";

const { LocalStorageService } = await import("../src/services/localStorageService.ts");
const confirm = await import("../src/lib/confirm.ts");
const alerts = await import("../src/lib/alerts.ts");
const DAY = 86_400_000;
const BACKEND = "http://127.0.0.1:8000";

let close: (() => void)[] = [];
function reset() {
  for (const f of close.reverse()) f();
  close = [];
  confirm.currentConfirm()?.answer(false);
  for (const a of alerts.currentAlerts()) alerts.dismissAlert(a.id);
}
afterEach(reset);

const user = (id: string, content: string, more: object = {}): any => ({ id, sender: "user", content, timestamp: "10:00", ...more });
const answer = (id: string, content: string, more: object = {}): any =>
  ({ id, sender: "assistant", content, agent: "Tribos Orchestrator", timestamp: "10:01", steps: [], thoughts: [], selected_agents: [], ...more });
const three = [user("q1", "Q1"), answer("a1", "A1"), user("q2", "Q2"), answer("a2", "A2"), user("q3", "Q3"), answer("a3", "A3")];
const THREE = ["Q1", "A1", "Q2", "A2", "Q3", "A3"];
const FAILED = "> ⚠️ **Run Failed (Synthesis Error)**: No answer could be produced.";

const sse = (...events: object[]) => new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""), { headers: { "content-type": "text/event-stream" } });
const done = (response: string, more: object = {}) => ({ type: "done", result: { response, thoughts: [], ...more } });
const status = (task_status: string, reason?: string) => ({ task_status: { task_status, reason } });

/** A stream that sends `events` and then stays open until it is aborted or `finish` sends the rest. */
function open(...events: object[]) {
  let finish = (..._: object[]) => {};
  const respond = (init: any) => new Response(new ReadableStream({
    start(c) {
      const send = (e: object) => c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(e)}\n\n`));
      events.forEach(send);
      finish = (...rest) => {
        rest.forEach(send);
        c.close();
      };
      init.signal.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
    },
  }), { headers: { "content-type": "text/event-stream" } });
  return { respond, finish: (...rest: object[]) => finish(...rest) };
}

interface PageOptions {
  jobs?: object[];
  /** Runs before the page starts, with its browser in place. */
  before?: (local: MapStorage) => void;
}

/** The page over a saved chat t1, with a server that answers the chat stream and job events with `stream`. */
async function page(messages: any[], stream: (init: any) => Response | Promise<Response>, { jobs, before }: PageOptions = {}) {
  const local = new MapStorage();
  const asked: string[] = [];
  close.push(fakeBrowser(local, new MapStorage(), async (url, init) => {
    asked.push(`${init?.method ?? "GET"} ${new URL(url).pathname}`);
    if (url.endsWith("/api/jobs") && jobs) return new Response(JSON.stringify({ jobs }));
    if (url.includes("/api/chat/stream") || url.includes("/api/jobs/")) return stream(init);
    if (url.endsWith("/api/chat")) throw new TypeError("Failed to fetch");
    if (url.endsWith("/cancel")) return new Response("{}");
    return new Response('{"detail":"not found"}', { status: 404 });
  }));
  const setup = new LocalStorageService();
  setup.configure(BACKEND, "");
  if (messages.length) setup.saveMessages("t1", messages, "The chat");
  setup.setActiveThreadId("t1");
  before?.(local);
  const { default: Home } = await import("../src/app/page.tsx");
  const tree = new Tree(createElement(Home as any));
  close.push(() => tree.unmount());
  await settle();
  tree.named("CommandPalette")[0].props.actions.find((a: any) => a.id === "settings").run();
  await settle();
  const history = () => {
    const svc = new LocalStorageService();
    svc.configure(BACKEND, "");
    return svc;
  };
  const regenerate = async (i: number) => {
    tree.named("AnswerActions")[i].props.onRegenerate();
    await settle();
    confirm.currentConfirm()?.answer(true);
    await settle(60);
  };
  return {
    tree, local, asked, history, regenerate,
    saved: (id = "t1") => history().getMessages(id).map((m) => m.content),
    shown: () => tree.filter((el) => el.props?.["data-message-id"]).map((el) => el.props["data-message-id"] as string),
    row: (label: string) => tree.named("SettingRow").find((el) => el.props.label === label)!.props.children({ id: "x" }),
    async edit(i: number, text: string) {
      tree.named("PromptActions")[i].props.onEdit();
      await settle();
      tree.named("PromptEditor")[0].props.onSubmit(text);
      await settle();
      confirm.currentConfirm()?.answer(true);
      await settle(60);
    },
    async stop() {
      tree.find((el) => el.props?.["aria-label"] === "Stop the run" && el.props.onClick).props.onClick();
      await settle(100);
    },
  };
}
const titles = () => alerts.currentAlerts().map((a) => a.title);
const KEPT = "No new answer: your chat is as it was before";

// Asking again ------------------------------------------------------------------------------------------------------

test("a run that failed with a text, was cancelled or asked back replaces no turn", async () => {
  const runs: [string, object, "error" | "info", RegExp][] = [
    ["failed", done(FAILED, status("failed", "rate limit")), "error", /rate limit/],
    ["failed without a reason", done(FAILED, status("failed")), "error", /^Run Failed \(Synthesis Error\): No answer/],
    ["cancelled", done("Half an answer", status("cancelled")), "info", /You stopped/],
    ["asked back", done("Which steel?", status("needs_input")), "error", /asked back: Which steel\?/],
  ];
  for (const [name, event, tone, detail] of runs) {
    for (const how of ["regenerate", "edit"] as const) {
      const p = await page(three, () => sse(event));
      await (how === "regenerate" ? p.regenerate(0) : p.edit(0, "Q1 for steel"));
      assert.deepEqual(p.saved(), THREE, `${name}, ${how}`);
      assert.deepEqual(p.shown(), ["q1", "a1", "q2", "a2", "q3", "a3"], `${name}, ${how}`);
      const alert = alerts.currentAlerts().find((a) => a.title === KEPT)!;
      assert.equal(alert.tone, tone, name);
      if (how === "edit") assert.equal(p.tree.named("PromptEditor")[0].props.initial, "Q1 for steel");
      else assert.match(alert.detail!, detail);
      reset();
    }
  }
});

test("a partial answer and one without a status still replace the turns", async () => {
  for (const more of [status("partial"), status("completed_fallback"), {}]) {
    const p = await page(three, () => sse(done("New", more)));
    await p.regenerate(0);
    assert.deepEqual(p.saved(), ["Q1", "New"]);
    reset();
  }
});

test("a first question that fails keeps its notice", async () => {
  const p = await page([user("q1", "Q1")], () => sse(done(FAILED, status("failed"))));
  p.tree.named("UnansweredNotice")[0].props.onRetry();
  await settle(60);
  assert.deepEqual(p.saved(), ["Q1", FAILED]);
});

test("a stop after the first piece of a new answer brings every turn back", async () => {
  for (const how of ["earlier", "last", "changed"]) {
    const p = await page(three, open({ type: "content_delta", delta: "The" }).respond);
    if (how === "changed") await p.edit(0, "Q1 for steel");
    else await p.regenerate(how === "last" ? 2 : 0);
    await p.stop();
    assert.deepEqual(p.saved(), THREE, how);
    assert.equal(p.shown().length, 6, how);
    assert.deepEqual(alerts.currentAlerts().map((a) => [a.title, a.tone]), [[KEPT, "info"]], how);
    reset();
  }
});

test("a run that the server stops, and that still sends what it has, replaces nothing either", async () => {
  for (const last of [done("The half", status("partial")), done("The whole", status("completed")), done("The half", status("cancelled"))]) {
    const run = open({ type: "run_control", run_id: "run_1" }, { type: "content_delta", delta: "The" });
    const p = await page(three, run.respond);
    await p.regenerate(0);
    await p.stop();
    assert.ok(p.asked.includes("POST /api/agent/runs/run_1/cancel"));
    run.finish(last);
    await settle(60);
    assert.deepEqual(p.saved(), THREE);
    assert.deepEqual(titles(), [KEPT]);
    reset();
  }
});

test("a stop of a new question keeps what was written", async () => {
  const p = await page([user("q1", "Q1")], open({ type: "content_delta", delta: "The" }).respond);
  p.tree.named("UnansweredNotice")[0].props.onRetry();
  await settle(60);
  await p.stop();
  assert.match(p.saved()[1], /^The\n\n> Stopped\./);
});

test("a question without an answer is removed only after a question that names it", async () => {
  const p = await page([user("q1", "How stiff is the beam?")], () => sse());
  const remove = () => p.tree.named("UnansweredNotice")[0].props.onRemove();
  remove();
  await settle();
  assert.match(confirm.currentConfirm()!.detail!, /“How stiff is the beam\?”/);
  confirm.currentConfirm()!.answer(false);
  await settle();
  assert.equal(p.saved().length, 1);
  remove();
  await settle();
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.equal(p.saved().length, 0);
});

// Background jobs ---------------------------------------------------------------------------------------------------

const job = { job_id: "j1", run_id: "run_j1", status: "failed", request: { message: "Q1", thread_id: "t1" } };

test("a later run of a job that failed does not take the place of its good answer", async () => {
  for (const [last, tone] of [[done(FAILED, status("failed", "rate limit")), "error"], [done("", {}), "error"], [done("Half", status("cancelled")), "info"]] as const) {
    const p = await page([user("q1", "Q1"), answer("a1", "Good A1", { job_id: "j1", run_id: "run_0" }), user("q2", "Q2"), answer("a2", "A2")],
      () => sse({ type: "run_control", run_id: "run_j1" }, last));
    p.tree.named("JobsPanel")[0].props.onOpen(job);
    await settle(80);
    assert.deepEqual(p.saved(), ["Q1", "Good A1", "Q2", "A2"]);
    assert.deepEqual(alerts.currentAlerts().map((a) => [a.title, a.tone]), [["The earlier answer of this job is kept", tone]]);
    reset();
  }
});

test("a job's failure is shown when there is no good answer, and a new answer replaces the old one", async () => {
  const at = (before: any) => [user("q1", "Q1"), before, user("q2", "Q2"), answer("a2", "A2")];
  const note = answer("n1", "> Queued", { agent: "Background jobs", job_id: "j1" });
  const failed = answer("a1", "Old failure", { job_id: "j1", run_id: "run_0", ...status("failed") });
  const good = answer("a1", "Old A1", { job_id: "j1", run_id: "run_0" });
  for (const [before, last, now] of [[note, done(FAILED, status("failed")), FAILED], [failed, done(FAILED, status("failed")), FAILED], [good, done("New A1"), "New A1"]] as const) {
    const p = await page(at(before), () => sse({ type: "run_control", run_id: "run_j1" }, last));
    p.tree.named("JobsPanel")[0].props.onOpen(job);
    await settle(80);
    assert.deepEqual(p.saved(), ["Q1", now, "Q2", "A2"]);
    reset();
  }
});

test("what counts as an answer", () => {
  assert.equal(mayReplace({ content: "42", empty: false }), true);
  assert.equal(mayReplace({ content: "-", empty: true }), false);
  assert.equal(goodJobAnswer([answer("n", "> Queued", { agent: "Background jobs", job_id: "j1" })], "j1"), undefined);
  assert.equal(goodJobAnswer([answer("a", "Half", { job_id: "j1", ...status("cancelled") })], "j1"), undefined);
});

test("jobs that the last close cut off are told once, with a way to them, and the shell knows of running ones", async () => {
  const list = [
    { job_id: "a", run_id: "r1", status: "interrupted", title: "Heat pipe", error: "The server restarted while the job was running." },
    { job_id: "b", run_id: "r2", status: "interrupted", title: "Beam", error: "The server stopped while the job was running." },
    { job_id: "c", run_id: "r3", status: "interrupted", origin: "campaign", title: "Step 2", error: "The server restarted while the job was running." },
  ] as any[];
  const first = interruptedNews(list, []);
  assert.equal(first.alert!.title, "2 background jobs were interrupted");
  assert.match(first.alert!.detail!, /^“Heat pipe”, “Beam”\. .* Resume them from Jobs\.$/);
  assert.equal(interruptedNews(list, first.told).alert, null);
  // Resumed, and cut off again: that is news.
  assert.equal(interruptedNews([{ ...list[0], run_id: "r9" }], first.told).alert!.title, "A background job was interrupted");
  assert.deepEqual(activeJobs([{ job_id: "x", status: "running", origin: "campaign" }, { job_id: "y", status: "queued" }, list[0]]).map((j) => j.job_id), ["y"]);

  let told: string | null = null;
  for (const expected of [["2 background jobs were interrupted"], []]) {
    const p = await page(three, () => sse(), { jobs: list, before: (local) => told && local.setItem("tribos-interrupted-jobs", told) });
    assert.deepEqual(titles(), expected);
    if (expected.length) assert.equal(alerts.currentAlerts()[0].action!.label, "Show jobs");
    told = p.local.getItem("tribos-interrupted-jobs");
    reset();
  }
});

// Deleting ----------------------------------------------------------------------------------------------------------

test("a shorter period also asks about the chat that is open, which goes at the next start", async () => {
  const age = (local: MapStorage, days: number) => {
    const key = [...local.map.keys()].find((k) => k.startsWith("tribos_investigations_v2"))!;
    const updatedAt = new Date(Date.now() - days * DAY).toISOString();
    local.setItem(key, JSON.stringify(JSON.parse(local.getItem(key)!).map((i: any) => ({ ...i, updatedAt }))));
  };
  const p = await page(three, () => sse(), { before: (local) => age(local, 60) });
  const choose = (days: string) => p.row("Delete a chat after").props.onChange({ target: { value: days } });
  choose("7");
  await settle();
  assert.equal(confirm.currentConfirm()!.title, "Delete “The chat” later?");
  assert.match(confirm.currentConfirm()!.detail!, /open now.*the next time this page is loaded/);
  confirm.currentConfirm()!.answer(false);
  await settle();
  assert.equal(p.row("Delete a chat after").props.value, "0");
  assert.deepEqual(p.saved(), THREE); // a new start
  // With another old chat, both are named and only the other one goes now.
  p.history().saveMessages("t2", [user("x", "X")], "Other");
  age(p.local, 60);
  choose("7");
  await settle();
  assert.equal(confirm.currentConfirm()!.title, "Delete 1 chat now?");
  assert.match(confirm.currentConfirm()!.detail!, /“Other” had no new message.*“The chat”, which is open now, is deleted the next time/);
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.ok([...p.local.map.keys()].some((k) => k.endsWith("__t1")));
  assert.ok(![...p.local.map.keys()].some((k) => k.endsWith("__t2")));
});

test("deleting all chats stops the running answer, which does not bring its chat back", async () => {
  for (const messages of [[user("q1", "Q1")], three]) {
    const run = open({ type: "content_delta", delta: "The" });
    const p = await page(messages, run.respond);
    if (messages === three) await p.regenerate(0);
    else p.tree.named("UnansweredNotice")[0].props.onRetry();
    await settle(60);
    p.row("Delete all chats").props.onClick();
    await settle();
    assert.match(confirm.currentConfirm()!.detail!, /1 chat goes, also pinned.*on screen now stops/);
    confirm.currentConfirm()!.answer(true);
    await settle(100);
    assert.deepEqual(p.history().getInvestigations(), []);
    assert.ok(![...p.local.map.keys()].some((k) => k.startsWith("tribos_thread_messages")));
    assert.deepEqual(p.shown(), []);
    assert.deepEqual(titles(), []); // no word about a chat that is "as it was before"
    reset();
  }
});

test("after the only chat was deleted, an empty one with a new id takes its place, and keeps its answers", async () => {
  const p = await page(three, () => sse(done("New")));
  p.tree.named("Sidebar")[0].props.onDelete("t1");
  await settle();
  assert.equal(confirm.currentConfirm()!.title, "Delete “The chat”?");
  confirm.currentConfirm()!.answer(true);
  await settle();
  assert.deepEqual(p.shown(), []);
  p.tree.find((el) => el.type === "textarea").props.onChange({ target: { value: "Q9", style: {} } });
  await settle();
  p.tree.find((el) => el.type === "form" && el.props.onSubmit).props.onSubmit({ preventDefault: () => {} });
  await settle(80);
  const chats = p.history().getInvestigations();
  assert.equal(chats.length, 1);
  assert.notEqual(chats[0].id, "t1");
  assert.deepEqual(p.saved(chats[0].id), ["Q9", "New"]);
});

// A database that does not open --------------------------------------------------------------------------------------

/** A browser with a database in `disk`; `works.db` false makes the next start fail to open it. */
function database() {
  const disk = new Map<string, string>();
  const local = new MapStorage();
  const works = { db: true };
  const reply = (value: unknown, error?: Error) => {
    const r: any = {};
    queueMicrotask(() => (error ? ((r.error = error), r.onerror?.()) : ((r.result = value), r.onsuccess?.())));
    return r;
  };
  const db = {
    objectStoreNames: { contains: () => true },
    transaction() {
      const tx: any = {
        objectStore: () => ({
          getAllKeys: () => reply([...disk.keys()]), getAll: () => reply([...disk.values()]),
          put: (v: string, k: string) => disk.set(k, v), delete: (k: string) => disk.delete(k),
        }),
      };
      setTimeout(() => tx.oncomplete?.(), 0);
      return tx;
    },
  };
  const g = globalThis as any;
  close.push(fakeBrowser(local, new MapStorage(), () => Promise.reject(new TypeError("offline"))));
  g.window.addEventListener = () => {};
  const open = () => (works.db ? reply(db) : reply(null, new Error("UnknownError")));
  // Without the channel between tabs: Node's own would keep the test process alive.
  for (const [name, value] of [["indexedDB", { open }], ["BroadcastChannel", undefined]] as const) {
    const before = Object.getOwnPropertyDescriptor(g, name);
    Object.defineProperty(g, name, { configurable: true, value });
    close.push(() => (before ? Object.defineProperty(g, name, before) : delete g[name]));
  }
  const start = async (opens = true) => {
    works.db = opens;
    const svc = new LocalStorageService();
    const notices: string[] = [];
    svc.subscribe((n) => notices.push(n.kind));
    await svc.whenReady();
    svc.configure(BACKEND, "");
    await settle(20);
    return { svc, notices, ids: () => svc.getInvestigations().map((i) => i.id).sort() };
  };
  return { disk, local, start };
}
const turn = (text: string) => [user(`u${text}`, text), answer(`a${text}`, `Answer ${text}`)];

test("chats written while the database did not open join the others at the next start", async () => {
  const { local, start } = database();
  const a = await start();
  a.svc.saveMessages("t1", turn("one"), "One");
  a.svc.setPinned("t1", true);
  a.svc.saveDraft("t1", "draft one");
  await settle(20);
  const bad = await start(false);
  assert.deepEqual([bad.ids(), bad.notices], [[], ["not_opened"]]);
  bad.svc.saveMessages("t2", turn("two"), "Two");
  bad.svc.saveMessages("t1", turn("three"), "One again"); // the answer of a job of t1, opened in this start
  bad.svc.saveDraft("t1", "draft two");
  for (let n = 0; n < 2; n++) {
    const good = await start();
    assert.deepEqual([good.ids(), good.notices], [["t1", "t2"], []]);
    assert.deepEqual(good.svc.getMessages("t1").map((m) => m.id), ["uone", "aone", "uthree", "athree"]);
    const t1 = good.svc.getInvestigations().find((i) => i.id === "t1")!;
    assert.deepEqual([t1.title, t1.pinned], ["One", true]);
    assert.equal(good.svc.getMessages("t2").length, 2);
    assert.equal(good.svc.getDraft("t1"), "draft one\n\ndraft two");
    assert.deepEqual([...local.map.keys()].filter((k) => k.startsWith("tribos_")), []);
  }
});

test("an old copy in localStorage neither replaces nor adds to a newer chat", async () => {
  const { local, start } = database();
  const a = await start();
  a.svc.saveMessages("t1", turn("old"), "One");
  await settle(20);
  const copy = [...(a.svc as any).idb.map as Map<string, string>];
  await settle(5);
  a.svc.saveMessages("t1", turn("new"), "One");
  await settle(20);
  for (const [k, v] of copy) local.setItem(k, v);
  const b = await start();
  assert.deepEqual(b.svc.getMessages("t1").map((m) => m.id), ["unew", "anew"]);
});

test("a browser that never opens the database keeps its chats and is not warned about them at every start", async () => {
  const { start } = database();
  (await start(false)).svc.saveMessages("t1", turn("one"), "One");
  const again = await start(false);
  assert.deepEqual([again.ids(), again.notices], [["t1"], []]);
});

test("chats whose messages are saved but which no list names come back once, deleted ones do not", async () => {
  const { disk, start } = database();
  const a = await start();
  for (const id of ["t1", "t2", "t3"]) a.svc.saveMessages(id, turn(`Question of ${id}`), id);
  a.svc.deleteInvestigation("t3");
  a.svc.setHistoryPrefs({ retentionDays: 7 });
  await settle(20);
  const key = [...disk.keys()].find((k) => k.startsWith("tribos_investigations"))!;
  disk.set(key, JSON.stringify(JSON.parse(disk.get(key)!).filter((i: any) => i.id !== "t2"))); // as version 1.6.11 left it
  const b = await start();
  assert.deepEqual([b.ids(), b.notices], [["t1", "t2"], ["recovered"]]);
  assert.equal(b.svc.getInvestigations().find((i) => i.id === "t2")!.title, "Question of t2");
  assert.deepEqual((await start()).notices, []);
});

// The Windows app ---------------------------------------------------------------------------------------------------

test("a slow engine is asked again until it is there; a broken one offers a restart", async () => {
  const rust = readFileSync(new URL("../../desktop/src-tauri/src/backend.rs", import.meta.url), "utf8");
  const timeout = /Err\(_\) => Err\("([^"]+)"/.exec(rust)![1];
  assert.equal(engineIsSlow(new Error(timeout)), true);
  assert.equal(engineIsSlow(new Error("The Tribos engine stopped.")), false);

  const calls: string[] = [];
  let reply: () => Promise<unknown> = () => Promise.reject(timeout);
  const shell = () => {
    (globalThis as any).window.__TAURI__ = { core: { invoke: (command: string) => (calls.push(command), command === "backend_info" ? reply() : Promise.resolve([])) } };
  };
  const p = await page([], () => sse(), { before: shell });
  const banner = () => p.tree.filter((el) => el.props?.className === "backend-banner").map((el) => p.tree.text(el)).join("");
  assert.match(banner(), /still starting/);
  assert.doesNotMatch(banner(), /Restart engine/);
  reply = () => Promise.resolve({ url: BACKEND, token: "t" });
  await settle(1100);
  assert.equal(banner(), "");
  assert.equal(calls.filter((c) => c === "backend_info").length, 2);
  reset();

  reply = () => Promise.reject("The Tribos engine stopped.");
  calls.length = 0;
  const q = await page([], () => sse(), { before: shell });
  const bar = () => q.tree.filter((el) => el.props?.className === "backend-banner")[0];
  assert.match(q.tree.text(bar()), /The Tribos engine stopped\. Restart engine/);
  reply = () => Promise.resolve({ url: BACKEND, token: "t" });
  q.tree.find((el) => el.type === "button" && q.tree.text(el) === "Restart engine").props.onClick();
  await settle(60);
  assert.ok(calls.includes("restart_backend"));
  assert.equal(bar(), undefined);
});

test("the close question names what runs, goes away when that ends, and never blocks the next one", async () => {
  close.push(fakeBrowser(new MapStorage(), new MapStorage(), () => Promise.reject(new TypeError("offline"))));
  const g = globalThis as any;
  const attributes = new Set<string>();
  let changed = () => {};
  Object.assign(g.document.documentElement, { hasAttribute: (n: string) => attributes.has(n), setAttribute: () => {}, removeAttribute: () => {} });
  g.MutationObserver = class { constructor(f: () => void) { changed = f; } observe() {} disconnect() {} };
  close.push(() => delete g.MutationObserver);
  const calls: string[] = [];
  g.window.__TAURI__ = { core: { invoke: async (command: string, args: any) => void calls.push(command === "set_answering" ? `busy ${args.answering}` : command) } };
  const set = async (name: string, on: boolean) => {
    if (on) attributes.add(name);
    else attributes.delete(name);
    changed();
    await settle(5);
  };
  const { WindowControls } = await import("../src/components/WindowControls.tsx");
  const tree = new Tree(createElement(WindowControls));
  close.push(() => tree.unmount());
  await settle(5);
  const press = async () => {
    tree.find((el) => el.props?.["aria-label"] === "Close").props.onClick();
    await settle(5);
  };

  await set("data-answering", true);
  await press();
  assert.match(confirm.currentConfirm()!.detail!, /answer is still being written/);
  await set("data-answering", false);
  assert.equal(confirm.currentConfirm(), null);
  assert.ok(!calls.includes("plugin:window|close"));
  assert.equal(calls.at(-1), "busy false");

  await set("data-job-running", true);
  assert.equal(calls.at(-1), "busy true");
  await press();
  assert.match(confirm.currentConfirm()!.detail!, /^A background job is not finished\. It stops/);
  confirm.currentConfirm()!.answer(false);
  await settle(5);
  await press();
  confirm.currentConfirm()!.answer(true);
  await settle(5);
  assert.equal(calls.at(-1), "plugin:window|close");
});

test("a dialog that closes by itself answers no, but not for the question that follows", async () => {
  const { ConfirmDialog } = await import("../src/components/ConfirmDialog.tsx");
  const dialog = (tree: Tree) => tree.find((el) => el.type === "dialog");
  const tree = new Tree(createElement(ConfirmDialog));
  close.push(() => tree.unmount());
  const first = confirm.askConfirm({ title: "One?", confirmLabel: "Yes" });
  await settle(5);
  const onClose = dialog(tree).props.onClose;
  onClose();
  assert.equal(await first, false);
  assert.equal(confirm.currentConfirm(), null);
  const second = confirm.askConfirm({ title: "Two?", confirmLabel: "Yes" });
  onClose(); // the event of the first dialog arrives late
  assert.equal(confirm.currentConfirm()!.title, "Two?");
  await settle(5);
  (dialog(tree) as any).props.ref.current = { open: true }; // opened again for the second question
  dialog(tree).props.onClose();
  assert.equal(confirm.currentConfirm()!.title, "Two?");
  confirm.currentConfirm()!.answer(true);
  assert.equal(await second, true);
});

// Small texts and layout --------------------------------------------------------------------------------------------

const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");

test("a run from 5 to 24 h ends at 24 h everywhere in its card", async () => {
  const { SimulationArtifact } = await import("../src/components/SimulationArtifact.tsx");
  const run = {
    t_span: [5, 24], t: [5, 14.5, 24], units: { t: "h", T: "K" }, state_variables: ["T"], plot_base64: "iVBORw0KGgo=",
    summary: { T: { initial: 300, final: 350, min: 290, max: 350, mean: 320 } },
    extrema: { T: { dense_min: 289, dense_max: 351, t_dense_min: 6.5, t_dense_max: 23 } },
  };
  const html = renderToStaticMarkup(createElement(SimulationArtifact as any, { data: run }));
  assert.match(text(html), /Final \(24 h\)/);
  assert.match(html, /title="at t = 6\.5 h"/);
  assert.doesNotMatch(text(html), /0–19|\b19 h|\d s\b/);
  const still = renderToStaticMarkup(createElement(SimulationArtifact as any, { data: { ...run, steady_state: { T: 900 } } }));
  assert.match(text(still), /had not reached the solver.*equilibrium by 24 h\./);
  const there = renderToStaticMarkup(createElement(SimulationArtifact as any, { data: { ...run, steady_state: { T: 350 } } }));
  assert.match(text(there), /Reached at 24 h/);
});

test("a green tick only when no claim was left open", async () => {
  const { AnswerTrust, VerificationNotice } = await import("../src/components/VerificationNotice.tsx");
  const claims = (...states: string[]) => states.map((s, i) => ({ claim_id: `c${i}`, claim_text: "x", claim_type: "factual", status: s }));
  const report = (...states: string[]) => ({ passed: true, status: "evaluated", claims: claims(...states), defects: [], coverage: { extracted: 2, evaluated: 1 } });
  for (const View of [AnswerTrust, VerificationNotice] as any[]) {
    const open = renderToStaticMarkup(createElement(View, { report: report("supported", "inconclusive") }));
    assert.match(open, /1 of 2 claims checked and supported; 1 could not be checked/);
    assert.doesNotMatch(open, /circle-check|data-verification="(checked|verified)"/);
    assert.match(renderToStaticMarkup(createElement(View, { report: report("supported", "supported") })), /circle-check/);
  }
});

test("the research lab says the round in a sentence of its own, and its own width decides its layout", async () => {
  const { ResearchLab } = await import("../src/components/campaigns/ResearchLab.tsx");
  const c = (loop: object) => ({
    campaign_id: "c1", goal: "g", title: "T", status: "succeeded", mode: "loop", created_at: 0, updated_at: 9, ledger: [], stages: [],
    rounds: [{ index: 1, tests: [], kind: "test" }], loop,
  });
  const show = (loop: object) => text(renderToStaticMarkup(createElement(ResearchLab as any, { c: c(loop), backendUrl: "", authHeaders: () => ({}) })));
  assert.match(show({ stop_reason: "concluded" }), /every deliverable is settled\. Round 1\. /);
  assert.doesNotMatch(show({}), /\.,|, round 1\./);
  const css = readFileSync(new URL("../src/components/campaigns/ResearchLab.module.css", import.meta.url), "utf8");
  assert.match(css, /\.lab \{[^}]*container: lab \/ inline-size/);
  assert.match(css, /@container lab \(max-width: 700px\) \{\s*\.hero \{ grid-template-columns: 1fr/);
  assert.doesNotMatch(css, /@media \(max-width/);
});

test("Esc closes the command palette from anywhere in it, and only its box is reached by Tab", async () => {
  close.push(fakeBrowser(new MapStorage(), new MapStorage(), () => Promise.reject(new TypeError("offline"))));
  const { CommandPalette } = await import("../src/components/CommandPalette.tsx");
  let closed = 0;
  const tree = new Tree(createElement(CommandPalette as any, { open: true, onClose: () => closed++, actions: [], investigations: [], search: () => [], onOpenThread: () => {} }), true);
  close.push(() => tree.unmount());
  const dialog = tree.find((el) => el.props?.role === "dialog");
  dialog.props.onKeyDown({ key: "Tab", preventDefault: () => assert.fail("the trap handles Tab") });
  dialog.props.onKeyDown({ key: "Escape", preventDefault: () => {} });
  assert.equal(closed, 1);
  assert.equal(tree.find((el) => el.props?.role === "listbox").props.tabIndex, -1);
});
