import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { MAX_ALERTS, alertDuration, currentAlerts, dismissAlert, pushAlert, subscribeAlerts } from "../src/lib/alerts.ts";
import { copyText } from "../src/lib/clipboard.ts";
import { jobNews } from "../src/lib/jobList.ts";
import { reportDownload, saveFile } from "../src/lib/saveFile.ts";
import type { JobSummary } from "../src/types/agentic.ts";

const g = globalThis as unknown as { window?: unknown; document?: unknown };

function page(tauri?: (command: string, args?: unknown) => Promise<unknown>) {
  const clicked: string[] = [];
  g.window = { setTimeout: () => 0, ...(tauri ? { __TAURI__: { core: { invoke: tauri } } } : {}) };
  g.document = {
    createElement: () => {
      const a = { download: "", style: {}, click: () => clicked.push(a.download), remove: () => undefined };
      return a;
    },
    body: { appendChild: () => undefined },
  };
  return clicked;
}

beforeEach(() => currentAlerts().forEach((a) => dismissAlert(a.id)));
afterEach(() => {
  delete g.window;
  delete g.document;
});

test("an alert is shown until it is closed, and listeners hear of both", () => {
  let heard = 0;
  const stop = subscribeAlerts(() => heard++);
  const id = pushAlert({ tone: "info", title: "One" });
  assert.deepEqual(currentAlerts().map((a) => a.title), ["One"]);
  dismissAlert(id);
  dismissAlert(id); // already gone: no news
  assert.equal(currentAlerts().length, 0);
  assert.equal(heard, 2);
  stop();
  pushAlert({ tone: "info", title: "Two" });
  assert.equal(heard, 2);
});

test("the same message replaces itself, and only the newest few stay", () => {
  pushAlert({ tone: "error", title: "Nothing was copied" });
  pushAlert({ tone: "error", title: "Nothing was copied" });
  assert.equal(currentAlerts().length, 1);
  for (let i = 0; i < 10; i++) pushAlert({ tone: "info", title: `File ${i}` });
  assert.equal(currentAlerts().length, MAX_ALERTS);
  assert.equal(currentAlerts().at(-1)?.title, "File 9");
});

test("an error stays until it is closed; one with a button stays longer than one without", () => {
  const action = { label: "Open", run: () => undefined };
  assert.equal(alertDuration({ tone: "error", title: "x" }), null);
  assert.ok(alertDuration({ tone: "success", title: "x", action })! > alertDuration({ tone: "success", title: "x" })!);
});

test("in a browser, a download says that it has started", () => {
  const clicked = page();
  saveFile(new Blob(["a"]), "report.pdf");
  assert.deepEqual(clicked, ["report.pdf"]);
  assert.deepEqual(currentAlerts().map((a) => [a.tone, a.title, a.detail]), [["info", "Download started", "report.pdf"]]);
});

test("in the desktop app, the shell's report is shown and the file can be shown in its folder", async () => {
  const calls: unknown[] = [];
  const clicked = page(async (command, args) => {
    calls.push([command, args]);
  });
  saveFile(new Blob(["a"]), "report.pdf");
  assert.deepEqual(clicked, ["report.pdf"]);
  assert.equal(currentAlerts().length, 0); // not before the file is there
  reportDownload({ id: 3, name: "report (1).pdf", folder: "Downloads", success: true });
  const [alert] = currentAlerts();
  assert.deepEqual([alert.tone, alert.title, alert.detail], ["success", "Saved to Downloads", "report (1).pdf"]);
  alert.action?.run();
  assert.deepEqual(calls, [["show_download", { id: 3 }]]);
});

test("a download that failed is an error that names the file", () => {
  reportDownload({ id: 0, name: "report.pdf", folder: "Downloads", success: false });
  const [alert] = currentAlerts();
  assert.equal(alert.tone, "error");
  assert.match(alert.detail ?? "", /report\.pdf.*Downloads/);
});

test("a copy that the clipboard refuses is reported", async (t) => {
  const had = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => (had ? Object.defineProperty(globalThis, "navigator", had) : undefined));
  const clipboard = { writeText: async () => undefined as void };
  Object.defineProperty(globalThis, "navigator", { value: { clipboard }, configurable: true });
  assert.equal(await copyText("x"), true);
  assert.equal(currentAlerts().length, 0);
  clipboard.writeText = () => Promise.reject(new Error("denied"));
  assert.equal(await copyText("x"), false);
  assert.deepEqual(currentAlerts().map((a) => a.title), ["Nothing was copied"]);
});

test("a background job is news when it ends or needs the user, once, and not when the user stopped it", () => {
  const job = (job_id: string, status: string) => ({ job_id, status, title: `Question ${job_id}` }) as unknown as JobSummary;
  const known = new Map([["a", "running"], ["b", "running"], ["c", "queued"], ["d", "running"], ["e", "succeeded"], ["f", "running"], ["g", "queued"]]);
  const news = jobNews(known, [
    job("a", "succeeded"), job("b", "failed"), job("c", "cancelled"), job("d", "waiting_approval"),
    job("e", "succeeded"), job("f", "interrupted"), job("g", "running"), job("new", "succeeded"),
  ]);
  assert.deepEqual(news.map((n) => [n.job.job_id, n.alert.tone, n.alert.detail]), [
    ["a", "success", "Question a"], ["b", "error", "Question b"], ["d", "info", "Question d"], ["f", "error", "Question f"],
  ]);
});
