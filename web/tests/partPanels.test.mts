// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// The panels beside the chat: saved history, the sidebar, projects, memory, research projects, providers, result cards.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const SRC = new URL("../src/", import.meta.url);
const source = (path: string) => readFileSync(new URL(path, SRC), "utf8");

// Node runs .ts files but not .tsx, "@/" paths or style sheets: this lets a test render a component to HTML.
registerHooks({
  resolve(specifier, context, next) {
    const base = specifier.startsWith("@/") ? new URL(specifier.slice(2), SRC)
      : /^\.\.?\//.test(specifier) && context.parentURL?.startsWith(SRC.href) ? new URL(specifier, context.parentURL) : null;
    if (!base) return next(specifier, context);
    const file = ["", ".ts", ".tsx", "/index.ts", "/index.tsx"].map((end) => fileURLToPath(base) + end)
      .find((path) => /\.\w+$/.test(path) && existsSync(path));
    return file ? { url: pathToFileURL(file).href, shortCircuit: true } : next(specifier, context);
  },
  load(url, context, next) {
    if (url.endsWith(".css")) {
      return { format: "module", shortCircuit: true, source: "export default new Proxy({}, { get: (_, name) => String(name) });" };
    }
    if (!url.endsWith(".tsx")) return next(url, context);
    const { outputText } = ts.transpileModule(readFileSync(fileURLToPath(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", shortCircuit: true, source: outputText };
  },
});

const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ");

// Saved history ------------------------------------------------------------------------------------------------------

/** The few parts of IndexedDB the history store uses, over one shared map. */
function fakeIndexedDb(disk: Map<string, string>) {
  const answer = <T,>(result: T) => {
    const req: any = { result };
    queueMicrotask(() => req.onsuccess?.());
    return req;
  };
  const db = {
    objectStoreNames: { contains: () => true },
    transaction: () => {
      const tx: any = {
        objectStore: () => ({
          getAllKeys: () => answer([...disk.keys()]),
          getAll: () => answer([...disk.values()]),
          put: (v: string, k: string) => disk.set(k, v),
          delete: (k: string) => disk.delete(k),
        }),
      };
      queueMicrotask(() => tx.oncomplete?.());
      return tx;
    },
  };
  return { open: () => answer(db) };
}

class FakeChannel {
  static open: FakeChannel[] = [];
  onmessage: ((e: { data: unknown }) => void) | null = null;
  constructor() {
    FakeChannel.open.push(this);
  }
  postMessage(data: unknown) {
    for (const c of FakeChannel.open) if (c !== this) c.onmessage?.({ data });
  }
}

class MapStorage {
  map = new Map<string, string>();
  get length() { return this.map.size; }
  key(i: number) { return [...this.map.keys()][i] ?? null; }
  getItem(k: string) { return this.map.get(k) ?? null; }
  setItem(k: string, v: string) { this.map.set(k, String(v)); }
  removeItem(k: string) { this.map.delete(k); }
}

/** Runs `body` with a browser whose history is kept in `disk`, then removes that browser again. */
async function withBrowser(body: (disk: Map<string, string>, frames: (() => void)[]) => Promise<void>, hidden = false) {
  const disk = new Map<string, string>();
  const frames: (() => void)[] = [];
  const g = globalThis as any;
  const names = ["window", "document", "indexedDB", "BroadcastChannel", "requestAnimationFrame"];
  const before = names.map((n) => Object.getOwnPropertyDescriptor(g, n));
  const set = (n: string, value: unknown) => Object.defineProperty(g, n, { value, configurable: true, writable: true });
  set("window", { localStorage: new MapStorage(), sessionStorage: new MapStorage(), addEventListener: () => {} });
  set("document", { hidden, addEventListener: () => {} });
  set("indexedDB", fakeIndexedDb(disk));
  set("BroadcastChannel", FakeChannel);
  set("requestAnimationFrame", (f: () => void) => frames.push(f));
  try {
    await body(disk, frames);
  } finally {
    FakeChannel.open = [];
    names.forEach((n, i) => (before[i] ? Object.defineProperty(g, n, before[i]!) : delete g[n]));
  }
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 20));

test("deleting all chats deletes the ones in the browser's database too", async () => {
  const { LocalStorageService } = await import("../src/services/localStorageService.ts");
  await withBrowser(async (disk, frames) => {
    const svc = new LocalStorageService();
    assert.equal(await svc.whenReady(), true);
    svc.configure("http://127.0.0.1:8000", "");
    svc.createNewThread("Beam deflection");
    frames.splice(0).forEach((run) => run());
    await settle();
    assert.ok([...disk.keys()].some((k) => k.startsWith("tribos_investigations")));
    svc.clearAllLocalData();
    assert.deepEqual(svc.getInvestigations(), []);
    frames.splice(0).forEach((run) => run());
    await settle();
    assert.deepEqual([...disk.keys()].filter((k) => k.startsWith("tribos_")), []);
  });
});

test("an answer that arrives while the page is in the background is written at once", async () => {
  const { LocalStorageService } = await import("../src/services/localStorageService.ts");
  await withBrowser(async (disk) => {
    const svc = new LocalStorageService();
    await svc.whenReady();
    svc.saveMessages("t1", [{ id: "a", sender: "assistant", content: "42 mm", timestamp: "2026-12-01T00:00:00Z" }] as any);
    await settle(); // no animation frame runs: the page is hidden
    assert.ok([...disk.values()].some((v) => v.includes("42 mm")));
  }, true);
});

test("two open tabs do not undo each other's changes to the chat list", async () => {
  const { LocalStorageService } = await import("../src/services/localStorageService.ts");
  await withBrowser(async () => {
    const [a, b] = [new LocalStorageService(), new LocalStorageService()];
    await Promise.all([a.whenReady(), b.whenReady()]);
    const first = a.createNewThread("Made in tab A");
    await settle();
    const second = b.createNewThread("Made in tab B");
    await settle();
    for (const svc of [a, b]) assert.deepEqual(svc.getInvestigations().map((i) => i.id).sort(), [first.id, second.id].sort());
  }, true);
});

test("the storage warning is about localStorage, not about the database", async () => {
  const { LocalStorageService } = await import("../src/services/localStorageService.ts");
  await withBrowser(async () => {
    const svc = new LocalStorageService();
    await svc.whenReady();
    svc.saveMessages("t1", [{ id: "a", sender: "assistant", content: "x".repeat(3_000_000), timestamp: "2026-12-01T00:00:00Z" }] as any);
    const usage = svc.getStorageUsage();
    assert.ok(usage.usedKb > 4500);
    assert.equal(usage.isQuotaHealthy, true);
  }, true);
});

// Sidebar, projects, memory, providers ----------------------------------------------------------------------------------

test("the menu of a chat opens on its first page and inside the list", () => {
  const row = source("components/sidebar/ChatRow.tsx");
  assert.match(row, /onClick=\{\(\) => \{ setMoving\(false\); setMenu\(/);
  assert.match(row, /menuRef\.current\?\.scrollIntoView\(\{ block: "nearest" \}\)/);
});

test("a refused change to a project says why and keeps what was typed", () => {
  const memory = source("components/projects/ProjectMemoryTab.tsx");
  assert.match(memory, /\(ok\) => ok && setDraft\(/);
  assert.match(memory, /\(ok\) => ok && setEditing\(null\)/);
  const view = source("components/projects/ProjectView.tsx");
  assert.match(view, /\(ok\) => ok && setUser\(""\)/);
  assert.match(view, /setDeleteError\(errorMessage\(err/);
  for (const list of ["files", "members", "events"]) assert.ok(view.includes(`<LoadNote of={${list}} />`), list);
});

test("the activity of a project reads as sentences", async () => {
  const { activityWords } = await import("../src/lib/sidebarData.ts");
  const { dateOf } = await import("../src/lib/jobList.ts");
  assert.equal(activityWords("member.role_changed"), "changed the role of a member");
  assert.equal(activityWords("skill.was_shared"), "skill was shared");
  assert.equal(dateOf("2026-12-28T14:05:11+00:00")?.toISOString(), "2026-12-28T14:05:11.000Z");
});

test("a message ends with one full stop", async () => {
  const { httpErrorMessage } = await import("../src/services/apiClient.ts");
  assert.equal(httpErrorMessage(422, "The relation is too long."), "Rejected as invalid: The relation is too long.");
  assert.equal(httpErrorMessage(500, "It failed.", "detailed"), "The request failed with status 500: It failed.");
});

test("a memory search that finds nothing says so", () => {
  assert.match(source("components/settings/MemoryDialog.tsx"), /asked && !searching && !error && results\.length === 0/);
});

test("a provider whose key is refused is not added a second time, and removing one asks first", () => {
  const panel = source("components/providers/ProviderSettings.tsx");
  assert.match(panel, /await onKey\(made, key\.trim\(\)\)\.catch\(/);
  assert.match(panel, /onClose\(made\.id, refused\)/);
  assert.match(panel, /askConfirm\(\{ title: `Remove \$\{p\.name\}\?`/);
});

// Research projects -----------------------------------------------------------------------------------------------------

test("the project list tells the age by the clock, and nothing before the clock is known", async () => {
  const { agoText } = await import("../src/services/campaignService.ts");
  const now = 1_800_000_000;
  assert.equal(agoText(now - 5 * 86_400, now * 1000), "5d ago");
  assert.equal(agoText(now - 1800, now * 1000), "30m ago");
  assert.equal(agoText(now, 0), "");
  assert.match(source("components/campaigns/ResearchProjects.tsx"), /agoText\(c\.created_at, now\)/);
});

test("the banner of a research project never stands there empty", async () => {
  const { campaignNotice } = await import("../src/services/campaignService.ts");
  assert.equal(campaignNotice({ status: "cancelled", note: null, error: "cancelled by the user" }), "");
  assert.equal(campaignNotice({ status: "failed", note: null, error: "The model did not answer." }), "The model did not answer.");
  assert.equal(campaignNotice({ status: "failed", note: "Not resumed automatically.", error: null }), "Not resumed automatically.");
  assert.equal(campaignNotice({ status: "running", note: "Round 2", error: null }), "");
});

const STOPPED = {
  campaign_id: "cmp_1", goal: "g", title: "Rayleigh", status: "cancelled", effort_level: "high", thread_id: "t", created_at: 1, updated_at: 2,
  finished_at: 2, model: null, error: "cancelled by the user", current_stage: null, stages: [], mode: "loop", ledger: [], rounds: [],
  loop: { phase: "review", stop_reason: null }, review: { status: "pending", response: "" }, charter: null,
};
const LAB = {
  backendUrl: "http://x", authHeaders: () => ({}), busy: false, linkCopied: false, onStop() {}, onResume() {}, onDelete() {}, onCopyLink() {},
  onContinue: async () => true,
};

test("a stopped research project does not say that it is still working", async () => {
  const { ResearchLab } = await import("../src/components/campaigns/ResearchLab.tsx" as string);
  const stopped = text(renderToStaticMarkup(createElement(ResearchLab, { ...LAB, c: STOPPED })));
  assert.match(stopped, /The project stopped before its research plan was written/);
  assert.doesNotMatch(stopped, /Reading the literature/);
  const running = text(renderToStaticMarkup(createElement(ResearchLab, { ...LAB, c: { ...STOPPED, status: "running" } })));
  assert.match(running, /Reading the literature first/);
  const { emptyViewText } = await import("../src/services/campaignService.ts");
  assert.match(emptyViewText(STOPPED as any, "literature"), /stopped before the literature review was finished/);
});

test("a follow-up instruction stays in its field when the server refuses it", () => {
  assert.match(source("components/campaigns/ResearchLab.tsx"), /\.then\(\(ok\) => ok && setNext\(""\)\)/);
  assert.match(source("components/campaigns/ResearchProjects.tsx"), /after\?: \(\) => void\): Promise<boolean>/);
});

// Result cards ----------------------------------------------------------------------------------------------------------

test("a large number keeps the figures it was asked for", async () => {
  const { formatNumber } = await import("../src/lib/numberFormat.ts");
  assert.equal(formatNumber(421234.56, 6), "4.21235e+5");
  assert.equal(formatNumber(420731.4, 4), "4.207e+5");
  assert.equal(formatNumber(420000, 6), "4.20e+5");
  assert.equal(formatNumber(2.1e11), "2.10e+11");
  assert.equal(formatNumber(1e-5, 1), "1.00e-5");
});

test("the Monte Carlo card rounds its numbers", async () => {
  const { MonteCarloArtifact } = await import("../src/components/artifacts/MonteCarloArtifact.tsx" as string);
  const card = text(renderToStaticMarkup(createElement(MonteCarloArtifact, { artifacts: {}, data: {
    status: "completed", estimate: 0.7853981633974483, standard_error: 0.0012991203414812, num_samples: 1_000_000, seed: 42, reference: null,
  } })));
  assert.match(card, /Estimate 0\.785398 /);
  assert.match(card, /error 0\.0013 /);
  assert.match(card, /Samples 1,000,000 /);
  assert.doesNotMatch(card, /Reference/);
});

test("a steady field has one value per probe and no time", async () => {
  const { PdeArtifact } = await import("../src/components/artifacts/PdeArtifact.tsx" as string);
  const card = text(renderToStaticMarkup(createElement(PdeArtifact, { data: {
    equation: "poisson", dimension: 1, steady: true, x: [0, 0.5, 1], snapshots: [{ t: null, values: [0, 1, 0] }], probes: [{ x: 0.5, values: [1] }],
  } })));
  assert.match(card, /Point Value/);
  assert.doesNotMatch(card, /At t =/);
});

test("every number of the Explore panel can be typed: a minus sign or 1e-3 is not written over", () => {
  for (const file of ["ExplorePanel", "BifurcationTab"]) {
    const panel = source(`components/simulation/${file}.tsx`);
    assert.doesNotMatch(panel, /type="number"/, file);
    assert.match(panel, /<NumberField /, file);
  }
  assert.match(source("components/simulation/NumberField.tsx"), /value=\{typed \?\? value\}/);
});

test("a sweep keeps the labels it was made with, and starts around the value of its parameter", async () => {
  const { sweepRange } = await import("../src/lib/simulationExplore.ts");
  assert.deepEqual(sweepRange(3), [1.5, 6]);
  assert.deepEqual(sweepRange(-2), [-4, -1]);
  assert.deepEqual(sweepRange(0), [0, 1]);
  const tab = source("components/simulation/BifurcationTab.tsx");
  assert.match(tab, /maxima of \$\{sweep\?\.observable\} against \$\{sweep\?\.parameter\}/);
});

test("arrows show a direction when the two axes have very different scales", async () => {
  const { arrows } = await import("../src/lib/simulationExplore.ts");
  // A stiff spring: displacements of 0.01, velocities of 10. In cells, both parts of this arrow have the same length.
  const [first] = arrows({ x: [0, 0.01], y: [0, 10], u: [[1, 0], [0, 0]], v: [[1000, 0], [0, 0]] });
  assert.ok(Math.abs(first[2] / 0.01 - first[3] / 10) < 1e-12);
  assert.ok(Math.abs(Math.hypot(first[2] / 0.01, first[3] / 10) - 0.9) < 1e-12);
});

test("a fixed-step run with an impossible end time keeps a positive number of steps", async () => {
  const { exploredSpec } = await import("../src/lib/simulationExplore.ts");
  const spec = exploredSpec({ method: "RK4", step_size: 0.1, t_span: [2, 10] }, {}, {}, 1);
  assert.deepEqual(spec.t_span, [2, 10]);
  assert.equal(spec.num_steps, 80);
});
