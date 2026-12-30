// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// What the answers and panels show: charts of nearly constant values, disproved claims, project instructions, search.
import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Tree, MapStorage, fakeBrowser, settle } from "./renderTree.mts";
import { extent, logTicks, niceTicks as chartTicks } from "../src/lib/genui.ts";
import { innerTicks, isFlat, niceTicks } from "../src/lib/ticks.ts";
import { valueRange } from "../src/components/artifacts/pdeData.ts";

let close: (() => void)[] = [];
afterEach(() => {
  for (const f of close.reverse()) f();
  close = [];
});
const plain = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ");

// Charts ------------------------------------------------------------------------------------------------------------

const NEARLY_CONSTANT: [number, number][] = [
  [1, 1.0000000000000002], [300, 300.00000000000006], [20.857142857142854, 20.857142857142858], [-300.00000000000006, -300],
  [0, 5e-324], [1e308, 1.0000000000000002e308], [4.2e15, 4.2e15 + 1], [0.1 + 0.2, 0.3],
];

test("values that differ only by rounding get one tick, in both kinds of chart", () => {
  for (const [a, b] of NEARLY_CONSTANT) {
    const [lo, hi] = [Math.min(a, b), Math.max(a, b)];
    for (const ticks of [niceTicks(lo, hi), innerTicks(lo, hi), chartTicks(lo, hi)]) {
      assert.ok(ticks.length >= 1 && ticks.length <= 2 && ticks.every(Number.isFinite), `${lo}..${hi}: ${ticks.length}`);
    }
  }
});

test("ticks end for every range, are different numbers, and stay few", () => {
  for (const base of [0, 1, -1, 300, 1e-9, -7e8, 1e15, 1e300]) {
    for (let e = -18; e <= 18; e++) {
      const hi = base + (Math.abs(base) || 1) * 10 ** e;
      for (const count of [0, 1, 4, 7]) {
        for (const ticks of [niceTicks(base, hi, count), chartTicks(base, hi, count)]) {
          assert.ok(ticks.length <= 12 && new Set(ticks).size === ticks.length, `${base}..${hi} by ${count}: ${ticks}`);
          assert.ok(ticks.every((v, i) => !i || v > ticks[i - 1]));
        }
      }
    }
  }
  assert.ok(niceTicks(-1.7e308, 1.7e308).length > 1);
  assert.deepEqual(chartTicks(0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.equal(isFlat(300, 300.001), false); // a small change is still a change
  assert.deepEqual(chartTicks(300, 300.001, 2), [300, 300.0005, 300.001]);
});

test("a logarithmic axis ends too, also for a value that has no logarithm", () => {
  assert.deepEqual(logTicks(-Infinity, 3), []);
  assert.deepEqual(logTicks(NaN, 3), []);
  assert.deepEqual(logTicks(1e17, 1e17 + 64), []);
  assert.deepEqual(logTicks(-1, 2), [-1, 0, 1, 2]);
});

test("rounding noise is drawn as a flat line, not over the whole height", () => {
  for (const [lo, hi] of [extent([{ name: "T", points: [[0, 300], [1, 300.00000000000006]] } as any], 1), Object.values(valueRange([300, 300.00000000000006]))]) {
    assert.ok(hi - lo > 0.1, `${lo}..${hi}`);
  }
});

test("a chart of a nearly constant quantity renders", async () => {
  const { UiBlockView } = await import("../src/components/genui/GenUI.tsx");
  const { normalizeBlock } = await import("../src/lib/genui.ts");
  const { TrajectoryCharts } = await import("../src/components/TrajectoryCharts.tsx");
  const values = [1, 1.0000000000000002, 1];
  const block = normalizeBlock({
    type: "chart", title: "Temperature", x: { label: "t" }, y: { label: "T" }, series: [{ name: "T", points: values.map((v, i) => [i, v]) }],
  });
  assert.ok(block);
  assert.match(renderToStaticMarkup(createElement(UiBlockView, { block: block! })), /<svg/);
  assert.match(renderToStaticMarkup(createElement(TrajectoryCharts as any, { t: [0, 1, 2], series: { T: values } })), /T/);
});

// Research projects -------------------------------------------------------------------------------------------------

test("a disproved claim is never called a theorem, and the two are counted apart", async () => {
  const { Proofs } = await import("../src/components/campaigns/ResearchLab.tsx");
  const finding = (id: string, status: string, statement: string, text: string) =>
    ({ id, test_id: `T${id}`, status, tier: "reasoned", kind: "prove", proof: { statement, text, lean_status: "failed" } });
  const ledger = [
    finding("F1", "refuted", "The minimum is at pi.", "The derivative is not zero."), finding("F2", "passed", "The sum converges.", "By comparison."),
    finding("F3", "refuted", "Every graph is planar.", "K5 is not."), finding("F4", "passed", "The limit is 2.", "By induction."),
  ];
  const html = renderToStaticMarkup(createElement(Proofs, { c: { ledger } as any }));
  const cards = html.split("<article").slice(1).map(plain);
  assert.match(cards[0], /Disproved claim 1 Disproved F1 .* Why it fails /);
  assert.doesNotMatch(cards[0], /Theorem|Unverified| Proof /);
  assert.match(cards[1], /Theorem 1 .*F2 .* Proof /);
  assert.match(cards[2], /Disproved claim 2/);
  assert.match(cards[3], /Theorem 2/);
});

// Projects ----------------------------------------------------------------------------------------------------------

test("each project shows and saves its own instructions, and unsaved text waits in its project", async () => {
  close.push(fakeBrowser(new MapStorage(), new MapStorage(), () => Promise.reject(new TypeError("offline"))));
  const { ProjectView } = await import("../src/components/projects/ProjectView.tsx");
  const saved: string[] = [];
  const view = (id: string, instructions: string) => createElement(ProjectView, {
    key: id, project: { id, name: id, instructions, role: "owner" }, backendUrl: "http://x", auth: (h: any) => h ?? {}, threads: [],
    onUpdate: async (patch: any) => void saved.push(`${id}: ${patch.instructions}`),
  } as any);
  const tree = new Tree(view("A", "Eurocode 3"), true);
  close.push(() => tree.unmount());
  const open = async (tab: string) => {
    tree.find((el) => el.props.role === "tab" && el.props.children === tab).props.onClick();
    await settle(5);
  };
  const field = () => tree.find((el) => el.props["aria-label"] === "Project instructions");
  await open("Instructions");
  assert.equal(field().props.value, "Eurocode 3");
  field().props.onChange({ target: { value: "Eurocode 3, S355" } });
  await settle(5);
  tree.update(view("B", "AISC 360"));
  await open("Instructions");
  assert.equal(field().props.value, "AISC 360");
  tree.find((el) => el.type === "form").props.onSubmit({ preventDefault() {} });
  await settle(5);
  assert.deepEqual(saved, ["B: AISC 360"]);
  tree.update(view("A", "Eurocode 3"));
  await open("Instructions");
  assert.equal(field().props.value, "Eurocode 3, S355"); // typed, never saved, not lost
  await open("Files");
  await open("Instructions");
  assert.match(tree.text(), /Not saved yet/);
  tree.find((el) => el.type === "form").props.onSubmit({ preventDefault() {} });
  await settle(5);
  assert.deepEqual(saved, ["B: AISC 360", "A: Eurocode 3, S355"]);
  assert.match(tree.text(), /Saved\./);
  assert.equal(field().props.value, "Eurocode 3, S355");
});

test("the page gives every project its own view", async () => {
  const { readFileSync } = await import("node:fs");
  assert.match(readFileSync(new URL("../src/app/page.tsx", import.meta.url), "utf8"), /<ProjectView\s+key=\{projectView\.id\}/);
});

// Search ------------------------------------------------------------------------------------------------------------

test("a closed palette searches nothing, and an open one searches once for each pause in the typing", async () => {
  close.push(fakeBrowser(new MapStorage(), new MapStorage(), () => Promise.reject(new TypeError("offline"))));
  const { CommandPalette } = await import("../src/components/CommandPalette.tsx");
  const asked: string[] = [];
  // The page passes new actions and a new search function at every render.
  const palette = (open: boolean) => createElement(CommandPalette, {
    open, onClose: () => {}, onOpenThread: () => {}, investigations: [], actions: [{ id: "new", label: "New chat", run: () => {} }],
    search: (q: string) => {
      asked.push(q);
      return [{ threadId: "t", title: "Wire", messageId: "m", sender: "user", snippet: `about ${q}` }] as any;
    },
  });
  const tree = new Tree(palette(true), true);
  close.push(() => tree.unmount());
  const type = (value: string) => tree.find((el) => el.type === "input").props.onChange({ target: { value } });
  for (const text of ["ni", "nic", "nichrome"]) {
    type(text);
    await settle(10);
  }
  assert.deepEqual(asked, []);
  assert.match(tree.text(), /Searching your messages/);
  await settle(200);
  assert.deepEqual(asked, ["nichrome"]);
  assert.match(tree.text(), /about nichrome/);
  for (let i = 0; i < 5; i++) tree.update(palette(true));
  await settle(200);
  assert.deepEqual(asked, ["nichrome"]);
  type("nichrome wire");
  await settle(10);
  for (let i = 0; i < 20; i++) tree.update(palette(false));
  await settle(200);
  assert.deepEqual(asked, ["nichrome"]);
  tree.update(palette(true));
  await settle(10);
  assert.equal(tree.find((el) => el.type === "input").props.value, "");
});
