import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { askConfirm, currentConfirm } from "../src/lib/confirm.ts";
import { nextTab } from "../src/lib/tabKeys.ts";

const root = new URL("../src/", import.meta.url);
const source = (path: string) => readFileSync(new URL(path, root), "utf8");

test("a question is answered once, and a second question answers the first with no", async () => {
  const first = askConfirm({ title: "Delete A?", confirmLabel: "Delete" });
  const second = askConfirm({ title: "Delete B?", confirmLabel: "Delete" });
  assert.equal(await first, false);
  assert.equal(currentConfirm()?.title, "Delete B?");
  currentConfirm()?.answer(true);
  assert.equal(await second, true);
  assert.equal(currentConfirm(), null);
});

test("the browser's own dialogs are not used", () => {
  for (const file of readdirSync(root, { recursive: true, encoding: "utf8" })) {
    if (!/\.tsx?$/.test(file)) continue;
    assert.doesNotMatch(source(file.replaceAll("\\", "/")), /window\.(confirm|alert|prompt)\(/, file);
  }
});

test("arrow keys, Home and End move between tabs and wrap around", () => {
  assert.equal(nextTab("ArrowRight", 2, 3), 0);
  assert.equal(nextTab("ArrowLeft", 0, 3), 2);
  assert.equal(nextTab("Home", 2, 3), 0);
  assert.equal(nextTab("End", 0, 3), 2);
  assert.equal(nextTab("a", 0, 3), null);
  assert.equal(nextTab("End", 0, 0), null);
});

test("every row of tabs can be used with the keyboard", () => {
  for (const file of ["CitationPopover", "CodePanel", "projects/ProjectView", "simulation/ExplorePanel", "campaigns/ResearchLab"]) {
    assert.match(source(`components/${file}.tsx`), /role="tablist"[^>]*onKeyDown=\{onTabListKeyDown\}/, file);
  }
});

test("a code block keeps the whole name of its language", () => {
  assert.match(source("components/MarkdownRenderer.tsx"), /\/language-\(\[\^\\s\]\+\)\//);
});
