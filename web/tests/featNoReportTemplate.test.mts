import assert from "node:assert/strict";
import { test } from "node:test";
import { preprocessMarkdown } from "../src/lib/markdownNormalize.ts";

test("a \"Bottom line\" heading is dropped, not turned into another heading", () => {
  for (const raw of ["### Bottom line\n\nThe flow is turbulent.", "**Bottom line:** The flow is turbulent."]) {
    const shown = preprocessMarkdown(raw);
    assert.ok(!/Bottom line|Executive Summary/.test(shown), shown);
    assert.equal(shown.trim(), "The flow is turbulent.");
  }
});

test("a sentence that starts with \"Bottom line\" is untouched", () => {
  assert.equal(preprocessMarkdown("Bottom line spacing is 2 mm.").trim(), "Bottom line spacing is 2 mm.");
});
