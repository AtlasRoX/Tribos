// What a reader's test runs of 1.6.10 showed: a question about "my data" sent without the file, "meter / second ** 2",
// and the composer's buttons drawn over the research page.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { mentionsMissingFile } from "../src/lib/missingFile.ts";
import { unitText } from "../src/lib/unitText.ts";

test("a question about a file that is not attached is noticed", () => {
  const fit = "Fit dN/dt = r N (1 − N/K) to my data. Give r and K with 95% confidence intervals.";
  assert.equal(mentionsMissingFile(fit, 0), true);
  assert.equal(mentionsMissingFile(fit, 1), false);
  assert.equal(mentionsMissingFile("Read this paper and reproduce its results.", 0), true);
  assert.equal(mentionsMissingFile("Read this paper: https://arxiv.org/abs/1706.03762", 0), false);
  assert.equal(mentionsMissingFile("Fit a line to my data: (0, 1), (1, 3.1), (2, 4.9), (3, 7.2)", 0), false);
  assert.equal(mentionsMissingFile("How is experimental data fitted by least squares?", 0), false);
});

test("Pint unit names are shown as symbols", () => {
  assert.equal(unitText("(9.80 ± 0.11) meter / second ** 2"), "(9.80 ± 0.11) m/s²");
  assert.equal(unitText("kilogram * meter ** 2 / second ** 3"), "kg·m²/s³");
  assert.equal(unitText("joule"), "J");
  assert.equal(unitText("parameter 3"), "parameter 3");
  assert.equal(unitText(undefined), "");
});

test("the composer lies below the pages that cover the chat", () => {
  const css = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  const dock = /\n\.composer-dock \{([^}]*)\}/.exec(css)?.[1] ?? "";
  const layer = Number(/z-index:\s*(\d+)/.exec(dock)?.[1]);
  assert.match(dock, /position:\s*relative/);
  assert.ok(layer > 0 && layer < 35);
});
