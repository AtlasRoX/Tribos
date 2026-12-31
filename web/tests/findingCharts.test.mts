import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

const css = readFileSync(new URL("../src/components/genui/GenUI.module.css", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const lab = readFileSync(new URL("../src/components/campaigns/ResearchLab.module.css", import.meta.url), "utf8");
const root = new URL("../src/app/", import.meta.url);
const globals = readdirSync(root).filter((f) => f.endsWith(".css")).map((f) => readFileSync(new URL(f, root), "utf8")).join("\n");

test("a chart outside the results panel has every colour it uses", () => {
  // The axis numbers of a finding were black on the dark page: their colour was defined on the panel only.
  const names = new Set([...css.matchAll(/var\((--[\w-]+)\)/g)].map((m) => m[1]));
  const missing = [...names].filter((n) => !globals.includes(`${n}:`) && !lab.includes(`${n}:`) && !["--tone"].includes(n));
  assert.deepEqual(missing, []);
});

test("the detail of a check wraps in a narrow card and never runs over its name", () => {
  const rule = (name: string) => css.slice(css.indexOf(`\n${name} {`), css.indexOf("}", css.indexOf(`\n${name} {`)));
  assert.match(rule(".checkList li"), /flex-wrap: wrap/);
  assert.doesNotMatch(rule(".checkDetail"), /nowrap/);
});
