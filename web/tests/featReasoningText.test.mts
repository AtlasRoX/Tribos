// Run with: node --test web/tests/featReasoningText.test.mts   (Node 24 strips the TypeScript types)
import { test } from "node:test";
import assert from "node:assert/strict";
import { PARAGRAPH_CHARS, reasoningParagraphs, reasoningSpans } from "../src/lib/reasoningText.ts";

const WALL = Array.from({ length: 40 }, (_, i) => `Step ${i} gives R=0.509825 ohm, so i=10 A at t=0.44 ms (see Eq. A). Now check it.`).join(" ");
const squash = (s: string) => s.replace(/\s+/g, " ").trim();

test("a wall of text is set in paragraphs without losing or changing a word", () => {
  const paragraphs = reasoningParagraphs(WALL);
  assert.ok(paragraphs.length > 5);
  assert.equal(squash(paragraphs.join(" ")), squash(WALL));
  for (const p of paragraphs.slice(0, -1)) {
    assert.ok(p.length >= PARAGRAPH_CHARS && p.length < PARAGRAPH_CHARS + 120);
    assert.match(p, /\.$/);
  }
});

test("a finished paragraph never changes while more text streams in", () => {
  const text = `Plan:\n- first\n- second\n\n${WALL}\nThen a line.\n\n\`\`\`py\na = 1\n\nb = 2\n\`\`\`\nEnd.`;
  let before: string[] = [];
  for (let n = 1; n <= text.length; n++) {
    const now = reasoningParagraphs(text.slice(0, n));
    assert.deepEqual(now.slice(0, Math.max(0, before.length - 1)), before.slice(0, -1), `at ${n}`);
    before = now;
  }
});

test("decimals and abbreviations do not end a paragraph, and a code block stays whole", () => {
  const long = "x".repeat(PARAGRAPH_CHARS);
  assert.equal(reasoningParagraphs(`${long} is 0.5 A by Eq. A and e.g. Newton`).length, 1);
  assert.equal(reasoningParagraphs(`${long} done. Next`).length, 2);
  assert.deepEqual(reasoningParagraphs("```\na\n\nb\n```"), ["```\na\n\nb\n```"]);
  assert.deepEqual(reasoningParagraphs(" \n\n "), []);
});

test("arithmetic is shown as written; only bold headings and inline code are marked", () => {
  for (const raw of ["R0*(1+alpha*(T-Tref))", "x**2 + y**2", "2 **3 and b** 4", "e^{-250t}=0.8958333", "x_1 and x_2"]) {
    assert.deepEqual(reasoningSpans(raw), [{ kind: "text", text: raw }]);
  }
  assert.deepEqual(reasoningSpans("**Plan the run** with `solve_ivp`."), [
    { kind: "strong", text: "Plan the run" },
    { kind: "text", text: " with " },
    { kind: "code", text: "solve_ivp" },
    { kind: "text", text: "." },
  ]);
});
