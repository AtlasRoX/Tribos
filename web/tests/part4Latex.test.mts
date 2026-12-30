// Run with: node --test web/tests/part4Latex.test.mts   (Node 24 strips the TypeScript types)
// answer.tex defines the short commands that KaTeX has built in and LaTeX has not.
import { test } from "node:test";
import assert from "node:assert/strict";
import { latexDocument, markdownToLatex } from "../src/lib/markdownToLatex.ts";

const raw = String.raw;

test("number sets, \\lt, \\gt and \\bold are defined when they are used", () => {
  const tex = latexDocument("q", markdownToLatex(raw`$x \in \R$, $\N \subset \Z$, $a \lt b \gt c$, $\bold{x}$`));
  for (const line of [
    raw`\providecommand{\R}{\mathbb{R}}`, raw`\providecommand{\N}{\mathbb{N}}`, raw`\providecommand{\Z}{\mathbb{Z}}`,
    raw`\providecommand{\lt}{<}`, raw`\providecommand{\gt}{>}`, raw`\providecommand{\bold}[1]{\mathbf{#1}}`,
  ]) assert.ok(tex.includes(`${line}\n`), line);
  assert.ok(!/providecommand\{\\(?:R|N|Z|lt|gt|bold)\}/.test(latexDocument("q", markdownToLatex(raw`$\Re x \to \nabla y$`))));
});
