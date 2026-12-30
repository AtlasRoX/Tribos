// Run with: node --test web/tests/part3Latex.test.mts   (Node 24 strips the TypeScript types)
// "Copy as LaTeX" and answer.tex: emphasis around formulas, bars in cells, quantities in text, units outside \SI.
import { test } from "node:test";
import assert from "node:assert/strict";
import { inlineToLatex, latexDocument, markdownToLatex } from "../src/lib/markdownToLatex.ts";

const raw = String.raw;

test("emphasis goes around a formula, a quantity and a line break", () => {
  assert.equal(markdownToLatex("**Deflection $w=5$ mm at tip** and *see $x*y$ now*").trim(), raw`\textbf{Deflection $w=5$ mm at tip} and \emph{see $x*y$ now}`);
  assert.equal(inlineToLatex(raw`**bold $a^{**}$ inside** ok`), raw`\textbf{bold $a^{**}$ inside} ok`);
  assert.equal(inlineToLatex(raw`**\SI{5}{\meter}**`), raw`\textbf{\SI{5}{\meter}}`);
  assert.equal(markdownToLatex("one **bold\ntext** end\n[2] three<br>\nfour").trim(), "one \\textbf{bold \\\\\ntext} end \\\\\n{}[2] three \\\\\nfour");
});

test("a bar in a formula, an escaped bar and a price end no cell", () => {
  const tex = markdownToLatex(raw`| A | B |
|---|---|
| $|v|$ | \(|y|\) and $5 |
| a \| b | ${"`"}a\|b${"`"} |
| **$|v|$ big** | $5 or $10 |`);
  assert.ok(tex.includes(raw`\begin{tabular}{ll}`));
  assert.ok(tex.includes(raw`$\vert v\vert$ & $\vert y\vert$ and \$5 \\`));
  assert.ok(tex.includes(raw`a | b & \texttt{a|b} \\`));
  assert.ok(tex.includes(raw`\textbf{$\vert v\vert$ big} & \$5 or \$10 \\`));
});

test("a price before a quantity and a formula stays a price", () => {
  assert.equal(markdownToLatex(raw`costs $10. **Bold \SI{5}{\meter} and $x_1$**`).trim(), raw`costs \$10. \textbf{Bold \SI{5}{\meter} and $x_1$}`);
  assert.equal(markdownToLatex("$5 per part, total = $10 and $ x_1 = 3 $, $2x_1 $").trim(), raw`\$5 per part, total = \$10 and $x_1 = 3$, $2x_1$`);
});

test("a formula between two items keeps the number of the second", () => {
  const tex = markdownToLatex("1. first\n\n$$\nx=1\n$$\n\n2. second\n3. third");
  assert.match(tex, /\\setcounter\{enumi\}\{1\}\n {2}\\item second\n {2}\\item third/);
  assert.ok(!markdownToLatex(raw`\(x=1\)`).includes("textbackslash"));
});

test(raw`\SI and \ce are commands of text too; other backslashes are text`, () => {
  const text = raw`Mass \SI[per-mode=symbol]{5}{\kilo\gram\per\metre}, \ce{H2O + O2 -> X}, \si{\second} and \ang{5}.`;
  assert.equal(markdownToLatex(text).trim(), text);
  assert.ok(markdownToLatex(raw`| Q | V |
|---|---|
| m | \SI{5}{\meter} |`).includes(raw`m & \SI{5}{\meter} \\`));
  assert.equal(inlineToLatex(raw`C:\new and \foo{a}`), raw`C:\textbackslash{}new and \textbackslash{}foo\{a\}`);
  assert.equal(inlineToLatex(raw`${"`"}\SI{5}{\meter}${"`"}`), raw`\texttt{\textbackslash{}SI\{5\}\{\textbackslash{}meter\}}`);
  const tex = latexDocument(raw`How heavy is \SI{5}{\meter} of \ce{H2O}?`, "x");
  assert.ok(tex.includes(raw`\title{How heavy is \SI{5}{\meter} of \ce{H2O}?}`) && tex.includes("{siunitx}") && tex.includes("{mhchem}"));
});

test(raw`a unit outside \SI is defined, one inside is left to siunitx`, () => {
  const outside = latexDocument("T", markdownToLatex(raw`$5\,\kilo\meter\per\second$`));
  for (const line of [raw`\providecommand{\meter}{\mathrm{m}}`, raw`\providecommand{\kilo}{\mathrm{k}}`, raw`\providecommand{\per}{/}`]) {
    assert.ok(outside.includes(line), line);
  }
  assert.ok(!latexDocument("T", raw`$\SI{5}{\kilo\meter\per\second}$`).includes("\\providecommand{\\meter}"));
});
