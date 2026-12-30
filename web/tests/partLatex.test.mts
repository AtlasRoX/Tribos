// Run with: node --test web/tests/partLatex.test.mts   (Node 24 strips the TypeScript types)
// "Copy as LaTeX" and answer.tex: every notation of the answer arrives as LaTeX that compiles.
import { test } from "node:test";
import assert from "node:assert/strict";
import { answerDocument, inlineToLatex, latexDocument, markdownToLatex } from "../src/lib/markdownToLatex.ts";
import { preprocessMarkdown } from "../src/lib/markdownNormalize.ts";

const raw = String.raw;
const count = (text: string, part: string) => text.split(part).length - 1;

test(raw`\( \) and \[ \] become formulas, not escaped text`, () => {
  const tex = markdownToLatex(raw`Inline \(x^2 + y_1\) and

\[
\begin{aligned} a &= b \\ c &= d \end{aligned}
\]`);
  assert.ok(tex.includes("Inline $x^2 + y_1$ and"));
  assert.ok(tex.includes(raw`\[
\begin{aligned} a &= b \\ c &= d \end{aligned}
\]`));
  assert.ok(!tex.includes("textbackslash"));
});

test("a price is a dollar sign, in a sentence and in a table", () => {
  assert.equal(markdownToLatex("It costs $5 per kg, not $10.").trim(), raw`It costs \$5 per kg, not \$10.`);
  assert.ok(markdownToLatex("| A | B |\n|---|---|\n| $5 | $10 |").includes(raw`\$5 & \$10 \\`));
  assert.equal(inlineToLatex(raw`escaped \$5 and $x$`), raw`escaped \$5 and $x$`);
  // On screen too the two prices are two cells.
  assert.ok(preprocessMarkdown("| A | B |\n|---|---|\n| $5 | $10 |").includes(raw`| \$5 | \$10 |`));
});

test("a list with blank lines and details is one list with its own numbers", () => {
  const tex = markdownToLatex("1. **First**\n\n   Detail.\n\n2. Second\n   - inner\n     1. deep\n\n3. Third\n\nAfter.\n\n4. four\n5. five");
  assert.equal(count(tex, raw`\begin{enumerate}`), 3); // the list, the one inside it, and the one that starts at 4
  assert.match(tex, /\\item \\textbf\{First\}\n\nDetail\.\n {2}\\item Second\n\\begin\{itemize\}\n {2}\\item inner/);
  assert.match(tex, /\\end\{enumerate\}\n\\end\{itemize\}\n {2}\\item Third\n\\end\{enumerate\}/);
  assert.match(tex, /\\setcounter\{enumi\}\{3\}\n {2}\\item four/);
  const steps = markdownToLatex(raw`1. Solve

   \[x = 1\]

2. Check`);
  assert.equal(count(steps, raw`\begin{enumerate}`), 1);
  assert.match(steps, /\\\[\nx = 1\n\\\]/);
  assert.ok(!markdownToLatex("It was in\n1987. A good year.").includes("enumerate"));
});

test("a bar inside a formula ends no cell; a row that starts with a bracket is no option", () => {
  const tex = markdownToLatex(raw`| Field | $|E|$ | 5.2 |
|---|:-:|--:|
| Gain | $|H(j\omega)|$ | 0.707 |
| [0, 1] | $\|x\|$ | 3 |`);
  assert.ok(tex.includes(raw`\begin{tabular}{lcr}`));
  assert.ok(tex.includes(raw`Field & $\vert E\vert$ & 5.2 \\`));
  assert.ok(tex.includes(raw`Gain & $\vert H(j\omega)\vert$ & 0.707 \\`));
  assert.ok(tex.includes(raw`{}[0, 1] & $\|x\|$ & 3 \\`));
  assert.ok(markdownToLatex("- [ ] open").includes(raw`\item {}[ ] open`));
});

test("a table wider than the page wraps its long column", () => {
  const tex = markdownToLatex(`| Name | Text |\n|---|---|\n| a | ${"many words ".repeat(20)} |`);
  assert.match(tex, /\\begin\{tabular\}\{lp\{0\.\d\d\\linewidth\}\}/);
});

test("signs outside ASCII become math, inside a formula too", () => {
  assert.equal(inlineToLatex("v ≈ 3 m/s² → 10⁻³, √2, ∂u, x₁₂, −4"),
    raw`v $\approx$ 3 m/s$^{2}$ $\to$ 10$^{-3}$, $\sqrt{2}$, $\partial$u, x$_{12}$, $-$4`);
  assert.equal(inlineToLatex(raw`$α \le 5\,\text{µm}$`), raw`$\ensuremath{\alpha} \le 5\,\text{\ensuremath{\mu}m}$`);
  assert.ok(latexDocument("T", "x").includes(raw`\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}`));
});

test("the document loads what its formulas need and names the engine a text needs", () => {
  const plain = latexDocument("T", "x");
  assert.ok(!/mhchem|siunitx|fontspec|xelatex/.test(plain) && plain.includes("inputenc"));
  const special = latexDocument("T", markdownToLatex(raw`$$\ce{H2O} + \SI{5}{\meter} + \abs{x}$$`));
  assert.ok(special.includes("{mhchem}") && special.includes("{siunitx}") && special.includes(raw`\providecommand{\abs}[1]`));
  const chinese = latexDocument("T", "热");
  assert.ok(chinese.startsWith("% !TeX program = xelatex") && chinese.includes("fontspec") && !chinese.includes("inputenc"));
});

test("a title keeps its formula, on one line and never cut inside", () => {
  assert.ok(latexDocument("Why is\nthe gap $2\\frac{1}{2}$ mm & not $5?", "x").includes(raw`\title{Why is the gap $2\frac{1}{2}$ mm \& not \$5?}`));
  const long = latexDocument(`${"word ".repeat(38)}$\\frac{a + b + c}{d + e + f}$`, "x");
  assert.match(long, /\\title\{(?:word )+word\$\\ldots\$\}/);
});

test("emphasis around a formula, code with marks, links and displays that are environments", () => {
  assert.equal(inlineToLatex(raw`**bold $\sigma_{\max}$** snake_case_name`), raw`\textbf{bold $\sigma_{\max}$} snake\_case\_name`);
  assert.equal(inlineToLatex("`$x$ 5%` and ~~old~~"), raw`\texttt{\$x\$ 5\%} and \sout{old}`);
  assert.equal(inlineToLatex("[a_b](https://a.org/x%20y#z_1)"), raw`\href{https://a.org/x\%20y\#z_1}{a\_b}`);
  assert.equal(markdownToLatex("$$\n\\begin{align*}\na &= b\n\\end{align*}\n$$").trim(), "\\begin{align*}\na &= b\n\\end{align*}");
  assert.match(markdownToLatex("$$\na = b \\\\ c = d\n$$"), /\\begin\{gathered\}/);
});

test("a card of the answer and the results panel above it are written out", () => {
  const card = markdownToLatex('```ui\n{"type":"stats","title":"Key","items":[{"label":"f_n","value":"3.2","unit":"Hz"}]}\n```');
  assert.ok(card.includes(raw`f\_n & 3.2 Hz \\`) && !card.includes("verbatim"));
  assert.ok(markdownToLatex("```ui\nnot json\n```").includes("\\begin{verbatim}\nnot json\n\\end{verbatim}"));
  const ui = { version: 1, title: "Results at a glance", source: "computed", blocks: [
    { type: "equation", title: "Exact solution", latex: "x(t) = e^{-t}", parts: [], checks: [{ name: "substitution", passed: true }] },
    { type: "table", title: "Requested values", columns: [{ key: "t", label: "t", unit: "s" }, { key: "x", label: "|x|", unit: "m" }],
      rows: [{ t: "0.5", x: "0.1194745" }], caption: "" },
  ] };
  const tex = answerDocument("Q", "See the panel above.", ui);
  for (const part of ["Results at a glance", "x(t) = e^{-t}", "Passed: substitution", "t (s) & |x| (m)", "0.5 & 0.1194745", raw`\subsection{Answer}`]) {
    assert.ok(tex.includes(part), part);
  }
  assert.ok(!answerDocument("Q", "Text.", undefined).includes("subsection"));
});
