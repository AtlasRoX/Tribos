/**
 * An answer's Markdown as a LaTeX document body: headings, emphasis, inline code, lists, GFM tables, block quotes and
 * links. The text first gets the normalisation of the screen (preprocessMarkdown), so that math is $…$ or $$…$$ and a
 * price is no math. Math is already LaTeX and passes through; text outside math is escaped.
 */
import { type ChartBlock, equationLatex, parseAnswerUi, parseUiFence, type UiBlock } from "./genui.ts";
import { KATEX_MACROS, preprocessMarkdown } from "./markdownNormalize.ts";

const SECTION = ["section", "subsection", "subsubsection", "paragraph", "subparagraph", "subparagraph"];
const UNICODE_MATH: Record<string, string> = {
  "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ϵ": "epsilon", "ζ": "zeta",
  "η": "eta", "θ": "theta", "ϑ": "vartheta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "µ": "mu", "ν": "nu",
  "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "varsigma", "τ": "tau", "υ": "upsilon", "φ": "varphi",
  "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
  "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Υ": "Upsilon",
  "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega", "\u2126": "Omega", "±": "pm", "∓": "mp", "×": "times", "÷": "div", "·": "cdot",
  "⋅": "cdot", "∙": "cdot", "∗": "ast", "∘": "circ", "≤": "leq", "≥": "geq", "≠": "neq", "≈": "approx", "≃": "simeq",
  "≅": "cong", "≡": "equiv", "∼": "sim", "∝": "propto", "≪": "ll", "≫": "gg", "≲": "lesssim", "≳": "gtrsim",
  "∞": "infty", "∂": "partial", "∇": "nabla", "∫": "int", "∬": "iint", "∮": "oint", "∑": "sum", "∏": "prod",
  "→": "to", "←": "leftarrow", "↔": "leftrightarrow", "↑": "uparrow", "↓": "downarrow", "⇒": "Rightarrow",
  "⇐": "Leftarrow", "⇔": "Leftrightarrow", "↦": "mapsto", "⟶": "longrightarrow", "⇌": "rightleftharpoons",
  "∈": "in", "∉": "notin", "⊂": "subset", "⊆": "subseteq", "∪": "cup", "∩": "cap", "∅": "emptyset", "∀": "forall",
  "∃": "exists", "¬": "neg", "∧": "wedge", "∨": "vee", "⊕": "oplus", "⊗": "otimes", "⊥": "perp", "∥": "parallel",
  "‖": "Vert", "∠": "angle", "⟨": "langle", "⟩": "rangle", "ℏ": "hbar", "ℓ": "ell", "′": "prime", "″": "prime\\prime",
  "⋯": "cdots", "⋮": "vdots", "∴": "therefore", "†": "dagger", "√": "surd", "✓": "checkmark", "✔": "checkmark",
  "✗": "times", "✘": "times", "■": "blacksquare", "□": "square", "▪": "blacksquare", "ℝ": "mathbb{R}", "ℂ": "mathbb{C}",
  "ℕ": "mathbb{N}", "ℤ": "mathbb{Z}", "ℚ": "mathbb{Q}",
};
/** Characters that are not one command: digits and signs above and below the line, the minus sign, the degree. */
const UNICODE_OTHER: Record<string, string> = { "−": "-", "°": "{}^\\circ", "…": "\\ldots", "₋": "_{-}", "⁻": "^{-}" };
"⁰¹²³⁴⁵⁶⁷⁸⁹".split("").forEach((ch, i) => (UNICODE_OTHER[ch] = `^{${i}}`));
"₀₁₂₃₄₅₆₇₈₉".split("").forEach((ch, i) => (UNICODE_OTHER[ch] = `_{${i}}`));
Object.assign(UNICODE_OTHER, { "⁺": "^{+}", "ⁿ": "^{n}", "ⁱ": "^{i}", "₊": "_{+}", "ₙ": "_{n}", "ᵢ": "_{i}", "ⱼ": "_{j}", "ₓ": "_{x}" });
const SPACES: Record<string, string> = { "\u00a0": "~", "\u202f": "\\,", "\u2009": "\\,", "\u200a": "\\,", "\u2011": "-" };

const mathOf = (ch: string): string => (UNICODE_MATH[ch] ? `\\${UNICODE_MATH[ch]}` : UNICODE_OTHER[ch]);
const MATH_CHARS = [...Object.keys(UNICODE_MATH), ...Object.keys(UNICODE_OTHER)].join("");
const MATH_CHAR = new RegExp(`[${MATH_CHARS}]`, "gu");
const MATH_RUN = new RegExp(`√(\\d+(?:\\.\\d+)?|[A-Za-z](?![A-Za-z]))|[${MATH_CHARS}]+`, "gu");

/** "10⁻³" and "≈" as math; scripts side by side become one script. */
function unicodeToMath(text: string): string {
  return text
    .replace(MATH_RUN, (run, root?: string) => {
      if (root) return `$\\sqrt{${root}}$`;
      const tex = Array.from(run)
        .map((ch) => mathOf(ch) + (UNICODE_MATH[ch] && !UNICODE_MATH[ch].endsWith("}") ? " " : ""))
        .join("")
        .trimEnd();
      return `$${tex.replace(/\}\^\{|\}_\{/g, (seam, at: number) => {
        const opened = tex.slice(0, at).match(/[\^_](?=\{[^{}]*$)/)?.[0];
        return opened === seam[1] ? "" : seam;
      })}$`;
    })
    .replace(/[\u00a0\u202f\u2009\u200a\u2011]/g, (ch) => SPACES[ch])
    .replace(/[\u200b-\u200d\u2060\ufe0e\ufe0f\ufeff]/g, "");
}

/** \ensuremath holds in math and inside \text{…} alike. */
const unicodeInMath = (tex: string): string => tex.replace(MATH_CHAR, (ch) => `\\ensuremath{${mathOf(ch)}}`);

function escapeText(text: string): string {
  const escaped = text.replace(/[\\#%&_{}^~$]/g, (ch) => {
    if (ch === "\\") return "\\textbackslash{}";
    if (ch === "^") return "\\textasciicircum{}";
    if (ch === "~") return "\\textasciitilde{}";
    return `\\${ch}`;
  });
  return unicodeToMath(escaped);
}

const urlArgument = (url: string): string =>
  url.replace(/[%#&{}\\^]/g, (ch) => (/[%#&]/.test(ch) ? `\\${ch}` : `\\%${ch.charCodeAt(0).toString(16).toUpperCase()}`));

/** A display formula. Environments that are displays themselves may not stand inside \[ \]. */
function displayMath(tex: string): string {
  const body = unicodeInMath(tex.trim());
  if (/^\\begin\{(align|gather|equation|multline|eqnarray)\*?\}/.test(body)) return body;
  const rows = body.includes("\\\\") && !body.includes("\\begin{");
  return rows ? `\\[\n\\begin{gathered}\n${body}\n\\end{gathered}\n\\]` : `\\[\n${body}\n\\]`;
}

// What stands apart from the words of a line, read from left to right: code, escaped characters, math, pictures, links,
// quantities and chemical formulas written without dollar signs (\SI and \ce are commands of text too) and written line
// breaks.
const INLINE =
  /(`+)(?!`)([^]*?[^`])\1(?!`)|\\([!-/:-@[-`{-~])|\$\$((?:\\[^]|[^$\\])+)\$\$|\$((?:\\.|[^$\\\n])+)\$|!\[([^\]]*)\]\([^)\s]*\)|\[((?:[^[\]]|\[[^\]]*\])+)\]\((https?:(?:[^\s()]|\([^\s()]*\))+)(?:\s+"[^"]*")?\)|<(https?:[^\s>]+)>|(https?:\/\/[^\s<>)\]]*[^\s<>)\].,;:!?*_])|(\\(?:SI|si|SIrange|SIlist|qty|qtyrange|qtylist|unit|num|numrange|numlist|ang|ce|pu)(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{[^{}]*\})*\}){1,3})|<br\s*\/?>/g;
const MARKS: [RegExp, string][] = [
  [/\*\*\*(?=\S)([^]+?)(?<=\S)\*\*\*/g, "\\textbf{\\emph{"],
  [/\*\*(?=\S)([^]+?)(?<=\S)\*\*/g, "\\textbf{"],
  [/(?<![\w])__(?=\S)([^]+?)(?<=\S)__(?!\w)/g, "\\textbf{"],
  [/(?<!\*)\*(?=[^*\s])([^*]*?)(?<=\S)\*(?!\*)/g, "\\emph{"],
  [/(?<!\w)_(?=[^_\s])([^_]*?)(?<=\S)_(?!\w)/g, "\\emph{"],
  [/~~(?=\S)([^]+?)(?<=\S)~~/g, "\\sout{"],
];

/** Inline Markdown to LaTeX, leaving $…$ math untouched. A new line of the text is one of the page (as on screen); in a
 * table cell it is a space. */
export function inlineToLatex(line: string, inCell = false): string {
  const kept: string[] = [];
  const keep = (tex: string) => `\uE010${kept.push(tex) - 1}\uE011`;
  let text = line.replace(INLINE, (_all, _ticks, code, escaped, display, math, alt, label, url, auto, bare, quantity) => {
    if (code !== undefined) return keep(`\\texttt{${escapeText(inCell ? code.replace(/\\\|/g, "|") : code)}}`);
    if (escaped !== undefined) return keep(escapeText(escaped));
    if (display !== undefined) return keep(inCell ? `$\\displaystyle ${unicodeInMath(display.trim())}$` : displayMath(display));
    if (math !== undefined) return keep(`$${unicodeInMath(math)}$`);
    if (alt !== undefined) return keep(`\\emph{[Figure: ${escapeText(alt || "no title")}]}`);
    if (label !== undefined) return keep(`\\href{${urlArgument(url)}}{${inlineToLatex(label, inCell)}}`);
    if (auto !== undefined || bare !== undefined) return keep(`\\url{${urlArgument(auto ?? bare)}}`);
    if (quantity !== undefined) return keep(unicodeInMath(quantity));
    return inCell ? " " : keep(" \\\\ ");
  });
  const opened: string[] = [];
  for (const [mark, open] of MARKS) {
    text = text.replace(mark, (_all, inner: string) => {
      opened.push(open);
      return `\uE012${opened.length - 1}\uE013${inner}\uE014${opened.length - 1}\uE013`;
    });
  }
  return escapeText(text)
    .replace(/[ \t]*\n([ \t]*[[*])?/g, (_m, option?: string) => (inCell ? " " : ` \\\\\n${option ? "{}" : ""}`) + (option ?? ""))
    .replace(/\uE012(\d+)\uE013/g, (_m, i: string) => opened[Number(i)])
    .replace(/\uE014(\d+)\uE013/g, (_m, i: string) => "}".repeat(opened[Number(i)].split("{").length - 1))
    .replace(/\uE010(\d+)\uE011/g, (_m, i: string) => kept[Number(i)]);
}

/** LaTeX reads "[" after "\\" or \item as an option. */
const noOption = (tex: string): string => (/^\s*[[*]/.test(tex) ? `{}${tex}` : tex);

const splitCells = (row: string): string[] =>
  row.trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "").split(/(?<!\\)\|/).map((cell) => cell.trim());

const TABLE_DELIMITER = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;
const LINE_CHARS = 90; // about what a line of the page holds

function tableToLatex(rows: string[]): string {
  const marks = rows[1] !== undefined && TABLE_DELIMITER.test(rows[1]) ? splitCells(rows[1]) : [];
  const raw = rows.filter((_r, i) => !(i === 1 && marks.length)).map(splitCells);
  const cols = Math.max(...raw.map((c) => c.length));
  const printed = (cell: string) => cell.replace(/\\[A-Za-z]+|[{}$\\]/g, "").length; // commands take no room
  const widths = Array.from({ length: cols }, (_v, i) => Math.max(1, ...raw.map((r) => printed(r[i] ?? ""))));
  // A table wider than the page would run off it: its long columns get a width, in which their text wraps.
  const wide = widths.reduce((a, b) => a + b + 2, 0) > LINE_CHARS;
  const long = widths.map((w) => wide && w > 18);
  const short = widths.reduce((a, w, i) => a + (long[i] ? 2 : w + 2), 0);
  const share = Math.max(0.3, 1 - short / LINE_CHARS) * 0.95;
  const total = widths.reduce((a, w, i) => a + (long[i] ? Math.min(w, 60) : 0), 0);
  const spec = widths
    .map((w, i) => {
      if (long[i]) return `p{${((share * Math.min(w, 60)) / total).toFixed(2)}\\linewidth}`;
      const mark = marks[i] ?? "";
      return mark.endsWith(":") ? (mark.startsWith(":") ? "c" : "r") : "l";
    })
    .join("");
  const cells = raw.map((r) => r.map((c) => inlineToLatex(c, true)));
  const body = cells
    .map((c, i) => noOption([...c, ...Array(cols - c.length).fill("")].join(" & ")) + " \\\\" + (i === 0 ? " \\hline" : ""))
    .join("\n");
  return `\\begin{tabular}{${spec}}\n\\hline\n${body}\n\\hline\n\\end{tabular}`;
}

/** Text that code wrote, for the Markdown below. */
const literal = (text: string): string => text.replace(/[\\`*<>~$|]|\](?=\()|(?<!\w)_|_(?!\w)/g, "\\$&");
const named = (label: string, unit?: string): string => (unit ? `${label} (${unit})` : label);

/** A card of the screen (lib/genui.ts) as Markdown: a table, a quote, a formula, a list. */
function blockToMarkdown(block: UiBlock, plain: (text: string) => string): string {
  const parts: string[] = block.title && block.type !== "chart" && block.type !== "callout" ? [`**${plain(block.title)}**`] : [];
  const table = (header: string[], rows: string[][]) =>
    parts.push([header, header.map(() => "---"), ...rows].map((r) => `| ${r.map((c) => c.replace(/\s+/g, " ")).join(" | ")} |`).join("\n"));
  const checks = (items: { name: string; passed: boolean; detail?: string }[]) =>
    parts.push(items.map((c) => {
      const detail = c.detail ? ` (${c.detail.includes("\\") ? `$${c.detail}$` : plain(c.detail)})` : "";
      return `- ${c.passed ? "Passed" : "Failed"}: ${plain(c.name)}${detail}`;
    }).join("\n"));
  if (block.type === "stats") {
    const exactOf = (it: (typeof block.items)[number]) => (it.exact_latex && it.exact_latex !== it.value ? `$${it.exact_latex}$` : "");
    const exact = block.items.some(exactOf);
    const noted = block.items.some((it) => it.secondary || it.note);
    table(
      ["Quantity", ...(exact ? ["Exact"] : []), "Value", ...(noted ? ["Note"] : [])],
      block.items.map((it) => [
        plain(it.label),
        ...(exact ? [exactOf(it)] : []),
        plain(`${it.value} ${it.unit ?? ""}`.trim()),
        ...(noted ? [plain([it.secondary, it.note].filter(Boolean).join("; "))] : []),
      ])
    );
  } else if (block.type === "table") {
    table(block.columns.map((c) => plain(named(c.label, c.unit))), block.rows.map((r) => block.columns.map((c) => plain(r[c.key] ?? ""))));
  } else if (block.type === "equation") {
    const { latex, split } = equationLatex(block);
    parts.push(`$$\n${latex}\n$$`);
    if (!split) for (const p of block.parts) parts.push(plain(p.label), `$$\n${p.latex}\n$$`);
    if (block.checks.length) checks(block.checks);
  } else if (block.type === "checks") {
    checks(block.items);
  } else if (block.type === "steps") {
    parts.push(block.items.map((it, i) => `${i + 1}. ${[plain(it.title), it.latex && `$${it.latex}$`].filter(Boolean).join(": ")}${it.note ? ` (${plain(it.note)})` : ""}`).join("\n"));
  } else if (block.type === "callout") {
    parts.push(`> ${block.title ? `**${plain(block.title)}** ` : ""}${plain(block.text).replace(/\s*\n\s*/g, " ")}`);
  } else {
    parts.push(chartText(block, plain));
  }
  if ("caption" in block && block.caption) parts.push(`*${plain(block.caption)}*`);
  return parts.join("\n\n");
}

const chartText = (block: ChartBlock, plain: (text: string) => string): string =>
  `*Figure: ${plain(block.title || "chart")} (the picture is in the PDF and Word exports).*`;

const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+(.*)|\s*)$/;
const RULE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
const FENCE = /^\s*(`{3,}|~{3,})\s*([^`]*)$/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/;
const QUOTE = /^\s*>\s?/;
const TABLE_LINE = /^\s*\|.*\|\s*$/;
const COUNTERS = ["enumi", "enumii", "enumiii", "enumiv"];
const indentOf = (line: string): number => /^\s*/.exec(line)![0].length;
const isItem = (line: string): boolean => LIST_ITEM.test(line) && !RULE.test(line);
const startsBlock = (line: string): boolean =>
  FENCE.test(line) || HEADING.test(line) || RULE.test(line) || QUOTE.test(line) || TABLE_LINE.test(line) || line.trim() === "$$" || isItem(line);

/** The lines of a document, a list item or a quote as LaTeX lines. `depth` counts the numbered lists around them. */
function blocksToLatex(lines: string[], depth = 0): string[] {
  const out: string[] = [];
  let prose = false; // the line before this one is running text
  let paragraph: string[] = []; // its lines so far: bold text may go on in the next one
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const wasProse = prose;
    prose = false;
    const fence = FENCE.exec(line);
    if (fence) {
      const code: string[] = [];
      const indent = indentOf(line);
      while (++i < lines.length) {
        const close = /^\s*(`{3,}|~{3,})\s*$/.exec(lines[i]);
        if (close && close[1][0] === fence[1][0] && close[1].length >= fence[1].length) break;
        code.push(lines[i].slice(Math.min(indent, indentOf(lines[i]))));
      }
      const block = fence[2].trim() === "ui" ? parseUiFence(code.join("\n")) : null;
      if (block) out.push(...blocksToLatex(preprocessMarkdown(blockToMarkdown(block, (t) => t.replace(/(?<!\\)\|/g, "\\|"))).split("\n"), depth));
      else out.push("\\begin{verbatim}", ...code, "\\end{verbatim}");
      continue;
    }
    if (line.trim() === "$$") {
      const tex: string[] = [];
      while (++i < lines.length && lines[i].trim() !== "$$") tex.push(lines[i].trim());
      out.push(displayMath(tex.join("\n")));
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      const title = inlineToLatex(heading[2].replace(/^\d+(\.\d+)*\.?\s+/, ""), true);
      out.push(`\\${SECTION[heading[1].length - 1]}{${title}}`);
      continue;
    }
    if (TABLE_LINE.test(line) || (line.includes("|") && TABLE_DELIMITER.test(lines[i + 1] ?? "") && lines[i + 1].includes("|"))) {
      const rows = [line];
      while (i + 1 < lines.length && lines[i + 1].includes("|") && lines[i + 1].trim()) rows.push(lines[++i]);
      out.push(tableToLatex(rows));
      continue;
    }
    if (RULE.test(line)) {
      out.push("\\medskip\\hrule\\medskip");
      continue;
    }
    const item = LIST_ITEM.exec(line);
    // "1987. A good year" in a paragraph is no list: only one that starts at 1 may interrupt it.
    if (item && !(wasProse && /^\d/.test(item[2]) && parseInt(item[2], 10) !== 1)) {
      const list = readList(lines, i, depth);
      out.push(...list.tex);
      i = list.last;
      continue;
    }
    if (QUOTE.test(line)) {
      const quoted = [line.replace(QUOTE, "")];
      while (i + 1 < lines.length && QUOTE.test(lines[i + 1])) quoted.push(lines[++i].replace(QUOTE, ""));
      const inner = blocksToLatex(quoted, depth).join("\n").trim();
      out.push(inner.includes("\n") ? `\\begin{quote}\n${inner}\n\\end{quote}` : `\\begin{quote}${inner}\\end{quote}`);
      continue;
    }
    if (!line.trim()) {
      out.push("");
      continue;
    }
    // A line that follows another prose line is a new line of the same paragraph (as on screen), not a space.
    if (wasProse) out.pop();
    else paragraph = [];
    paragraph.push(line.trim().replace(/(?:\\|<br\s*\/?>)$/, ""));
    out.push(noOption(inlineToLatex(paragraph.join("\n"))));
    prose = true;
  }
  return out;
}

/** The list that starts at `from`: its items with everything indented under them, over blank lines too. */
function readList(lines: string[], from: number, depth: number): { tex: string[]; last: number } {
  const first = LIST_ITEM.exec(lines[from])!;
  const numbered = /^\d/.test(first[2]);
  const kind = numbered ? "enumerate" : "itemize";
  const tex = [`\\begin{${kind}}`];
  const start = parseInt(first[2], 10);
  if (numbered && start !== 1 && COUNTERS[depth]) tex.push(`  \\setcounter{${COUNTERS[depth]}}{${start - 1}}`);
  let i = from;
  let last = from;
  while (i < lines.length) {
    const item = isItem(lines[i]) ? LIST_ITEM.exec(lines[i]) : null;
    if (!item || /^\d/.test(item[2]) !== numbered) break;
    const gap = (item[3] || " ").length - (item[4] ?? "").length;
    const content = item[1].length + item[2].length + (gap > 4 ? 1 : gap);
    const body = [item[4] ?? ""];
    last = i;
    while (++i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        body.push("");
        continue;
      }
      const lazy = Boolean(lines[i - 1].trim()) && !startsBlock(line); // goes on with the paragraph above it
      if (indentOf(line) < content && !lazy) break;
      body.push(line.slice(Math.min(content, indentOf(line))));
      last = i;
    }
    const inner = blocksToLatex(body, depth + (numbered ? 1 : 0)).join("\n").trim();
    tex.push(`  \\item ${inner}`);
  }
  tex.push(`\\end{${kind}}`);
  return { tex, last };
}

export function markdownToLatex(markdown: string): string {
  // \[ \] in a list item keeps the item's indent, or it would end the list.
  const indented = markdown.replace(/\r\n?/g, "\n").replace(/^([ \t]+)\\\[([^]*?)(?<!\\)\\\][ \t]*$/gm, (_m, indent: string, tex: string) =>
    [`${indent}$$`, ...tex.split("\n").filter((l) => l.trim()).map((l) => indent + l.trim()), `${indent}$$`].join("\n"));
  const lines = preprocessMarkdown(indented).split("\n");
  return blocksToLatex(lines).join("\n").replace(/\n{3,}/g, "\n\n").trim() + "\n";
}

// Packages a formula may need beyond amsmath, and KaTeX's own short commands (KATEX_MACROS), which LaTeX does not have.
const PACKAGES: [RegExp, string][] = [
  [/\\(?:ce|pu)(?![A-Za-z])/, "\\usepackage[version=4]{mhchem}"],
  [/\\(?:SI|si|unit|qty|num|ang)(?![A-Za-z])/, "\\usepackage{siunitx}"],
  [/\\[bx]?cancel(?![A-Za-z])/, "\\usepackage{cancel}"],
  [/\\bm(?![A-Za-z])/, "\\usepackage{bm}"],
  [/\\(?:bra|ket|braket|Bra|Ket|Braket)(?![A-Za-z])/, "\\usepackage{braket}"],
  [/\\mathscr(?![A-Za-z])/, "\\usepackage{mathrsfs}"],
  [/\\(?:textcolor|color|colorbox)(?![A-Za-z])/, "\\usepackage{xcolor}"],
  [/\\(?:coloneqq|eqqcolon|xleftrightarrow)(?![A-Za-z])/, "\\usepackage{mathtools}"],
  [/\\oii?int(?![A-Za-z])/, "\\usepackage{esint}"],
  [/\\sout(?![A-Za-z])/, "\\usepackage[normalem]{ulem}"],
];
const COMMANDS: Record<string, string> = {
  degree: "{\\ensuremath{^{\\circ}}}", celsius: "{\\ensuremath{{}^{\\circ}\\mathrm{C}}}",
  degreeCelsius: "{\\ensuremath{{}^{\\circ}\\mathrm{C}}}", ohm: "{\\ensuremath{\\Omega}}",
  abs: "[1]{\\left|#1\\right|}", norm: "[1]{\\left\\|#1\\right\\|}", dd: "{\\mathrm{d}}",
  argmax: "{\\operatorname*{arg\\,max}}", argmin: "{\\operatorname*{arg\\,min}}", sgn: "{\\operatorname{sgn}}",
  Tr: "{\\operatorname{Tr}}", Q: "{\\mathbb{Q}}", R: "{\\mathbb{R}}", N: "{\\mathbb{N}}", Z: "{\\mathbb{Z}}",
  lt: "{<}", gt: "{>}", bold: "[1]{\\mathbf{#1}}", micro: "{\\mu}", per: "{/}", squared: "{^{2}}", cubed: "{^{3}}",
  // Units that stand in a formula without \SI: "5\,\meter".
  ...Object.fromEntries(Object.entries(KATEX_MACROS).filter(([, tex]) => /^[A-Za-z]+$/.test(tex)).map(([name, tex]) => [name.slice(1), `{\\mathrm{${tex}}}`])),
};
const uses = (tex: string, command: string): boolean => new RegExp(`\\\\${command}(?![A-Za-z])`).test(tex);
/** siunitx knows its units itself. */
const SI_ARGUMENTS = /(\\(?:SI|si|SIrange|SIlist|qty|qtyrange|qtylist|unit)(?:\[[^\]]*\])?)(?:\{(?:[^{}]|\{[^{}]*\})*\}){1,3}/g;

/** The question as a title: one line, cut before a formula rather than inside it. */
function titleToLatex(title: string): string {
  let text = preprocessMarkdown(title.replace(/\s+/g, " ").trim()).replace(/\s+/g, " ").replace(/\$\$/g, "$").trim();
  if (text.length > 200) {
    text = text.slice(0, 200).replace(/\s\S*$/, "");
    if ((text.match(/(?<!\\)\$/g) ?? []).length % 2) text = text.slice(0, text.lastIndexOf("$"));
    text = `${text.trimEnd()}…`;
  }
  return inlineToLatex(text, true);
}

/** A complete, compilable document around the body. */
export function latexDocument(title: string, body: string): string {
  const heading = titleToLatex(title);
  const all = `${heading}\n${body}`;
  const outsideUnits = all.replace(SI_ARGUMENTS, "$1");
  // Letters and signs pdfLaTeX has: Western European ones, the usual punctuation, and those declared below.
  const known = new RegExp(`[\\u0000-\\u017f\\u2010-\\u2026\\u2030\\u20ac\\u2122${MATH_CHARS}]`, "gu");
  const foreign = [...new Set(Array.from(all.replace(known, "")))].filter((ch) => ch.trim());
  const engine = foreign.length
    ? [
        "% !TeX program = xelatex",
        `% pdfLaTeX cannot set these characters of the text: ${foreign.slice(0, 20).join(" ")}`,
        "% Compile with XeLaTeX or LuaLaTeX, and choose a font that has them with \\setmainfont.",
      ]
    : [];
  return [
    ...engine,
    "\\documentclass[11pt]{article}",
    ...(foreign.length ? ["\\usepackage{fontspec}"] : ["\\usepackage[utf8]{inputenc}", "\\usepackage[T1]{fontenc}"]),
    ...PACKAGES.filter(([command]) => command.test(all)).map(([, line]) => line),
    "\\usepackage{amsmath,amssymb,booktabs,hyperref}",
    ...Object.entries(COMMANDS).filter(([name]) => uses(outsideUnits, name)).map(([name, meaning]) => `\\providecommand{\\${name}}${meaning}`),
    "\\providecommand{\\DeclareUnicodeCharacter}[2]{} % only pdfLaTeX has and needs it",
    ...[...Object.keys(UNICODE_MATH), ...Object.keys(UNICODE_OTHER)].map((ch) =>
      `\\DeclareUnicodeCharacter{${ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}}{\\ensuremath{${mathOf(ch)}}}`),
    `\\title{${heading}}`,
    "\\date{}",
    "\\begin{document}",
    "\\maketitle",
    body,
    "\\end{document}",
    "",
  ].join("\n");
}

/** The whole answer as a document: the results panel that stands above it on screen (answer_ui), then its text. */
export function answerDocument(question: string, answer: string, answerUi?: unknown): string {
  const panel = parseAnswerUi(answerUi);
  const results = panel ? `## ${literal(panel.title)}\n\n${panel.blocks.map((b) => blockToMarkdown(b, literal)).join("\n\n")}\n\n## Answer\n\n` : "";
  return latexDocument(question || "Tribos answer", markdownToLatex(results + answer));
}
