/**
 * Layout of the model's own reasoning text (plain TypeScript, no React, so the node tests can import it).
 *
 * A model often thinks in one unbroken wall of text. It is set in short paragraphs here; no word is changed, and it is
 * not parsed as Markdown, because raw thoughts are full of `a*b*c`, `x_1` and `e^{-t}` that Markdown would garble.
 */

/** A paragraph ends at the first sentence end after this many characters. */
export const PARAGRAPH_CHARS = 320;

const SENTENCE_END = /[.?!]["')\]]?[ \t]+(?=["'(]?[A-Z])/g;
// A full stop after one of these does not end a sentence ("Eq. A", "e.g. Newton", "J. Smith").
const ABBREVIATION = /(?:^|[\s(])(?:e\.g|i\.e|cf|vs|etc|approx|eqs?|figs?|refs?|no|dr|prof|[A-Z])\.$/i;

/** One line cut into pieces at sentence ends, each at least PARAGRAPH_CHARS long except the last. */
function splitLine(line: string): string[] {
  const pieces: string[] = [];
  let start = 0;
  for (const match of line.matchAll(SENTENCE_END)) {
    const end = match.index + match[0].trimEnd().length;
    if (end - start < PARAGRAPH_CHARS || ABBREVIATION.test(line.slice(Math.max(0, end - 12), end))) continue;
    pieces.push(line.slice(start, end));
    start = match.index + match[0].length;
  }
  pieces.push(line.slice(start));
  return pieces;
}

/**
 * The paragraphs of a reasoning text. Blank lines separate paragraphs, a long line is cut at sentence ends, and a
 * fenced code block stays whole. A break depends only on the text before it and the next letter, so a paragraph that
 * is complete never changes while more text streams in.
 */
export function reasoningParagraphs(text: string): string[] {
  const paragraphs: string[] = [];
  let current: string[] = [];
  let fenced = false;
  const flush = () => {
    const paragraph = current.join("\n").trim();
    if (paragraph) paragraphs.push(paragraph);
    current = [];
  };
  for (const line of text.split(/\r?\n/)) {
    const fence = line.trimStart().startsWith("```");
    if (fenced || fence) {
      current.push(line);
      if (fence) fenced = !fenced;
      continue;
    }
    if (!line.trim()) {
      flush();
      continue;
    }
    const [first, ...rest] = splitLine(line);
    current.push(first);
    for (const piece of rest) {
      flush();
      current.push(piece);
    }
  }
  flush();
  return paragraphs;
}

export interface ReasoningSpan {
  kind: "text" | "strong" | "code";
  text: string;
}

// Only marks that cannot be arithmetic: "**Plan the run**" set off by spaces, and `code` on one line. `x**2` stays.
const INLINE = /(?<=^|\s)\*\*([A-Za-z][^*\n]*[^*\s])\*\*(?=$|[\s.,;:!?)])|(?<!`)`([^`\n]+)`(?!`)/g;

/** The spans of one paragraph: bold headings and inline code are set as such, everything else is shown as written. */
export function reasoningSpans(paragraph: string): ReasoningSpan[] {
  const spans: ReasoningSpan[] = [];
  let at = 0;
  for (const match of paragraph.matchAll(INLINE)) {
    if (match.index > at) spans.push({ kind: "text", text: paragraph.slice(at, match.index) });
    spans.push(match[1] !== undefined ? { kind: "strong", text: match[1] } : { kind: "code", text: match[2] });
    at = match.index + match[0].length;
  }
  if (at < paragraph.length) spans.push({ kind: "text", text: paragraph.slice(at) });
  return spans;
}
