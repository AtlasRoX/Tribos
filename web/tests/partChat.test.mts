// The main chat: what a question asked again carries, which chat a button acts on, and what is said when an action
// cannot be done. The page itself is not rendered here; its source is read.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { messageImageContext } from "../src/components/questionInputs.ts";

const root = new URL("../src/", import.meta.url);
const source = (path: string) => readFileSync(new URL(path, root), "utf8").replace(/\r\n/g, "\n");
// The page and the hooks it is made of.
const page = ["app/page.tsx", "hooks/useComposerImages.ts", "hooks/useFileDrop.ts", "hooks/useChatRuns.ts", "hooks/useChatHistory.ts"].map(source).join("\n");
/** The page's text from `start` up to the next `end`. */
const part = (start: string, end: string): string => {
  const at = page.indexOf(start);
  assert.ok(at >= 0, `not found: ${start}`);
  return page.slice(at, page.indexOf(end, at + start.length));
};

test("no effect returns what a scroll call returns", () => {
  // scrollIntoView returns a promise in current browsers; React calls it as a cleanup and the whole page fails.
  const files = readdirSync(root, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".tsx"));
  assert.ok(files.length > 50);
  for (const file of files) {
    assert.doesNotMatch(source(file.replace(/\\/g, "/")), /Effect\(\(\) => [^{\n]*\.scroll\w*\(/, file);
  }
});

test("a question asked again sends the text read from its images", () => {
  const images = [{ name: "a.png", text: " x + 1 = 3 " }, { name: "b.png" }];
  assert.deepEqual(messageImageContext(images), [{ name: "a.png", text: "x + 1 = 3" }]);
  assert.equal(messageImageContext([{ name: "b.png" }]), undefined);
  assert.equal(messageImageContext(undefined), undefined);
});

test("retry, edit, ask again and send again carry the question's own files and images", () => {
  assert.match(page, /handleSendMessage\(messages\[at\]\.content, messages\.slice\(0, at\), messages\[at\]\)/);
  assert.match(page, /handleSendMessage\(text, messages\.slice\(0, at\), messages\[at\]\)/);
  assert.match(page, /onRetry=\{\(\) => void handleSendMessage\(msg\.content, messages\.slice\(0, idx\), msg\)\}/);
  assert.match(page, /onResend=\{\(\) => void handleSendMessage\(msg\.content, undefined, msg\)\}/);
  const send = part("const handleSendMessage = async", "const systemMessage");
  // A file attached after the question goes along too: its chip is in the composer.
  assert.match(send, /source\s*\? \[\.\.\.\(source\.attachments \?\? \[\]\), \.\.\.attachedDatasets\]\.filter\([^\n]*\.slice\(0, 5\)\s*: attachedDatasets/);
  assert.match(send, /source \? messageImageContext\(source\.images\)/);
  assert.match(send, /if \(!textToSend\) setInputMessage\(""\)/); // the draft in the composer stays
});

test("a request made during an answer is kept and explained", () => {
  const busy = part("if (isProcessing) {\n      if (textToSend", "if (runInBackground");
  assert.match(busy, /setComposerText\(textToSend\)/);
  assert.match(busy, /pushAlert\(/);
});

test("choosing a chat, a project or a job closes the page that covers it", () => {
  assert.match(part("const leavePages", "const openProject"), /setResearch\(null\)[\s\S]*showRoute\(/);
  assert.match(part("onSelect={(inv) => {", "}}"), /leavePages\(inv\.id\)/);
  assert.match(part("const openThreadFromPalette", "const paletteActions"), /leavePages\(id\)/);
  assert.match(part("const handleOpenJob", "const startedAt"), /leavePages\(/);
  assert.equal(part("const handleResetSession", "const resetSessionRef").match(/leavePages\(/g)?.length, 2);
  assert.doesNotMatch(page, /onOpenProject=\{\(id\) => setProjectViewId\(id\)\}/);
});

test("Enter in an input method does not send the question", () => {
  const keys = part("onKeyDown={(e) => {\n                  if (e.nativeEvent", "submitComposer()");
  assert.ok(keys.indexOf("isComposing") < keys.indexOf("slashQuery"));
});

test("only the chat that runs shows the Stop button", () => {
  assert.match(page, /\{liveHere \? \(\s*<button\s+type="button"\s+className="send-btn send-btn-stop"/);
});

test("a stopped question without any text does not speak of an answer above", () => {
  assert.match(page, /partial\s*\? "> Stopped\. The answer above is incomplete and was not verified\."\s*: "> Stopped before the answer started\."/);
});

test("the browser asks before a reload ends a running answer", () => {
  const send = part("const handleSendMessage = async", "const followedJobRef");
  assert.match(send, /addEventListener\("beforeunload", beforeUnload\)/);
  assert.match(send, /finally \{\s*window\.removeEventListener\("beforeunload", beforeUnload\)/);
});

test("text typed before the history has loaded stays, and files stay in their conversation", () => {
  const swap = part("const from = draftThreadRef.current;", "}, [threadId]);");
  assert.match(swap, /typed\.trim\(\) \? typed : draft/);
  assert.match(swap, /filesByThreadRef\.current\.set\(from, attachedDatasets\)/);
  assert.match(swap, /setAttachedDatasets\(/);
});

test("a search hit is not scrolled away, and a chat opens at its newest message", () => {
  assert.match(part("const handleSelectInvestigation", "setMessages(msgs)"), /isNearBottomRef\.current = pendingScrollRef\.current === null/);
});

test("every dropped file is taken in turn or named as not added", () => {
  assert.match(part("const addImages", "for (const file of picked)"), /pushAlert\(/);
  assert.match(part("const onDrop = (e: DragEvent)", "const onPaste"), /setDroppedFiles\(\(waiting\) => \[\.\.\.waiting, \.\.\.data\]\)/);
  assert.match(source("components/ComposerAddMenu.tsx"), /if \(!dropped \|\| pendingFile \|\| uploading\) return;/);
});
