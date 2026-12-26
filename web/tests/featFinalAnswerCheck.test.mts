import assert from "node:assert/strict";
import test from "node:test";
import { verificationState } from "../src/lib/verificationState.ts";

const report = (state: string, extra: Record<string, unknown> = {}) => ({
  passed: true,
  defects: [],
  claims: [{ status: "supported" }, { status: "inconclusive" }],
  coverage: { extracted: 2, evaluated: 1 },
  status: "checked",
  final_answer: { state, detail: "A second, independent solution reached another result: A." },
  ...extra,
});

test("a second solution that disagrees is shown as a problem, with its result", () => {
  const s = verificationState(report("differs"));
  assert.equal(s.kind, "problems");
  assert.match(s.text, /another result: A\..*Check the answer/);
});

test("an unconfirmed result is said before the count of correct steps", () => {
  const s = verificationState(report("not_confirmed"));
  assert.equal(s.kind, "checked");
  assert.match(s.text, /^The final result was not confirmed/);
});

test("a chosen option with no checkable statement counts as checked when a second solution agrees", () => {
  const none = { claims: [], coverage: { extracted: 0, evaluated: 0 }, status: "not_evaluated" };
  assert.equal(verificationState(report("agrees", none)).kind, "checked");
  assert.equal(verificationState(report("not_confirmed", none)).kind, "not_evaluated");
});

test("an agreement is called a hint, and says that a program was run", () => {
  const detail = "A second program, written from the question alone and run by Tribos, gives the same result. This is a hint, not proof.";
  assert.match(verificationState(report("agrees", { final_answer: { state: "agrees", detail } })).text, /^A second program.*hint, not proof/);
  assert.match(verificationState(report("agrees", { final_answer: { state: "agrees" } })).text, /hint, not proof/);
});

test("an answer without a single result reads as before", () => {
  assert.equal(verificationState(report("", { final_answer: null })).text, "1 of 2 claims checked and supported; 1 could not be checked");
});

test("a value that a simulation gave says so", () => {
  const detail = "A simulation or script made for this question gave the result.";
  assert.match(verificationState(report("calculated", { final_answer: { state: "calculated", detail } })).text, /simulation or script/);
});
