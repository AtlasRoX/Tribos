import assert from "node:assert/strict";
import test from "node:test";
import { artifactDisclosure } from "../src/lib/artifactDisclosure.ts";
import { calculationCheck } from "../src/lib/confidenceDisplay.ts";

const DATA = {
  method: "calculation_match",
  answer_confidence: null,
  label: "1 stated value equals the calculated result",
  basis: ["max deflection: 28.1 mm: equals the computed value 28.125 mm (Beam bending)"],
  calibration: { note: "Values in the answer were compared with the results of the calculation that was run." },
  claims: [],
};

test("a computed answer shows the compared values instead of support scores", () => {
  const check = calculationCheck(DATA);
  assert.equal(check?.label, DATA.label);
  assert.deepEqual(check?.basis, DATA.basis);
  assert.match(check?.note ?? "", /compared with the results/);
});

test("it stays closed: a missing score is not a low score", () => {
  assert.notEqual(artifactDisclosure({ artifacts: { claim_confidence: DATA } }).claim_confidence, true);
});

test("an answer scored against sources keeps its scores", () => {
  assert.equal(calculationCheck({ method: "logistic", answer_confidence: 0.8, claims: [] }), null);
  assert.equal(calculationCheck(null), null);
});

test("missing fields do not break the card", () => {
  const check = calculationCheck({ method: "calculation_match", basis: "x" });
  assert.deepEqual(check, { label: "Stated values equal the calculated results", basis: [], note: "" });
});
