import assert from "node:assert/strict";
import { test } from "node:test";
import { checkLevels, pictureSrc, quantityLabel, requirementText, solverStudies, studyBadge, type SolverStudy } from "../src/components/artifacts/continuumData.ts";
import { FEATURE_ARTIFACT_KEYS } from "../src/components/artifacts/artifactKeys.ts";

const study: SolverStudy = {
  run_id: "cnt_1", kind: "structural", title: "Bracket", verified: false, wanted_seal: "mesh_independent", reason: "refinement: gci",
  seals: ["geometry_valid"], quantities: [], requirements: [], assumptions: [], notes: [], files: [], picture: null,
  checks: [
    { name: "closed", level: "L0", value: 0, passed: true },
    { name: "gci:max_von_mises", level: "refinement", value: 30, passed: false, detail: "30 %" },
    { name: "levels", level: "refinement", value: 3 },
  ],
};

test("a study is verified only when the backend says it earned the seal it was after", () => {
  assert.deepEqual(studyBadge(study), { tone: "bad", text: "not verified" });
  assert.equal(studyBadge({ ...study, verified: true }).text, "verified: mesh independent");
});

test("checks are counted per level, and one without a verdict counts as failed", () => {
  const levels = checkLevels(study);
  assert.deepEqual(levels.map((l) => [l.level, l.passed, l.total]), [["Solid", 1, 1], ["Mesh independence", 0, 2]]);
});

test("names lose their unit, and bounds read as text", () => {
  assert.deepEqual(quantityLabel("max_von_mises_MPa"), { label: "Max von mises", unit: "MPa" });
  assert.deepEqual(quantityLabel("bandwidth[Hz]"), { label: "Bandwidth", unit: "Hz" });
  assert.deepEqual(quantityLabel("surface_area_m2"), { label: "Surface area", unit: "m²" });
  assert.equal(requirementText({ name: "gain", minimum: 20, maximum: 22, unit: "dB" }), "at least 20, at most 22 dB");
});

test("damaged data gives no card, and only an embedded PNG is shown", () => {
  assert.deepEqual(solverStudies(null), []);
  assert.deepEqual(solverStudies([{ run_id: 1 }, null, "x"]), []);
  assert.equal(solverStudies([study]).length, 1);
  assert.equal(pictureSrc({ ...study, picture: "data:image/png;base64,AAAA" }), "data:image/png;base64,AAAA");
  assert.equal(pictureSrc({ ...study, picture: "https://example.org/x.png" }), null);
  assert.ok(FEATURE_ARTIFACT_KEYS.includes("continuum"));
});
