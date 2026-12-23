import { test } from "node:test";
import assert from "node:assert/strict";
import { groupJobs, jobState, jobTitle, timeWords } from "../src/lib/jobList.ts";

test("every job status has plain words, and an unknown one is still shown", () => {
  for (const s of ["queued", "running", "waiting_approval"]) assert.equal(jobState(s).active, true, s);
  for (const s of ["succeeded", "failed", "cancelled", "interrupted"]) assert.equal(jobState(s).active, false, s);
  assert.equal(jobState("waiting_approval").word, "Waiting for your approval");
  assert.deepEqual(["failed", "cancelled", "interrupted", "succeeded"].map((s) => jobState(s).resumable), [true, true, true, false]);
  assert.equal(jobState("on_hold").word, "On hold");
  assert.equal(jobState(undefined).word, "Unknown state");
});

test("a job is named by what the user typed, not by the text read from its images", () => {
  assert.equal(jobTitle({ job_id: "j1", request: { message: "[image] y'' = 0", display_message: "Solve\n this " } }), "Solve this");
  assert.equal(jobTitle({ job_id: "j1", request: { message: "Older server" } }), "Older server");
  assert.equal(jobTitle({ job_id: "j1" }), "j1");
});

test("jobs in progress are apart from the ended ones, newest first, whatever form the date has", () => {
  const { active, ended } = groupJobs([
    { job_id: "old", status: "succeeded", created: "2026-01-01T10:00:00Z" },
    { job_id: "run", status: "running", created: 1_767_000_000 },
    { job_id: "new", status: "failed", created_at: Date.parse("2026-03-01T10:00:00Z") },
  ]);
  assert.deepEqual(active.map((j) => j.job_id), ["run"]);
  assert.deepEqual(ended.map((j) => j.job_id), ["new", "old"]);
});

test("a time says today, yesterday or the date, and the year only when it is another one", () => {
  const now = new Date(2026, 11, 23, 0, 5);
  const at = (...a: [number, number, number, number, number]) => timeWords(new Date(...a), now);
  assert.doesNotMatch(at(2026, 11, 23, 0, 1), /yesterday|2026|Dec/);
  assert.match(at(2026, 11, 22, 23, 59), /^yesterday /);
  assert.doesNotMatch(at(2026, 10, 2, 9, 0), /2026/);
  assert.match(at(2025, 10, 2, 9, 0), /2025/);
  assert.equal(timeWords(null, now), "");
});
