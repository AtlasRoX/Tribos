// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
import { test } from "node:test";
import assert from "node:assert/strict";
import { damagedFileAlerts } from "../src/lib/healthNotices.ts";

test("a damaged file is told once, with the name it is kept under", () => {
  const health = { status: "degraded", damaged_files: [{ what: "projects", file: "projects.db", kept_as: "projects.db.damaged-1" }] };
  const [alert, ...more] = damagedFileAlerts(health);
  assert.equal(more.length, 0);
  assert.equal(alert.tone, "error"); // stays until it is closed
  assert.match(alert.title, /your projects was damaged/);
  assert.match(alert.detail ?? "", /kept it as projects\.db\.damaged-1/);
  assert.deepEqual(damagedFileAlerts(health), []); // health is read again after a key was changed
});

test("an older server and a healthy one say nothing", () => {
  assert.deepEqual(damagedFileAlerts(null), []);
  assert.deepEqual(damagedFileAlerts({ status: "healthy" }), []);
});
