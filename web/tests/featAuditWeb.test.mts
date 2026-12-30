// What the audit of 1.6.7 found in the web app: loading storms, and answers that looked better checked than they were.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { verificationState } from "../src/lib/verificationState.ts";

const source = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
const checks = [{ name: "energy", passed: true }];
const claim = (status: string) => ({ claim_id: "1", claim_text: "x", claim_type: "computational", status });

test("passed execution checks do not hide a claim that failed", () => {
  for (const status of ["contradicted", "unsupported", "not_checked"]) {
    const state = verificationState({ passed: true, numerical_execution_checks: checks, claims: [claim(status)], defects: [] } as never);
    assert.equal(state.kind, "problems", status);
  }
  const fine = verificationState({ passed: true, numerical_execution_checks: checks, claims: [claim("supported")], defects: [] } as never);
  assert.equal(fine.kind, "checked");
});

test("the header helper keeps its identity between renders", () => {
  assert.match(source("hooks/useBackendConnection.ts"), /const authHeaders = useCallback\(/);
});

test("nothing is loaded before the address and the token are known", () => {
  const page = source("app/page.tsx");
  assert.match(page, /useProjects\(backendUrl, authHeaders, credentialsLoaded && Boolean\(backendUrl\)\)/);
  assert.match(page, /ready=\{credentialsLoaded && Boolean\(backendUrl\)\}/);
  assert.match(source("hooks/useMemoryVault.ts"), /if \(!credentialsLoaded \|\| !backendUrl\) return;[^\n]*\n\s*fetchMemoryVault\(\);/);
});

test("the short view shows the check of an answer without steps, and says when it is partial", () => {
  assert.match(source("components/chat/ChatMessage.tsx"), /hasThoughts \|\| Boolean\(msg\.verification_report\) \|\| msg\.task_status\?\.task_status === "partial"/);
  assert.match(source("components/VerificationNotice.tsx"), /Part of the question was not completed\. /);
});

test("a sentence with a bare command in it is not turned into a formula", async () => {
  const { normalizeDisplayMath } = await import("../src/lib/markdownNormalize.ts");
  assert.ok(!normalizeDisplayMath("The ratio \\frac{a}{b} is small.").includes("$$"));
  assert.ok(normalizeDisplayMath("v = \\frac{d}{t}").includes("$$"));
});

test("no number of tasks is made up", () => {
  assert.doesNotMatch(source("components/artifacts/ScientificExecutionArtifact.tsx"), /tasks_executed \?\?/);
});
