import assert from "node:assert/strict";
import { test } from "node:test";
import { activeModel, isUsable, keyFor, modelAfterSetup, modelGroups, modelLabel, offeredId } from "../src/lib/models.ts";
import { addProvider, checkKey, chooseModels, loadModels, removeProvider } from "../src/services/providerService.ts";
import { ApiError } from "../src/services/apiClient.ts";

const MODELS = [
  { id: "gpt-x", name: "GPT X", provider: "openai", provider_name: "OpenAI", available: true },
  { id: "claude-x", name: "Claude X", provider: "anthropic", provider_name: "Anthropic (Claude)", available: false },
  { id: "lab:m1", name: "m1", provider: "lab", provider_name: "My lab", available: false },
];

test("a key typed on the page goes only with a model of its own provider", () => {
  const keys = { anthropic: "sk-ant" };
  assert.equal(keyFor(MODELS, "claude-x", keys), "sk-ant");
  assert.equal(keyFor(MODELS, "gpt-x", keys), undefined);
  assert.equal(keyFor(MODELS, "lab:m1", keys), undefined);
  assert.equal(keyFor(MODELS, "unknown", keys), undefined);
});

test("the model menu shows usable models by provider, and the one in use", () => {
  const ids = (keys: Record<string, string>, current: string) => modelGroups(MODELS, keys, current).map((g) => [g.label, g.models.map((m) => m.id)]);
  assert.deepEqual(ids({}, "gpt-x"), [["OpenAI", ["gpt-x"]]]);
  assert.deepEqual(ids({ anthropic: "k" }, "gpt-x"), [["OpenAI", ["gpt-x"]], ["Anthropic (Claude)", ["claude-x"]]]);
  assert.deepEqual(ids({}, "lab:m1"), [["OpenAI", ["gpt-x"]], ["My lab", ["lab:m1"]]]);
  assert.equal(isUsable({ id: "old-server-model" }, {}), true);
});

test("setting up a provider changes the model only when the one in use does not work", () => {
  assert.equal(modelAfterSetup(MODELS, { anthropic: "k" }, "gpt-x", "anthropic"), "gpt-x");
  assert.equal(modelAfterSetup(MODELS, { anthropic: "k" }, "lab:m1", "anthropic"), "claude-x");
  assert.equal(modelAfterSetup(MODELS, {}, "lab:m1", "no-models-yet"), "lab:m1");
  assert.equal(modelAfterSetup(MODELS, {}, "gone:m2", "gone"), "");
  // Nothing chosen yet: the provider just set up is used, although another one happens to have a key.
  assert.equal(modelAfterSetup(MODELS, { anthropic: "k" }, "", "anthropic"), "claude-x");
  assert.equal(modelAfterSetup(MODELS, {}, "", "anthropic"), "");
  assert.equal(activeModel("", "gpt-x"), "gpt-x");
});

test("a model is named by the last part of its id, and found again under the id the server offers", () => {
  assert.equal(modelLabel({ id: "nvidia/nemotron-3.5", name: "nvidia/nemotron-3.5" }), "nemotron-3.5");
  assert.equal(modelLabel({ id: "claude-x", name: "Claude X" }), "Claude X");
  assert.equal(offeredId(MODELS, "lab", "m1"), "lab:m1");
  assert.equal(offeredId(MODELS, "openai", "gpt-x"), "gpt-x");
  assert.equal(offeredId(MODELS, "openai", "m1"), undefined);
});

test("provider requests carry the token, and a failed check gives the server's reason", async (t) => {
  const calls: [string, RequestInit][] = [];
  let answer = () => new Response(JSON.stringify({ models: [{ id: "a", name: "A" }] }));
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    calls.push([url, init]);
    return answer();
  });
  const auth = (extra: Record<string, string> = {}) => ({ ...extra, Authorization: "Bearer t" });
  await addProvider("http://x", auth, { name: "Lab", base_url: "https://a.example/v1", models: [], needs_key: true });
  await chooseModels("http://x", auth, "lab", ["m1"]);
  await removeProvider("http://x", auth, "lab");
  assert.deepEqual(await loadModels("http://x", auth, "openai", "sk-1"), [{ id: "a", name: "A" }]);
  assert.deepEqual(calls.map(([url, init]) => [init.method, url]), [
    ["POST", "http://x/api/providers"], ["PATCH", "http://x/api/providers/lab"], ["DELETE", "http://x/api/providers/lab"],
    ["POST", "http://x/api/providers/openai/models"],
  ]);
  assert.ok(calls.every(([, init]) => (init.headers as Record<string, string>).Authorization === "Bearer t"));
  assert.deepEqual(JSON.parse(String(calls[3][1].body)), { api_key: "sk-1" });
  answer = () => new Response(JSON.stringify({ detail: "OpenAI does not accept this key." }), { status: 422 });
  await assert.rejects(loadModels("http://x", auth, "openai"), (e: unknown) => e instanceof ApiError && e.detail === "OpenAI does not accept this key.");
  await checkKey("http://x", auth, "openai", "sk-1"); // no list, but no refusal either: the key may be good
  answer = () => new Response(JSON.stringify({ detail: "OpenAI does not accept this key." }), { status: 400 });
  await assert.rejects(checkKey("http://x", auth, "openai", "sk-1"), /OpenAI does not accept this key/);
});
