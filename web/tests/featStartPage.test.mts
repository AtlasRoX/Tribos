import { test } from "node:test";
import assert from "node:assert/strict";
import { COURANT, amplitude, createString, holdString, stepString, tapString } from "../src/lib/stringWave.ts";

const N = 201;

test("a string released in its fundamental mode follows the exact standing wave", () => {
  const s = createString(N);
  const k = Math.PI / (N - 1);
  // The scheme's own dispersion relation: sin(w/2) = C sin(k/2) (w per step).
  const w = 2 * Math.asin(COURANT * Math.sin(k / 2));
  for (let i = 0; i < N; i++) {
    s.u[i] = Math.sin(k * i);
    s.prev[i] = Math.sin(k * i) * Math.cos(w);
  }
  for (let n = 1; n <= 1000; n++) {
    stepString(s, 0);
    if (n % 100 === 0) {
      for (let i = 0; i < N; i += 20) assert.ok(Math.abs(s.u[i] - Math.sin(k * i) * Math.cos(w * n)) < 1e-9, `step ${n}, node ${i}`);
    }
  }
  // That frequency is the physical one, c*pi/L, to within the scheme's small dispersion.
  assert.ok(Math.abs(w / (COURANT * k) - 1) < 1e-5);
});

test("the ends stay fixed and a damped string comes to rest", () => {
  const s = createString(N);
  holdString(s, 0.28, -40);
  tapString(s, 0.6, 5, 9);
  for (let n = 0; n < 4000; n++) {
    stepString(s, 0.0032);
    assert.equal(Math.abs(s.u[0]), 0);
    assert.equal(Math.abs(s.u[N - 1]), 0);
  }
  assert.ok(amplitude(s) < 0.15, String(amplitude(s)));
});

test("a plucked string never swings past where it was pulled", () => {
  const s = createString(N);
  holdString(s, 0.3, 50);
  let max = 0;
  for (let n = 0; n < 2000; n++) {
    stepString(s, 0);
    for (const y of s.u) max = Math.max(max, Math.abs(y));
  }
  assert.ok(max < 52, String(max));
});

test("a chat that was never named takes the title of its first question", async () => {
  const store = new Map<string, string>();
  const storage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
    key: (i: number) => [...store.keys()][i] ?? null,
    get length() { return store.size; },
  };
  Object.assign(globalThis, { window: { localStorage: storage, sessionStorage: storage }, localStorage: storage, sessionStorage: storage });
  const { localStorageService } = await import("../src/services/localStorageService.ts");
  const chat = localStorageService.createNewThread();
  assert.equal(chat.title, "New chat");
  const message = { id: "1", sender: "user", content: "q", timestamp: "" };
  const three = [message, { ...message, id: "2", sender: "assistant" }, { ...message, id: "3" }];
  localStorageService.saveMessages(chat.id, three as never, "Heat in a rod");
  assert.equal(localStorageService.getInvestigations().find((i) => i.id === chat.id)?.title, "Heat in a rod");
});
