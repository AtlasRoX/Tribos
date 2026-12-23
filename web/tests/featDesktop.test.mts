import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { DESKTOP_HISTORY_KEY, desktopBackend, isDesktop, setDesktopKey, windowAction, windowIsMaximized } from "../src/lib/desktop.ts";
import { ApiError, apiFetch } from "../src/services/apiClient.ts";
import { storageScope } from "../src/services/localStorageService.ts";

const g = globalThis as unknown as { window?: unknown };

function shell(invoke: (command: string, args?: unknown) => Promise<unknown>) {
  g.window = { __TAURI__: { core: { invoke } } };
}

afterEach(() => {
  delete g.window;
});

test("a browser is not the desktop app, and desktop calls are refused there", async () => {
  assert.equal(isDesktop(), false);
  g.window = {};
  assert.equal(isDesktop(), false);
  await assert.rejects(desktopBackend(), /desktop app/);
});

test("the shell's commands are called by name with their arguments", async () => {
  const calls: unknown[] = [];
  shell(async (command, args) => {
    calls.push([command, args]);
    return { url: "http://127.0.0.1:5123", token: "t" };
  });
  assert.equal(isDesktop(), true);
  assert.deepEqual(await desktopBackend(), { url: "http://127.0.0.1:5123", token: "t" });
  await setDesktopKey("META_API_KEY", "k");
  assert.deepEqual(calls, [["backend_info", undefined], ["set_key", { name: "META_API_KEY", value: "k" }]]);
});

test("a failed command rejects with an Error that carries the shell's text", async () => {
  shell(() => Promise.reject("The Tribos engine stopped."));
  await assert.rejects(desktopBackend(), (err: unknown) => err instanceof Error && err.message === "The Tribos engine stopped.");
});

test("nothing is sent before the engine's address is known", async (t) => {
  const fetchMock = t.mock.method(globalThis, "fetch", async () => new Response("{}"));
  await assert.rejects(apiFetch("/api/projects"), (err: unknown) => err instanceof ApiError && err.status === 0);
  assert.equal(fetchMock.mock.callCount(), 0);
  await apiFetch("http://127.0.0.1:5123/api/projects");
  assert.equal(fetchMock.mock.callCount(), 1);
});

test("desktop history is filed independently of the port and token, which change on every launch", () => {
  assert.notEqual(storageScope("http://127.0.0.1:5123", "a"), storageScope("http://127.0.0.1:6001", "b"));
  assert.notEqual(storageScope(DESKTOP_HISTORY_KEY, ""), storageScope("http://127.0.0.1:8000", ""));
});

test("the window's own buttons use Tauri's window commands", async () => {
  const calls: string[] = [];
  shell(async (command) => {
    calls.push(command);
    return true;
  });
  await windowAction("minimize");
  await windowAction("toggle_maximize");
  await windowAction("close");
  assert.equal(await windowIsMaximized(), true);
  assert.deepEqual(calls, [
    "plugin:window|minimize", "plugin:window|toggle_maximize", "plugin:window|close", "plugin:window|is_maximized",
  ]);
});
