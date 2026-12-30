// Runs a React component without a browser: its hooks work, effects included, and what it returned can be searched and
// used (`tree.find(...).props.onClick()`). With `deep` false only the component itself runs, and the parts the page was
// split into (PAGE_PARTS), so the whole page can be tested by what it hands to its buttons and panels.
import { existsSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as React from "react";
import ts from "typescript";

const SRC = new URL("../src/", import.meta.url);
const PAGE_PARTS = new Set(["ChatMessage", "LiveAnswer"]);

// Node runs .ts files but not .tsx, "@/" paths or style sheets.
registerHooks({
  resolve(specifier, context, next) {
    const base = specifier.startsWith("@/") ? new URL(specifier.slice(2), SRC)
      : /^\.\.?\//.test(specifier) && context.parentURL?.startsWith(SRC.href) ? new URL(specifier, context.parentURL) : null;
    if (!base) return next(specifier, context);
    const file = ["", ".ts", ".tsx", "/index.ts", "/index.tsx"].map((end) => fileURLToPath(base) + end)
      .find((path) => /\.\w+$/.test(path) && existsSync(path));
    return file ? { url: pathToFileURL(file).href, shortCircuit: true } : next(specifier, context);
  },
  load(url, context, next) {
    if (url.endsWith(".css")) {
      return { format: "module", shortCircuit: true, source: "export default new Proxy({}, { get: (_, name) => String(name) });" };
    }
    if (!url.endsWith(".tsx")) return next(url, context);
    const { outputText } = ts.transpileModule(readFileSync(fileURLToPath(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", shortCircuit: true, source: outputText };
  },
});

type Hook = { value?: any; set?: any; deps?: unknown[]; cleanup?: any; effect?: any };
export type Found = { type: any; props: any; key: string | null };

const internals = (React as any).__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE;
const isElement = (x: any): boolean => x !== null && typeof x === "object" && "$$typeof" in x && "props" in x;

export class Tree {
  private hooks = new Map<string, Hook[]>();
  private seen = new Set<string>();
  private dirty = false;
  private closed = false;
  private element: any;
  private deep: boolean;
  output: any = null;

  constructor(element: any, deep = false) {
    this.element = element;
    this.deep = deep;
    this.render();
  }

  update(element: any): void {
    this.element = element;
    this.render();
  }

  private later(): void {
    if (this.dirty || this.closed) return;
    this.dirty = true;
    queueMicrotask(() => {
      if (this.dirty && !this.closed) this.render();
    });
  }

  private render(): void {
    this.dirty = false;
    this.seen.clear();
    this.output = this.expand(this.element, "root", true);
    for (const [path, list] of this.hooks) {
      if (this.seen.has(path)) continue;
      for (const h of list) h.cleanup?.();
      this.hooks.delete(path);
    }
    for (const list of [...this.hooks.values()]) for (const h of list) {
      if (!h.effect) continue;
      const run = h.effect;
      h.effect = undefined;
      h.cleanup?.();
      h.cleanup = run() || undefined;
    }
  }

  private expand(node: any, path: string, root = false): any {
    if (Array.isArray(node)) return node.map((n, i) => this.expand(n, `${path}/${n?.key ?? i}`));
    if (!isElement(node)) return node;
    if (typeof node.type === "function" && !node.type.prototype?.isReactComponent && (root || this.deep || PAGE_PARTS.has(node.type.name))) {
      const at = `${path}<${node.type.name}:${node.key ?? ""}>`;
      return this.expand(this.call(node.type, node.props, at), at);
    }
    if (node.props.children === undefined || typeof node.props.children === "function") return node;
    return { ...node, props: { ...node.props, children: this.expand(node.props.children, `${path}/${node.key ?? "c"}`) } };
  }

  private call(type: any, props: any, path: string): any {
    this.seen.add(path);
    const list = this.hooks.get(path) ?? [];
    this.hooks.set(path, list);
    let i = 0;
    const slot = (): Hook => (list[i++] ??= {});
    const same = (a?: unknown[], b?: unknown[]) => !!a && !!b && a.length === b.length && a.every((v, k) => Object.is(v, b[k]));
    const effect = (run: any, deps?: unknown[]) => {
      const h = slot();
      if (same(h.deps, deps)) return;
      h.deps = deps;
      h.effect = run;
    };
    const memo = (make: any, deps?: unknown[]) => {
      const h = slot();
      if (!same(h.deps, deps)) Object.assign(h, { value: make(), deps });
      return h.value;
    };
    const useState = (init: any) => {
      const h = slot();
      if (!h.set) {
        h.value = typeof init === "function" ? init() : init;
        h.set = (next: any) => {
          const value = typeof next === "function" ? next(h.value) : next;
          if (Object.is(value, h.value)) return;
          h.value = value;
          this.later();
        };
      }
      return [h.value, h.set];
    };
    const before = internals.H;
    internals.H = {
      useState,
      useReducer: (reduce: any, init: any) => {
        const [value, set] = useState(init);
        return [value, (action: any) => set((v: any) => reduce(v, action))];
      },
      useRef: (value: any) => (slot().value ??= { current: value }),
      useMemo: memo,
      useCallback: (fn: any, deps?: unknown[]) => memo(() => fn, deps),
      useEffect: effect,
      useLayoutEffect: effect,
      useInsertionEffect: effect,
      useImperativeHandle: () => void slot(),
      useContext: (context: any) => context._currentValue,
      useId: () => path,
      useDebugValue: () => {},
      useSyncExternalStore: (subscribe: any, read: any) => {
        effect(() => subscribe(() => this.later()), [subscribe]);
        return read();
      },
    };
    try {
      return type(props);
    } finally {
      internals.H = before;
    }
  }

  /** Every element of the output, also those handed over in props and those a child function returns. */
  *all(node: any = this.output, depth = 0): Generator<Found> {
    if (depth > 60 || node === null || typeof node !== "object") return;
    if (Array.isArray(node)) {
      for (const n of node) yield* this.all(n, depth + 1);
    } else if (isElement(node)) {
      yield node as Found;
      for (const [name, value] of Object.entries(node.props)) {
        if (name === "children" && typeof value === "function") yield* this.all((value as any)({ id: "field" }), depth + 1);
        else if (typeof value === "object") yield* this.all(value, depth + 1);
      }
    } else if (Object.getPrototypeOf(node) === Object.prototype && "content" in node) yield* this.all(node.content, depth + 1);
  }

  filter(match: (el: Found) => boolean): Found[] {
    return [...this.all()].filter(match);
  }

  find(match: (el: Found) => boolean): Found {
    const el = this.filter(match)[0];
    if (!el) throw new Error("no such element");
    return el;
  }

  named(name: string): Found[] {
    return this.filter((el) => el.type?.name === name);
  }

  text(node: any = this.output): string {
    if (Array.isArray(node)) return node.map((n) => this.text(n ?? null)).join("");
    if (isElement(node)) return this.text(node.props.children ?? null);
    return typeof node === "string" || typeof node === "number" ? String(node) : "";
  }

  unmount(): void {
    this.closed = true;
    for (const list of this.hooks.values()) for (const h of list) h.cleanup?.();
  }
}

export class MapStorage {
  map = new Map<string, string>();
  /** Characters it can hold, like a browser's quota. */
  room: number;
  constructor(room = Infinity) {
    this.room = room;
  }
  get length() { return this.map.size; }
  key(i: number) { return [...this.map.keys()][i] ?? null; }
  getItem(k: string) { return this.map.get(k) ?? null; }
  setItem(k: string, v: string) {
    let used = k.length + String(v).length;
    for (const [key, value] of this.map) if (key !== k) used += key.length + value.length;
    if (used > this.room) throw new Error("QuotaExceededError");
    this.map.set(k, String(v));
  }
  removeItem(k: string) { this.map.delete(k); }
}

export const settle = (ms = 30) => new Promise((resolve) => setTimeout(resolve, ms));

/** The few parts of a browser the page touches; returns a function that takes them away again. */
export function fakeBrowser(localStorage: MapStorage, sessionStorage: MapStorage, fetch: (url: string, init?: any) => Promise<Response>): () => void {
  const g = globalThis as any;
  const listen = { addEventListener: () => {}, removeEventListener: () => {} };
  const documentElement = {
    getAttribute: () => "dark", setAttribute: () => {}, removeAttribute: () => {}, classList: { add: () => {}, remove: () => {} }, style: {},
  };
  const location = { pathname: "/", search: "", hash: "", href: "http://localhost/", origin: "http://localhost" };
  const go = (_state: unknown, _title: string, path: string) => void (location.pathname = path);
  const window: any = {
    ...listen, localStorage, sessionStorage, location, history: { state: null, pushState: go, replaceState: go },
    setTimeout, clearTimeout, setInterval, clearInterval, dispatchEvent: () => true, innerWidth: 1400, innerHeight: 900,
    matchMedia: () => ({ matches: false, ...listen }), confirm: () => true,
  };
  const values: Record<string, unknown> = {
    window, localStorage, sessionStorage, fetch,
    document: { ...listen, documentElement, body: { style: {} }, hidden: false, querySelector: () => null, querySelectorAll: () => [] },
    CSS: { escape: (s: string) => s },
    requestAnimationFrame: (f: () => void) => setTimeout(f, 0),
    cancelAnimationFrame: (t: any) => clearTimeout(t),
  };
  const before = Object.keys(values).map((n) => [n, Object.getOwnPropertyDescriptor(g, n)] as const);
  for (const [n, value] of Object.entries(values)) Object.defineProperty(g, n, { value, configurable: true, writable: true });
  return () => {
    for (const [n, was] of before) if (was) Object.defineProperty(g, n, was);
      else delete g[n];
  };
}
