// Builds the Tribos homepage and changelog into website/dist.
//
//   node website/build.mjs
//
// Uses the Tailwind CSS v4 compiler and KaTeX already installed for the web app (web/node_modules): no extra install.
// Pages are assembled from website/src (partials, {{placeholders}}), maths in <tex>...</tex> is rendered to KaTeX HTML
// at build time, the changelog comes from CHANGELOG.md plus website/src/unreleased.md, and the CSS is compiled from
// the classes the built pages use, then minified.

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const src = path.join(here, "src");
const dist = path.join(here, "dist");
const webRequire = createRequire(path.join(root, "web", "package.json"));

const { compile } = webRequire("tailwindcss");
const { Scanner } = webRequire("@tailwindcss/oxide");
const lightningcss = webRequire("lightningcss");
const katex = webRequire("katex");

const REPO = "https://github.com/AtlasRoX/Tribos";

// ---------------------------------------------------------------------------------------------------------------
// Changelog
// ---------------------------------------------------------------------------------------------------------------

/** Releases from python-semantic-release's CHANGELOG.md format: ## vX (date) / ### Section / - **scope**: text. */
function parseChangelog(text) {
  const releases = [];
  let release = null;
  let section = null;
  let item = null;
  const flush = () => {
    if (item && section) section.items.push(finishItem(item));
    item = null;
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trimEnd();
    const h2 = line.match(/^##\s+(.+?)\s*$/);
    const h3 = line.match(/^###\s+(.+?)\s*$/);
    if (h2) {
      flush();
      const m = h2[1].match(/^v?(\d+\.\d+\.\d+)\s*\((\d{4}-\d{2}-\d{2})\)/);
      release = m ? { version: m[1], date: m[2], sections: [], note: "" } : { version: null, label: h2[1], date: null, sections: [], note: "" };
      releases.push(release);
      section = null;
      continue;
    }
    if (!release) continue;
    if (h3) {
      flush();
      section = { title: h3[1], items: [] };
      release.sections.push(section);
      continue;
    }
    const bullet = line.match(/^-\s+(.*)$/);
    if (bullet) {
      flush();
      if (!section) {
        // "- Initial Release" directly under a version.
        release.note = bullet[1];
        continue;
      }
      item = bullet[1];
      continue;
    }
    if (item !== null && line.trim()) {
      item += " " + line.trim();
    } else if (!line.trim()) {
      flush();
    }
  }
  flush();
  return releases;
}

function finishItem(text) {
  const hash = (text.match(/\(\[`([0-9a-f]{7,40})`\]\([^)]*\)\)/) || [])[1] || null;
  const clean = text.replace(/\s*\(\[`[0-9a-f]{7,40}`\]\([^)]*\)\)\s*/, " ").trim();
  const m = clean.match(/^\*\*([^*]+)\*\*:\s*(.*)$/);
  return { scope: m ? m[1] : null, text: m ? m[2] : clean, hash };
}

const escapeHtml = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** Inline markdown: `code`, **bold**, and quotes, on escaped text. */
function inline(s) {
  return escapeHtml(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

// The site names no model or model vendor: older changelog lines that did are shown without it.
const REDACT = [
  [/,?\s*and Meta Muse Spark overview/gi, ""],
  [/\bMeta Muse Spark\b/gi, "the model"],
  [/\bMuse Spark\b/gi, "the model"],
  [/\bRDKit\b/g, "a cheminformatics toolkit"],
  [/\bLangchain 1\.x with the openai SDK 2\.x, filelock 4\.x\b/gi,
    "The language-model client libraries and file locking move to releases without known advisories"],
  [/\bEslint 10, as in the public repository\b/gi, "The web app's linter moves to its current major version"],
  [/\bCoolProp\b/g, "reference equations of state"],
];
const redact = (s) => REDACT.reduce((acc, [re, to]) => acc.replace(re, to), s);

const anchor = (r) => (r.version ? "v" + r.version.replace(/\./g, "-") : "unreleased");
const title = (r) => (r.version ? "v" + r.version : r.label || "Unreleased");

function formatDate(iso) {
  if (!iso) return "Next release";
  const d = new Date(iso + "T00:00:00Z");
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}

const badgeFor = (r, latestVersion) =>
  !r.version ? '<span class="chip chip-care">in progress</span>' : r.version === latestVersion ? '<span class="chip chip-ok">latest</span>' : "";

function renderRelease(r, latestVersion) {
  const sections = r.sections
    .filter((s) => s.items.length)
    .map((s) => {
      const items = s.items
        .map((it) => `<li class="log-item leading-relaxed">${it.scope ? `<span class="mr-2 font-medium text-path">${escapeHtml(it.scope)}</span>` : ""}${inline(redact(it.text))}</li>`)
        .join("\n");
      return `<div class="mt-6 max-w-3xl"><h3 class="text-lg font-medium">${escapeHtml(s.title)}</h3><ul class="mt-2 space-y-2">${items}</ul></div>`;
    })
    .join("\n");
  const note = r.note ? `<p class="mt-4">${inline(redact(r.note))}</p>` : "";
  const empty = !sections && !note ? '<p class="mt-4 text-muted">Nothing that a user would see.</p>' : "";
  return `      <li id="${anchor(r)}" class="relative scroll-mt-24 pb-16 pl-8 sm:pl-14">
        <span class="absolute top-2 -left-[17px] size-7 rounded-full border-[6px] border-white ${r.version === latestVersion ? "bg-checked" : "bg-night"}"></span>
        <div class="flex flex-wrap items-baseline gap-x-5 gap-y-2">
          <h2 class="text-4xl font-bold tracking-tight">${escapeHtml(title(r))}</h2>
          <time class="text-muted" ${r.date ? `datetime="${r.date}"` : ""}>${formatDate(r.date)}</time>
          ${badgeFor(r, latestVersion)}
        </div>
        ${note}${sections}${empty}
      </li>`;
}

function renderTeaser(releases, latestVersion) {
  return releases
    .slice(0, 3)
    .map((r) => {
      const items = r.sections.flatMap((s) => s.items);
      const top = items.slice(0, 3).map((it) => `<li>${inline(redact(it.text))}</li>`).join("");
      const more = items.length > 3 ? `<p class="mt-3 text-muted">and ${items.length - 3} more</p>` : "";
      const body = top ? `<ul class="mt-4 space-y-3 leading-snug">${top}</ul>${more}` : `<p class="mt-4">${inline(redact(r.note || "Maintenance release."))}</p>`;
      return `      <article class="border-t-[6px] border-[#235580] pt-5">
        <h3 class="flex items-center gap-3 text-3xl font-bold tracking-tight"><a class="hover:underline" href="changelog.html#${anchor(r)}">${escapeHtml(title(r))}</a> <span class="text-base font-normal tracking-normal">${badgeFor(r, latestVersion)}</span></h3>
        <time class="mt-1 block text-muted" ${r.date ? `datetime="${r.date}"` : ""}>${formatDate(r.date)}</time>
        ${body}
      </article>`;
    })
    .join("\n");
}

// ---------------------------------------------------------------------------------------------------------------
// Real answers, and the status of an answer
// ---------------------------------------------------------------------------------------------------------------

// Pictures from docs/assets/readme, with the sizes of the wide and the narrow file. The texts agree with README.md.
const ANSWERS = [
  ["lorenz", 1352, "Simulate the Lorenz system. Are its fixed points stable?", "The fixed points and their stability in formulas, and the attractor in three dimensions, coloured by speed"],
  ["stress", 1733, "A plate with a hole is pulled. Where is the largest stress?", "The Kirsch formulas, and a map of the von Mises stress with its largest value, 300 MPa, at the top and bottom of the hole"],
  ["orbital", 2022, "Give the hydrogen wave function for n = 4, l = 2, m = 0.", "The wave function derived in formulas, and its probability density as a heat map with bright inner and faint outer lobes"],
  ["flow", 1696, "How does air flow round a spinning cylinder?", "The velocity field in formulas, and a map of the speed with streamlines and the two stagnation points"],
  ["orbit", 1466, "Find a closed orbit between Earth and Moon.", "The equations of motion, and the closed orbit of a spacecraft with its loops"],
  ["reading", 776, "Solve the problem in this photo.", "The picture of a problem about heat in a rod, and beside it the text read from it, with every formula set in type"],
];
const answerTabs = ANSWERS.map(([id, , q], i) =>
  `        <button type="button" class="choice" role="tab" id="ans-${id}" aria-controls="ansp-${id}" aria-selected="${i === 0}"${i ? ' tabindex="-1"' : ""}>${q}</button>`).join("\n");
const answerPanels = ANSWERS.map(([id, hp, , alt], i) =>
  `        <div role="tabpanel" id="ansp-${id}" aria-labelledby="ans-${id}"${i ? " hidden" : ""}><div class="plate"><picture><source media="(max-width: 600px)" srcset="assets/shot-${id}-phone.webp" width="1216" height="${hp}"><img src="assets/answer-${id}.webp" width="2400" height="1200"${i ? ' loading="lazy"' : ""} class="block h-auto w-full" alt="${alt}"></picture></div></div>`).join("\n");

const STATES = [
  ["verified", "Verified", "Every material claim was checked and supported."],
  ["checked", "Checked", "What could be checked holds. The rest could not be checked."],
  ["failed", "Failed", "A check failed, and the answer says so."],
  ["not-evaluated", "Not evaluated", "Nothing could be checked. This never counts as a pass."],
];
const states = STATES.map(([id, name, text]) =>
  `        <div><dt class="flex items-center gap-3 text-xl font-medium text-white"><img src="assets/state-${id}-dark.svg" width="64" height="32" alt="">${name}</dt><dd class="mt-1">${text}</dd></div>`).join("\n");

// ---------------------------------------------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------------------------------------------

// Amber and blue stay apart for colour-blind readers, and both stand out from the sheet.
const BASE_COLOUR = "#f0b45b";
const TRIBOS_COLOUR = "#6fb4ec";
const SURFACE = "#101e2a";
const AXIS_MIN = 80;

const pct = (k, n) => (100 * k) / n;
const fmt = (v) => (Math.abs(v - Math.round(v)) < 0.05 ? `${Math.round(v)}%` : `${v.toFixed(1)}%`);
const axis = (v) => Math.max(0, Math.min(100, ((v - AXIS_MIN) / (100 - AXIS_MIN)) * 100));

function benchmarkRow(name, what, n, base, tribos, total = false) {
  const b = pct(base, n);
  const t = pct(tribos, n);
  // The difference of the values as shown (97.5% - 94.5% reads +3.0, not the unrounded +2.9).
  const delta = Math.round(t * 10) / 10 - Math.round(b * 10) / 10;
  const deltaHtml = Math.abs(delta) >= 0.05
    ? `<span class="ml-1.5 text-sm ${delta > 0 ? "text-checked" : "text-wrong"}">${delta > 0 ? "+" : "−"}${Math.abs(delta).toFixed(1)}</span>`
    : "";
  const [lo, hi] = [Math.min(axis(b), axis(t)), Math.max(axis(b), axis(t))];
  const label = `${name}: same model alone ${fmt(b)} (${base} of ${n}), Tribos ${fmt(t)} (${tribos} of ${n})`;
  const grid = [25, 50, 75].map((x) => `<span class="absolute inset-y-0 w-px bg-rule" style="left:${x}%"></span>`).join("");
  const ring = `box-shadow:0 0 0 2px ${SURFACE}`;
  const dot = (v, colour, who, k) =>
    `<span class="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full" style="left:${axis(v)}%;background:${colour};${ring}" title="${who}: ${fmt(v)} (${k} of ${n})"></span>`;
  // A tie is one split dot, so neither system's mark hides under the other's.
  const dots = base === tribos
    ? `<span class="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full" style="left:${axis(t)}%;background:linear-gradient(90deg, ${BASE_COLOUR} 50%, ${TRIBOS_COLOUR} 50%);${ring}" title="Both: ${fmt(t)} (${tribos} of ${n})"></span>`
    : dot(b, BASE_COLOUR, "Same model, alone", base) + dot(t, TRIBOS_COLOUR, "Tribos", tribos);
  return `          <tr class="${total ? "bg-field text-white" : ""}">
            <th scope="row" class="px-5 py-4 font-normal sm:px-6"><span class="block ${total ? "font-bold" : "font-medium"} text-white">${escapeHtml(name)}</span><span class="block text-sm text-muted">${escapeHtml(what)}</span></th>
            <td class="hidden px-3 py-4 text-right text-muted sm:table-cell">${n}</td>
            <td class="px-3 py-4 text-right tabular-nums">${fmt(b)}</td>
            <td class="py-4 pr-5 pl-3 text-right tabular-nums whitespace-nowrap sm:pr-3 ${total ? "font-bold" : "font-medium"}">${fmt(t)}${deltaHtml}</td>
            <td class="hidden py-4 pr-8 pl-8 md:table-cell">
              <span class="relative block h-6" role="img" aria-label="${escapeHtml(label)}">${grid}
                <span class="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full bg-muted" style="left:${lo}%;width:${hi - lo}%"></span>
                ${dots}
              </span>
            </td>
          </tr>`;
}

function renderBenchmarks(data, page) {
  const rows = data.suites.map((s) => benchmarkRow(s.name, s.what, s.n, s.base, s.tribos));
  const n = data.suites.reduce((a, s) => a + s.n, 0);
  const base = data.suites.reduce((a, s) => a + s.base, 0);
  const tribos = data.suites.reduce((a, s) => a + s.tribos, 0);
  rows.push(benchmarkRow("All five", "paired, same problems for both", n, base, tribos, true));
  // The summary tiles are written in index.html: they must agree with the data.
  for (const expected of [`${tribos} of ${n}`, `${base} of ${n}`, fmt(pct(tribos, n)), fmt(pct(base, n)), `p = ${data.mcnemar_p}`]) {
    if (!page.includes(expected)) throw new Error(`benchmark tiles disagree with benchmarks.json: "${expected}" not on the page`);
  }
  return rows.join("\n");
}

// ---------------------------------------------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------------------------------------------

function renderTex(html) {
  return html.replace(/<tex>([\s\S]*?)<\/tex>/g, (_, tex) =>
    katex.renderToString(tex.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">"), {
      throwOnError: true,
      output: "html",
    }),
  );
}

function fill(template, vars, partials) {
  let out = template.replace(/\{\{>\s*([\w-]+)\s*\}\}/g, (_, name) => {
    if (!(name in partials)) throw new Error(`unknown partial ${name}`);
    return partials[name];
  });
  out = out.replace(/\{\{\s*([\w-]+)\s*\}\}/g, (m, name) => {
    if (!(name in vars)) throw new Error(`unknown placeholder ${m}`);
    return vars[name];
  });
  return out;
}

function copyDir(from, to, filter = () => true) {
  fs.mkdirSync(to, { recursive: true });
  for (const entry of fs.readdirSync(from, { withFileTypes: true })) {
    const a = path.join(from, entry.name);
    const b = path.join(to, entry.name);
    if (entry.isDirectory()) copyDir(a, b, filter);
    else if (filter(entry.name)) fs.copyFileSync(a, b);
  }
}

async function buildCss(pages) {
  const input = fs.readFileSync(path.join(src, "styles.css"), "utf8");
  const tailwindDir = path.dirname(webRequire.resolve("tailwindcss/package.json"));
  const compiler = await compile(input, {
    base: src,
    // "tailwindcss" is the package's index.css; its own imports ("./theme.css") resolve next to it.
    loadStylesheet: async (id, base) => {
      const file = id === "tailwindcss" ? path.join(tailwindDir, "index.css") : path.resolve(base, id);
      return { path: file, base: path.dirname(file), content: fs.readFileSync(file, "utf8") };
    },
  });
  const scanner = new Scanner({
    sources: [
      { base: dist, pattern: "*.html", negated: false },
      { base: path.join(dist, "assets"), pattern: "site.js", negated: false },
    ],
  });
  const candidates = scanner.scan();
  let css = compiler.build(candidates);
  // Masks fetched from a file:// page are blocked, so the logo masks travel inside the CSS.
  for (const name of ["mark.png", "wordmark.png"]) {
    const data = fs.readFileSync(path.join(src, "assets", name)).toString("base64");
    css = css.split(`url("${name}")`).join(`url("data:image/png;base64,${data}")`);
  }
  const { code } = lightningcss.transform({
    filename: "site.css",
    code: Buffer.from(css),
    minify: true,
    targets: { chrome: 111 << 16, firefox: 128 << 16, safari: (16 << 16) | (4 << 8) },
  });
  fs.writeFileSync(path.join(dist, "assets", "site.css"), code);
  return { candidates: candidates.length, bytes: code.length, pages };
}

async function main() {
  fs.rmSync(dist, { recursive: true, force: true });
  fs.mkdirSync(path.join(dist, "assets"), { recursive: true });

  const releases = [
    ...parseChangelog(fs.readFileSync(path.join(src, "unreleased.md"), "utf8")),
    ...parseChangelog(fs.readFileSync(path.join(root, "CHANGELOG.md"), "utf8")),
  ].filter((r) => r.version || r.sections.some((s) => s.items.length));
  const latest = releases.find((r) => r.version);
  const version = latest ? latest.version : "0.0.0";

  const partials = Object.fromEntries(
    fs.readdirSync(path.join(src, "partials")).map((f) => [path.basename(f, ".html"), fs.readFileSync(path.join(src, "partials", f), "utf8")]),
  );
  const common = { version };
  const pages = [
    {
      file: "index.html",
      vars: {
        ...common,
        theme_color: "#6d95ab",
        title: "Tribos: answers that say how they were checked",
        description: "Tribos is a research partner for engineering, physics and mathematics. It calculates with real tools, then says which claims were checked, and how.",
        answer_tabs: answerTabs,
        answer_panels: answerPanels,
        states,
        changelog_teaser: renderTeaser(releases, version),
        benchmark_rows: renderBenchmarks(
          JSON.parse(fs.readFileSync(path.join(src, "benchmarks.json"), "utf8")),
          fs.readFileSync(path.join(src, "index.html"), "utf8"),
        ),
      },
    },
    {
      file: "changelog.html",
      vars: {
        ...common,
        theme_color: "#0a131b",
        title: "Changelog of Tribos",
        description: "What changed in Tribos, release by release.",
        changelog: releases.map((r) => renderRelease(r, version)).join("\n"),
        version_links: releases
          .map((r) => `        <a href="#${anchor(r)}" class="link hover:text-white">${escapeHtml(title(r))}</a>`)
          .join("\n"),
      },
    },
  ];
  for (const page of pages) {
    // Partials are filled with the page's own variables (the title in <head>, the version in the footer).
    const filledPartials = Object.fromEntries(Object.entries(partials).map(([k, v]) => [k, fill(v, page.vars, {})]));
    const html = renderTex(fill(fs.readFileSync(path.join(src, page.file), "utf8"), page.vars, filledPartials));
    fs.writeFileSync(path.join(dist, page.file), html);
  }

  copyDir(path.join(src, "assets"), path.join(dist, "assets"), (name) => !["mark.png", "wordmark.png"].includes(name));
  for (const f of ["site.js", "world.js"]) fs.copyFileSync(path.join(src, f), path.join(dist, "assets", f));
  // Pictures that the README shows too have one place: docs/assets.
  const pictures = path.join(root, "docs", "assets");
  const shots = [...ANSWERS.flatMap(([id]) => [`shot-${id}-phone.webp`]), "shot-project.webp", "shot-findings.webp"];
  for (const f of shots) fs.copyFileSync(path.join(pictures, "readme", f), path.join(dist, "assets", f));
  fs.writeFileSync(path.join(dist, "assets", "contours.svg"), fs.readFileSync(path.join(pictures, "brand", "contours.svg"), "utf8").replaceAll("currentColor", "#142431"));
  for (const f of STATES.map(([id]) => `state-${id}-dark.svg`)) fs.copyFileSync(path.join(pictures, "brand", f), path.join(dist, "assets", f));
  const katexDist = path.dirname(webRequire.resolve("katex/dist/katex.min.css"));
  fs.mkdirSync(path.join(dist, "assets", "katex", "fonts"), { recursive: true });
  fs.copyFileSync(path.join(katexDist, "katex.min.css"), path.join(dist, "assets", "katex", "katex.min.css"));
  copyDir(path.join(katexDist, "fonts"), path.join(dist, "assets", "katex", "fonts"), (n) => n.endsWith(".woff2"));

  const css = await buildCss(pages.map((p) => p.file));
  console.log(`built ${pages.length} pages, ${releases.length} changelog entries, ${css.candidates} class candidates, site.css ${(css.bytes / 1024).toFixed(1)} KB -> ${path.relative(root, dist)}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
