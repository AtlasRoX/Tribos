# Tribos homepage

The project's homepage (`index.html`) and changelog (`changelog.html`): static HTML, Tailwind CSS v4, KaTeX rendered at
build time, no runtime framework. It is separate from the app in [`web/`](../web/README.md) and never calls the backend.

## Build and view

You need Node.js 22, the version CI uses. From the repository root:

```sh
cd web && npm ci && cd ..   # once: the build uses the Tailwind compiler and KaTeX installed for the web app
node website/build.mjs      # writes website/dist/
```

Open `website/dist/index.html` directly, or serve the folder:

```sh
python -m http.server 8080 --directory website/dist
```

There is no watch mode and no separate test suite: run the build again after a change. The build stops on an unknown
partial or placeholder, a formula KaTeX cannot read, or benchmark figures that disagree with the page.

## Where things are

| Path | Contents |
| :--- | :--- |
| `build.mjs` | The whole build |
| `src/index.html`, `src/changelog.html` | The two pages |
| `src/partials/` | Shared parts (head, navigation, footer) and the larger sections of the homepage |
| `src/styles.css`, `src/site.js` | Styles, and the small script the pages load |
| `src/benchmarks.json` | The figures of the benchmark table |
| `src/unreleased.md` | Changes not yet released, in the format of `CHANGELOG.md` |
| `src/assets/` | Logo, icons and app screenshots |

## What the build does

- Fills each page in `src/` with the partials in `src/partials/` (`{{> nav}}`) and its placeholders (`{{version}}`).
- Renders every `<tex>...</tex>` with KaTeX, so formulas need no JavaScript.
- Builds the changelog from the repository's `CHANGELOG.md` (written by python-semantic-release) plus
  `src/unreleased.md`, the changes not yet released. Clear `src/unreleased.md` after a release.
- Compiles `src/styles.css` with Tailwind against the classes the built pages use, inlines the two logo masks and
  minifies the result into `dist/assets/site.css`.
- Copies the images, `site.js` and KaTeX's stylesheet and fonts into `dist/assets/`.

## Deploy

[`mkdocs_deploy.yml`](../.github/workflows/mkdocs_deploy.yml) publishes to GitHub Pages: the homepage at the site root
and the MkDocs documentation under `/docs/`. It runs on a push to `main` that changes the website, the documentation,
`CHANGELOG.md` or the `tribos` package, and it can be started by hand.

`dist/` is self-contained and git ignores it, so any other static host works too.

## Content rules

- Benchmark figures come only from `src/benchmarks.json`, whose `_about` field names the runs and the record behind them.
  The summary tiles are written by hand in `src/index.html`, and the build fails if they disagree with it. Never show
  GPQA question text.
- Every claim matches the README and the code; the version in the footer comes from `CHANGELOG.md`.
- No model vendor, model name or outside product is named on the site (describe the capability instead: "a formal proof
  checker", "the same language model"). `build.mjs` (`REDACT`) strips such names from older changelog lines.
- Images carry no such names either: the YouTube thumbnail and the README banner do, so the site uses app screenshots.

## Read more

- [Project README](../README.md): what Tribos does; the site must agree with it.
- [Changelog](../CHANGELOG.md): the source of the changelog page.
