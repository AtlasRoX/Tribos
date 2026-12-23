# Tribos for Windows

The desktop app is a [Tauri 2](https://v2.tauri.app) window (`src-tauri/`, Rust) that shows the exported web UI (`web/`)
and runs the Python engine (`app/`, `tribos/`) as a child process. They talk over standard input and output; the protocol
is documented in [`app/backend/desktop.py`](../app/backend/desktop.py). The user needs no Python, Node or browser install.

## Build the installer

```powershell
desktop/build.ps1
```

The installer is written to `.desktop-build/target/release/bundle/nsis/`.

You need PowerShell 7, [uv](https://docs.astral.sh/uv/), Node 22 with npm, Rust with the Visual Studio C++ build tools,
and Git. The first build downloads Python, the wheels, the crates and the NSIS tools. Everything goes to `.desktop-build/`
in the repository (git ignores it), except the NSIS tools, which Tauri keeps in `%LOCALAPPDATA%\tauri`. Keep 6 GB free.

| Stage | What it does | Skip with |
| :--- | :--- | :--- |
| ui | exports `web/` as a static site to `web/out` | `-SkipUi` |
| runtime | CPython with the versions and hashes of `uv.lock`, pruned and compiled, in `stage/runtime` | `-SkipRuntime` |
| backend | `app` and `tribos` without the benchmark harness, compiled, in `stage/backend` | |
| check | runs `check_runtime.py` in the staged runtime: solvers, chemistry, files, figures, documents, sandbox | `-SkipCheck` |
| bundle | builds the shell and the installer | `-StageOnly` |

After a change in `app/`, `tribos/` or `src-tauri/`, use `-SkipUi -SkipRuntime`. If the Rust compiler runs out of memory,
use `-Jobs 2`.

`cargo build` and `cargo test` in `src-tauri/` need no staged runtime: a debug build uses the repository and its `.venv`.
The folders that go into the installer are named only in `src-tauri/tauri.bundle.conf.json`, which `build.ps1` passes to
Tauri.

## What the runtime contains

It is a complete Python in a folder that can be moved, not a virtual environment and not a frozen executable, because the
analysis sandbox starts `sys.executable` for every cell.

- **Left out:** `torch`, `transformers` and `sentence-transformers` (optional local models, which fall back to the
  language model and to keyword ranking), and packages that Tribos never imports. The lists, with the reasons, are
  `$LeaveOut` and `Remove-DeadWeight` in `build.ps1`.
- **Attached photos and PDFs:** the `vision` extra is included, its text-recognition models are not.
  `tribos/vision/ocr.py` downloads them from Hugging Face, about 96 MB, the first time it loads them. The API does that in
  the background when it starts (`_preload_ocr` in `app/backend/main.py`), so the first start of the app downloads them.
- **Visual C++ runtime:** it is beside `python.exe`, so the PC does not need the redistributable package.
- **Bytecode:** it is compiled at build time and never checked against the sources again. If you edit a `.py` file in an
  installed copy, delete its `.pyc` file, or the change has no effect.
- **Thesis PDF:** no browser is bundled. Playwright drives the installed Edge or Chrome; without either, the plainer
  built-in PDF is written.

When you add a dependency, add it to `every_dependency_imports` in `check_runtime.py`, and add an operation there if it
loads data files or libraries of its own.

## Installing, upgrading, removing

The installer is per user and needs no administrator rights. The version comes from `web/package.json`; the build stops if
`pyproject.toml` has another one.

An upgrade closes a running Tribos (it asks first), which also ends the engine and its solver processes, and then removes
the old `runtime` and `backend` folders completely before it copies the new ones (`src-tauri/installer/hooks.nsh`).

The app is installed in `%LOCALAPPDATA%\Tribos`. Everything the user makes is in another folder, named after the app
identifier: `%LOCALAPPDATA%\engineering.chronostrider.tribos` (research, uploads and logs in `data`, and the
conversations in the web view's storage). Neither an upgrade nor removing the app deletes it, except when the user ticks
"Delete the application data" while removing the app. The OCR models are in the Hugging Face cache of the user profile
(`%USERPROFILE%\.cache\huggingface`) and stay there.

The installer is not signed, so Windows SmartScreen warns about it until a code-signing certificate is configured
(`bundle.windows.signCommand` or `certificateThumbprint` in the Tauri configuration).
