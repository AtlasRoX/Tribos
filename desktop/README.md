# Tribos for Windows

The desktop app is a [Tauri 2](https://v2.tauri.app) window (`src-tauri/`, Rust) that shows the exported web UI (`web/`)
and runs the Python engine (`app/`, `tribos/`) as a child process. They talk over standard input and output; the protocol
is documented in [`app/backend/desktop.py`](../app/backend/desktop.py). The page then calls the engine's API on a
loopback port; the port and the access token are new at every launch. The user needs no Python, Node or browser install.

## Where things are

| Path | Contents |
| :--- | :--- |
| `build.ps1` | Builds the installer, in the stages below |
| `check_runtime.py` | Real operations that prove the bundled Python works |
| `src-tauri/src/main.rs` | The window, and the commands the page may call |
| `src-tauri/src/backend.rs` | Starts, watches and stops the engine |
| `src-tauri/src/downloads.rs` | Tells the page where a download was saved, and shows it in its folder |
| `src-tauri/src/keys.rs` | API keys in the Windows Credential Manager |
| `src-tauri/build.rs`, `src-tauri/capabilities/main.json` | The list of those commands, and the permission for each |
| `src-tauri/installer/hooks.nsh` | What the installer does before it copies or removes files |
| [`web/src/lib/desktop.ts`](../web/src/lib/desktop.ts) | The page's side of the bridge |

## Build the installer

```powershell
desktop/build.ps1
```

The installer is written to `.desktop-build/target/release/bundle/nsis/`.

You need PowerShell 7, [uv](https://docs.astral.sh/uv/), Node 22 with npm, Rust with the Visual Studio C++ build tools,
and Git. The first build downloads Python, the wheels, the npm packages, the crates and the NSIS tools. Caches and output
go to `.desktop-build/` in the repository (git ignores it). The exceptions are the web export (`web/out`), the two
`node_modules` folders, and the NSIS tools, which Tauri keeps in `%LOCALAPPDATA%\tauri`. Keep 6 GB free.

| Stage | What it does | Skip with |
| :--- | :--- | :--- |
| ui | exports `web/` as a static site to `web/out` | `-SkipUi` |
| runtime | CPython with the versions and hashes of `uv.lock`, pruned and compiled, in `stage/runtime` | `-SkipRuntime` |
| backend | `app` and `tribos` without the developer tools (benchmarks, ablations, outer loop), compiled, in `stage/backend` | |
| check | runs `check_runtime.py` in the staged runtime: solvers, chemistry, files, figures, documents, sandbox | `-SkipCheck` |
| bundle | builds the shell and the installer | `-StageOnly` |

After a change in `app/`, `tribos/` or `src-tauri/`, use `-SkipUi -SkipRuntime`. If the Rust compiler runs out of memory,
use `-Jobs 2`.

## Run and test the shell without an installer

A debug build needs no staged runtime: it uses the repository and its `.venv`. It does need the web export in `web/out`,
and it shares its data folder with an installed Tribos. From the repository root, in PowerShell:

```powershell
uv sync --extra dev --extra vision
$env:TRIBOS_DESKTOP = '1'; cd web; npm ci; npx next build; Remove-Item Env:TRIBOS_DESKTOP
cd ../desktop/src-tauri
cargo run
```

[`tests_desktop.yml`](../.github/workflows/tests_desktop.yml) builds the web export and then runs these checks. No
workflow builds or publishes the installer.

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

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
`pyproject.toml` has another one. The versions in `desktop/package.json` and `Cargo.toml` are not used for it.

An upgrade closes a running Tribos (it asks first), which also ends the engine and its solver processes, and then removes
the old `runtime` and `backend` folders completely before it copies the new ones (`src-tauri/installer/hooks.nsh`).

The app is installed in `%LOCALAPPDATA%\Tribos`. Everything the user makes is in another folder, named after the app
identifier: `%LOCALAPPDATA%\engineering.chronostrider.tribos` (research, uploads and logs in `data`, and the
conversations in the web view's storage). Neither an upgrade nor removing the app deletes it, except when the user ticks
"Delete the application data" while removing the app. The OCR models are in the Hugging Face cache of the user profile
(`%USERPROFILE%\.cache\huggingface`) and stay there.

## Sign the installer

```powershell
desktop/build.ps1 -CertificateThumbprint <thumbprint>
```

The certificate must be in `Cert:\CurrentUser\My` with its private key. The app, the uninstaller and the installer are
signed (SHA-256) and time-stamped, and the build stops if the installer's signature is missing. Without the parameter
nothing is signed.

The releases are signed with a self-signed certificate. It shows that a file comes from the holder of the same key and was
not changed since. It does not prove who that is to Windows: SmartScreen still warns and names an unknown publisher.
Only a certificate from a certificate authority that Windows trusts changes that. Compare the thumbprint and the SHA-256 in the
release notes with `Get-AuthenticodeSignature` and `Get-FileHash`. Do not ask users to install the certificate as a trusted
root.

## Read more

- [Repository guide](../AGENTS.md): the rules for changing the shell and the engine (section "Windows app").
- [Sandbox security](../docs/agentic/sandbox-security.md): how code written by the model is isolated.
- [Web app](../web/README.md) and [configuration reference](../docs/configuration.md).
