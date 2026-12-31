# Tribos ablation tasks, v2

| File | Tasks | For |
|---|---|---|
| `dev.jsonl` | 60 | Looking, debugging and tuning |
| `sealed_test.jsonl` (not published) | 120 | Deciding about a finished change, once |

**Never tune on `sealed_test`.** Do not adjust prompts, conventions, verification rules, thresholds, tool choices or
settings to its questions, traces or results. The maintainers hold the file back, so that no model learns its questions from
this repository. Only its hash is public, in `manifest.json`.

**Never edit these files.** They are pinned by the SHA-256 in `manifest.json`, and results of different files, splits or
versions are not compared. To change a task, add a version.

The guide is `docs/agentic/ablation-suite.md`.
