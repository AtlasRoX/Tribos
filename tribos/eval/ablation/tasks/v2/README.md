# Tribos ablation tasks, v2

| File | Tasks | For |
|---|---|---|
| `dev.jsonl` | 60 | Looking, debugging and tuning |
| `sealed_test.jsonl` | 120 | Deciding about a finished change, once |

**Never tune on `sealed_test`.** Do not adjust prompts, conventions, verification rules, thresholds, tool choices or
settings to its questions, traces or results, and do not copy its questions anywhere else in the repository. If that has
happened, the split is spent: build a new version with another seed.

**Never edit these files.** They are pinned by the SHA-256 in `manifest.json`, and results of different files, splits or
versions are not compared. To change a task, add a version.

The files are made by `tribos/eval/ablation/build_v2.py` (`--check` compares, `--write <folder>` makes a new set). The
guide is `docs/agentic/ablation-suite.md`.
