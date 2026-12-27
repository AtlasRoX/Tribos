# Tribos on the PLE benchmark

PLE, "Physical-Engineering's Last Exam" ([arXiv:2610.30537](https://arxiv.org/abs/2610.30537)), has 85 tasks from
structural, civil, electrical and mechanical engineering. Each task is a folder of project files in a container without
internet access. The agent is graded on the files it leaves there: memos, calculation workbooks, schedules, drawings.
29 tasks are public.

`tribos/eval/ple/` makes Tribos an entry for the official kit, [google-research/ple](https://github.com/google-research/ple).
It is a developer tool: the product never imports it and the desktop package leaves it out.

**State on 2026-12-27.** The adapter has not run a PLE task yet. Checked so far: the unit tests, the kit's validation of
`submission.yaml`, and one small task over a real WebSocket, once with a scripted model and once with Nemotron 3.5 Super
on NVIDIA NIM. That task covers the tool search, an application of the task, a calculator, a file and the hand-in. The
kit's own `kit check` needs Docker and has not been run.

## What you need

- Linux, or WSL 2, with Docker, [uv](https://docs.astral.sh/uv/) and Harbor
  (`uv tool install harbor==0.20.0 --with websockets`).
- 6 CPUs and 16.25 GB of memory for the largest public task. The kit asks for about 10 GB of disk space for base images; 12
  tasks also use images of about 17 GB.
- Access to the [dataset](https://huggingface.co/datasets/google/physical-engineerings-last-exam). Its terms forbid
  training, fine-tuning or distilling on the data, and reposting it. Do not commit task files or paste them into issues.
- A model key, and a judge for the tasks that a model grades. The leaderboard's judge is Claude Opus 5.5; another judge
  gives scores that cannot be compared with it.

## Run it

```bash
git clone https://github.com/google-research/ple ../ple
uv run python -m tribos.eval.ple.entry ../tribos-ple --kit ../ple
git -C ../tribos-ple add -A && git -C ../tribos-ple commit -qm "Tribos entry"

cd ../ple
# local.env: MODEL_API_KEY, HF_TOKEN, JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL. Git ignores it here.
uv run python -m kit check ../tribos-ple --env-file local.env --cancel-test
uv run python eval/run.py ../tribos-ple --env-file local.env --tasks lv-cable-sizing
uv run python eval/run.py ../tribos-ple --env-file local.env
```

Without `JUDGE_*` the kit uses the entry's own model as the judge.

`entry` copies the Tribos sources, so run it again after a change. Never edit the copy. The entry contains Tribos source
code: keep its repository private unless the code may be published.

Another model: `--model-api openai/<model>`, or `--model-api openai-compatible/<model> --model-base-url <https address>`.
Only the NVIDIA path has been tried. Gemini models are expected to fail in a tool loop: they want their thought signatures
back, and the client library does not return them. An entry for the competition needs a `google-cloud/<id>` model.

## How it works

| File | Task |
|---|---|
| `serve.py` | starts the server, connects the applications of the task (MCP) |
| `agent.py` | the loop: tools, time limit, retries, shortening a long conversation, handing in |
| `toolbox.py` | one search over 28 Tribos calculators, solvers and simulators and the task's applications |
| `documents.py` | reads PDF, Word, Excel and images; checks the files that are handed in |
| `model.py` | connects the model the kit names through `get_llm` |
| `entry.py` | puts the entry folder together |

Calculators run beside the server. Shell commands and file changes happen only in the task container. Tribos's web search,
literature tools and code sandbox are not offered: the container has no internet access, and it has its own shell.

`finish` does not end the task at once:

1. Code checks every listed file: it exists, opens, has no formula errors, no formula without a stored value, no text left
   to fill in, and no sum written in numbers that is wrong. It also reports a path that the task names and nobody wrote.
2. The model reviews the files against the task in a new conversation, without the work that led to them.
3. Remarks go back to the agent, at most twice. What code still finds wrong after that is stated in the final message.

The reviewer does not see drawings. It is the same model, so it can share the agent's mistakes.

## Settings

Under `env:` in `submission.yaml`:

| Name | Default | Meaning |
|---|---|---|
| `PLE_REVIEWS` | 2 | how often a hand-in is checked and may come back; 0 turns the review off |
| `PLE_COMPACT_AT_TOKENS` | 100000 | prompt size at which old messages are shortened |
| `PLE_MAX_OUTPUT_TOKENS` | 16000 | limit of one reply, reasoning included |
| `PLE_MAX_TURNS` | 400 | model calls of the working loop |
| `PLE_READ_TIMEOUT` | 900 | seconds without a byte from the model before the call is repeated |
| `REASONING_EFFORT` | high | `low` turns the reasoning of Nemotron off |

There is no token limit: a run can use tens of millions of tokens per task. Try one task first.
