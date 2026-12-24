# Harness API: what works, what is not connected

`/api/harness` (`app/backend/routers/harness.py`) is a REST API for project threads, answer revisions, sign-off and
engineering checks. It works and is tested, but the web app does not call it yet. This page says what each part does and
what connecting it to the app would take.

Access follows the project's members: someone outside the project gets 404, a viewer may read, and owners and editors may
write.

## Routes

| Route | What it does | Kept in |
|---|---|---|
| `POST`, `GET /projects/{id}/threads` | Creates and lists a project's threads | `sessions.sqlite3` |
| `POST`, `GET /threads/{id}/turns` | Adds and reads the turns of a thread | `sessions.sqlite3` |
| `POST`, `GET /projects/{id}/revisions` | Stores and lists versions of an answer, with branches | `sessions.sqlite3` |
| `POST /revisions/diff` | Compares two versions | |
| `POST /artifacts/{id}/signoff` | Records an approval, rejection or comment, signed with a server key | `ArtifactHITLManager` |
| `GET /artifacts/{id}/reviews` | Lists the reviews and whether each signature is valid | `ArtifactHITLManager` |
| `GET /substrate/materials`, `POST /substrate/materials/lookup` | Room-temperature properties of the catalogued alloys | |
| `POST /substrate/standards/check` | ASME VIII-1 UG-27 wall thickness check | |
| `POST /substrate/cae/review` | Five-gate check of a stress analysis | |

The databases are in `~/.tribos_memory`. The substrate checks are also registered as tools, so the agents already use them.

## Connecting it to the web app

1. **Sign-off** is the most useful part and the smallest step. Add Approve and Reject to an artifact card, send the
   SHA-256 of the exact content shown, and list the reviews below it. The artifact id must be stable across reloads: use
   the run id plus the artifact key.
2. **Answer revisions.** Save a revision when an answer is regenerated or edited in a project, then show the comparison.
3. **Threads.** Chats live in the browser today (`web/src/services/localStorageService.ts`). Moving them to the server is a
   product decision: it changes what is stored about a user, so it needs a setting, deletion and an export.

Before any of these ships, make the databases follow `TRIBOS_DATA_DIR`, as the project store does. They ignore it today.

## Removed in December 2026

- **Cost ledger** (`/runs/{id}/cost`, `/projects/{id}/spend`). Nothing recorded into it, so it always returned zero, and
  its price list covered old models only. A new one should record the usage that `RunBudget.record_usage` already
  receives, and take prices from the user's settings: a price list in the code goes out of date.
- **Run checkpoints** (`/runs/{id}/checkpoints`, `/runs/{id}/resume`). Nothing saved a checkpoint, and `resume` did not run
  anything. Jobs already resume after a restart (`tribos/agentic/jobs.py`), and so do research projects.

Database files that an earlier version created are left where they are.
