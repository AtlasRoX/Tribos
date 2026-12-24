# Tribos web app

The interface of Tribos: a Next.js 16 and React 19 app written in TypeScript, styled with Tailwind CSS 4 and CSS
modules, with formulas drawn by KaTeX. It holds no server logic of its own. The browser calls the FastAPI backend in
[`app/backend`](../app/backend) directly. The Windows app in [`desktop/`](../desktop/README.md) shows the same
interface, exported as static files.

## Run it

You need Node.js 22, the version CI uses, and the backend on port 8000. From the repository root:

```sh
uv sync --extra dev
cp .env.example .env    # then set a provider key, and TRIBOS_AUTH_MODE=disabled for local development
uv run uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```sh
cd web
npm ci
npm run dev             # http://localhost:3000
```

## Settings

These variables are read at build time, so a change needs a new build. For local work, put them in `web/.env.local`.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | The backend address, as the browser reaches it |
| `NEXT_PUBLIC_DEFAULT_MODEL` | empty | The model selected at first; empty means the server's default |
| `NEXT_PUBLIC_AGENTATION_ENDPOINT` | `http://localhost:4747` | Server of the feedback toolbar, which only `npm run dev` shows (`npm run agentation:mcp`) |
| `TRIBOS_DESKTOP` | unset | `1` makes `next build` write the static export for the Windows app to `web/out` |

The backend address and the access token can also be changed in the app's settings. The backend accepts pages from port
3000 on `localhost` and `127.0.0.1` only. For any other address, add it to the backend's `TRIBOS_CORS_ORIGINS`.

## Test and build

```sh
npm run typecheck       # tsc --noEmit
npm run lint            # ESLint; must report 0 errors
npm test                # Node's own test runner on tests/*.test.mts
npm run build
npm start               # serves the build on port 3000
```

[`tests_web.yml`](../.github/workflows/tests_web.yml) runs the same checks and a dependency audit in CI. The container
image is built from [`docker/web.Dockerfile`](../docker/web.Dockerfile).

## Where things are

| Path | Contents |
| :--- | :--- |
| `src/app/` | The one page of the app, also served at `/c/<id>` (a chat) and `/research/<id>` (a research project) |
| `src/components/` | Interface parts, with folders for the sidebar, settings, projects, research projects and others |
| `src/components/artifacts/` | Result cards. `registry.tsx` lists them, and a new card needs one entry there |
| `src/services/` | Backend calls, all through `apiClient.ts`, and the chat history, which is kept in the browser |
| `src/lib/` | Logic without interface code, most of it covered by tests. `desktop.ts` is the bridge to the Windows app |
| `src/hooks/`, `src/types/` | React hooks; types of the API responses |
| `tests/` | Unit tests |

## Read more

- [AGENTS.md](AGENTS.md): read it before changing code, because this Next.js version differs from older ones.
- [Repository guide](../AGENTS.md): architecture and conventions, including how a tool result becomes a card.
- [Platform API](../docs/agentic/platform-api.md) and [configuration reference](../docs/configuration.md).
