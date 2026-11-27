# Kokorin Playground (web)

React 19 + TypeScript + Vite SPA for the kokorin inference server.
The Rust backend under `crates/` is the source of truth:
the API layer in `src/api/` mirrors `crates/kokorin-server/src/{models,
router,history,error}.rs` field-for-field.

## Commands

All commands run from `web/`:

```sh
npm install        # once
npm run dev        # dev server (Vite) with API proxy, see below
npm run typecheck  # tsc -b
npm run lint       # eslint .
npm run test       # vitest (jsdom)
npm run build      # tsc -b && vite build  → dist/
npm run preview    # serve the production build locally
```

## Server proxy

The app talks to the kokorin server with same-origin relative URLs only. In
production the static bundle is served by (or behind) the server itself. In
dev, Vite forwards the three URL roots to the default bind address:

| Path     | Target                |
| -------- | --------------------- |
| `/api`   | `http://127.0.0.1:7860` |
| `/image` | `http://127.0.0.1:7860` |
| `/static`| `http://127.0.0.1:7860` |

The server is local-only by design — it binds `127.0.0.1` and nothing here
talks to the network.

## Notes

- Dark-first theming: `<html class="dark">` ships in `index.html`; the
  theme persists in localStorage under `kokorin.theme`, the language under
  `kokorin.lang` (default `en`).
- UI primitives are vendored shadcn/ui components (`src/components/ui/`)
  on Tailwind CSS v4 tokens defined in `src/index.css`.
- Node is used for this frontend only — the Rust runtime itself stays pure
  cargo.
