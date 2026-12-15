---
sidebar_position: 1
title: Development setup
---

# Development setup

```bash
npm install
cp .env.example .env   # run from frontend/; point PUBLIC_TRITON_API_URL at your backend
npm run dev              # http://localhost:5173
```

A running OpenProcessor backend (PostgreSQL + the curation API, served
under `PUBLIC_API_PREFIX`) is required for the app to do anything useful —
there is no local database or mock-data mode.

## Building the Docker image from source

`docker-compose.yml` only pulls the published image. To run your own
build instead, add the build overlay (it tags the result with the name the base file runs,
`${OP_IMAGE_REPO}/cropwright:${OP_IMAGE_TAG}`, so an installer finds a local build; set `OP_IMAGE_REPO` and
`OP_IMAGE_TAG` to keep it apart from a pulled image):

```bash
docker compose -f docker-compose.yml -f deploy/compose/docker-compose.dev.yml --profile cropwright up -d --build cropwright
```

## Before opening a PR

```bash
npm run check   # svelte-check + tsc, strict mode, must be 0 errors
npm run lint     # prettier + eslint
npm test         # vitest
npm run build    # production build must succeed
```

CI runs the same four, plus the stubbed Playwright suite
(`npm run test:e2e`) and a gitleaks secret scan.

## Conventions

See `frontend/CLAUDE.md` for the authoritative reference on
architecture (SvelteKit 3, Svelte 5 runes only), the route table, keyboard
shortcut reservations, and style (2-space indent, dark theme only, no
emoji, no gradients, Apple system colors only). If you change a route, a
keyboard shortcut, or add a feature flag, update `CLAUDE.md`'s tables in
the same PR.
