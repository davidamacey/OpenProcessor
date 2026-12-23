# Cropwright: CLAUDE.md

SvelteKit + TypeScript app for labeling image crops at scale (product name
**Cropwright**, package `cropwright`), the human-in-the-loop frontend for
[OpenProcessor](https://github.com/davidamacey/OpenProcessor). It is a pure consumer
of the OpenProcessor curation API: no database of its own, no authentication of its own
(see Security).

This file holds the conventions, layout, commands and rules an agent needs. What a
page does is in the code and its tests; what changed and when is in `CHANGELOG.md`.
Do not add per-feature history here.

## Architecture

- **Stack:** SvelteKit 3 (static adapter) + TypeScript + Tailwind CSS + `svelte-dnd-action`
  (pointer-event drag; HTML5 DnD is unreliable in some browsers and webviews). Built to
  static files, served by nginx in the production container.
- **Backend:** OpenProcessor at `{API_PREFIX}` (default `/curation`). All state is
  reconstructed from API calls. Nothing goes in `localStorage` that an API call cannot
  rebuild; `sessionStorage` holds only per-tab view state.
- **State:** Svelte 5 runes (`$state`, `$derived`, `$effect`). Controllers are
  `*.svelte.ts` modules; pages stay thin.
- **Domain-agnostic:** the build ships no domain. The region slot is synthesized from the
  backend's served region profile (`GET {prefix}/health` `region_profile`). Example domain
  profiles live under `examples/` as tier-2 JSON, never bundled. A new domain is a backend
  region profile, optionally plus a tier-2 profile, not an app-code edit.
- **Served facts, not client guesses:** the backend serves decisions, vocabularies, labels,
  counts and gating flags; the frontend renders them. Nothing computes a metric, rank,
  mapping, winner, class kind or capability client-side. A control whose backend feature is
  not served is absent, not disabled. A failed read shows its error; never fabricate a
  default list or id.
  Known fallback: `TrainDatasetSection` sums the classes store's `validated_count` for the
  "global pool" chip, because `/train` does not load `getStats().validated_crops`; use the
  served total when `/train` loads stats.

## Layout

| Path                                    | What is there                                                                                                               |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `src/routes/`                           | Pages. Every page is `p/[project]/<section>` except `/projects`, the redirect in `+page.ts` and the 404 of `[...unmatched]` |
| `src/routes/p/[project]/+layout.svelte` | App shell: top nav, project switcher, API notice, the one global keydown listener                                           |
| `src/lib/api*.ts`                       | Typed API wrappers (`api.ts` plus `api_<area>.ts`); the only files that build `${API_PREFIX}` URLs                          |
| `src/lib/stores/`                       | Rune stores (projects, health, keymap, region profile, vocabularies)                                                        |
| `src/lib/components/`                   | Shared components (`Modal.svelte`, `StrategyBar`, `SlotCard`, ...)                                                          |
| `src/lib/format/`                       | The only home of duration, byte, count and time formatters                                                                  |
| `src/lib/annotations/`                  | Slot model: capabilities, served-slot synthesis, cohorts                                                                    |
| `src/lib/contract/`                     | Tests that pin the frontend to `contracts/`                                                                                 |
| `src/lib/sse.ts`                        | `openStream()`, the one SSE open/backoff/reconnect helper                                                                   |
| `e2e/`                                  | Playwright via pytest: `stubbed/` (CI) and `live/` (read-only, manual)                                                      |
| `examples/`                             | Tier-2 annotation profiles (JSON)                                                                                           |
| `scripts/`                              | `run-e2e.mjs`, `mutation.mjs`, docs screenshot capture, `lib/previewServer.mjs`                                             |
| `sveltekit.options.js`                  | Adapter, preprocess, `$lib`/`$contracts` aliases, version polling                                                           |

Aliases: `$lib`, `$components`, `$stores`, `$contracts` (`../contracts`, the backend's
generated wire contract). Use them, never `../../` paths. 2-space indent, `npm` only,
Prettier formats.

## Commands

```bash
cd frontend
npm ci
npm run dev        # http://localhost:5173; set PUBLIC_API_URL in .env if not proxied
npm run check      # svelte-kit sync + svelte-check
npm run lint       # prettier --check + eslint
npx vitest run     # unit and component tests (jsdom)
npm run build      # static build to build/
npm run test:e2e   # stubbed Playwright suite (own venv at e2e/.venv, auto-provisioned)
npm run test:live  # live read-only tier; needs OP_CROPWRIGHT_LIVE_URL, skipped otherwise
npm run test:mutation   # Stryker, 15-20 minutes
```

Run one stubbed test: `e2e/.venv/bin/python -m pytest e2e/stubbed/<file> -n 2`.
Before reporting UI work done, open the built page in a browser (`DISPLAY=:11`) at desktop
and 430 px width and look at it; type checks do not prove a feature works.

## Routes

Every page lives under a project: `/p/[project]/<section>`. The active project is in the
URL path only. `/` redirects to `/p/<served default_slug>/dashboard`; bare legacy paths
redirect to the same path under the default project. Links and `goto()` are built with
`projectHref()` (`$lib/projectPaths`) wrapped in `resolve()`, never hand-assembled.

| Route                                                                                                                                | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/dashboard`                                                                                                                         | Dataset stats (polled), `AutoLabelPanel` (clustering run), detections summary                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `/ingest`                                                                                                                            | Browser upload (chunked, pause/resume/cancel), server-path ingest panels gated by `GET /ingest/config`, status by source, region drain                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `/datasets`                                                                                                                          | Labeled-dataset import wizard, imports list, job view; absent without `GET /datasets/formats`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `/workspace`                                                                                                                         | Filter row, view bar, queues and classes rail, details panel and bulk bar around the Clusters and Detections views; the Clusters view is the cluster grid (served sort and filters, served quality fields, URL-persisted choice), slot region gallery, strategy bar, semantic and item-text search, matching-items mode; one cluster with facet chips, drag-and-drop, bulk ops and Assist (VLM runs, label proposals)                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `/review`                                                                                                                            | Review tabs (served by `GET /review/tabs`), filter bar, deep links via `/locate`, region tab with provenance                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `/classes`                                                                                                                           | Add, rename, merge, deprecate, restore classes; hotkeys; new-class proposals                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `/audit`                                                                                                                             | Label confirmation (VLM scope)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `/export`                                                                                                                            | YOLO export, balance, test-holdout freeze, registry downloads                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `/models`                                                                                                                            | Model registry browser, shared models from other projects, VLM endpoint rows                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `/train`                                                                                                                             | Training cockpit: preflight, launch, progress, runs, promote, reproduce, cohorts                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `/bakeoff`                                                                                                                           | Model comparison on the served bake-off wire                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `/label-ops`                                                                                                                         | Recorded bulk label and move operations, paged with Load older, detail dialog, undo with a served dry run before Confirm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `/map`                                                                                                                               | Where the photos were taken (MapLibre GL JS): served grid cells as GeoJSON, shared item filter plus capture days, a small cell lists its photos; the nav link and page are absent unless `GET /map` is `available`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `/settings`, `/settings/{prompt-packs,region-profiles,models,open-vocab,ingest-policy,embedding-spaces}`, `/settings/presets/<kind>` | Deployment defaults, scores, keymap editor and the config-store editors; the research presets (serving, cluster, assist-loop, near-duplicate; one generic list and editor) and the embedding spaces; each older sub-page absent until the backend serves it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `/library`, `/library/...`                                                                                                           | Photo library (only on a `kind: library` project): sidebar from `$lib/library/navEntries.ts`, the Photos timeline (sectioned justified grid, scrubber, selection, bulk bar from `$lib/library/bulkActions.ts`), mount points in `$lib/library/slots.ts`; a screen not built yet renders `library/[...screen]`; `/library/photo/<id>` is the photo viewer (`components/library/viewer/`: info panel, metadata dialogs on `EditDialog`, GPX; the send dialog in `components/library/send/`); Photos and every list screen (an album, a smart album, Recently added, Hidden, Archived, a keyword) are one `$components/library/LibraryPhotoList.svelte`, and the collection screens (albums, smart albums and the rule builder, keywords, Trash, Duplicates) live in `$components/library/collections/` with their calls in `$lib/api_libraryCollections.ts` |
| `/library/places`, `/library/tracks/<id>`, `/library/search`                                                                         | Places (cover cards by country, region and town; map; track list), a GPS track (time slider, marker, photo pins), Search (suggestions, facets); stores in `$lib/library/`, calls in `$lib/api_libraryPlaces.ts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `/admin/users`, `/admin/audit`, `/admin/remote-access`, `/admin/models`                                                              | The administrator's pages (the account menu offers them for the served role `admin`; they, `/account` and the project's `/settings` share one layout, `components/settings/SettingsHub.svelte`: one section nav built by `$lib/settings/hubNav`, a mobile section list, and the close control that returns to the recorded origin `$lib/settings/hubOrigin`, never to `/`): models (served list, switches, Add a detector; `$lib/models/`), users (add with a one-time setup link, edit, disable, delete with the cancel window, sessions, source folders) and the audit log; calls in `$lib/api_admin.ts`, components in `$components/admin/`. The library's Locked folder is `/library/locked` (`components/library/locked/`, calls in `$lib/api_libraryLocked.ts`): the PIN door counts down the server's seconds and removes the grid when it shuts   |
| `/projects`                                                                                                                          | The one global page: project lifecycle, capacity, pipeline pause                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

## Rules

### Projects

- No backward compatibility: there is no unscoped `{API_PREFIX}/...` alias and no
  `default` fallback.
- GLOBAL routes (never project-scoped): `{API_PREFIX}/projects` (list and every lifecycle
  write), global `{API_PREFIX}/health`, global `{API_PREFIX}/events`. Everything else is
  under the project's own **served** `prefix`, never assembled client-side.
- `projectsStore` is read in the root `load()`; `p/[project]/+layout.ts` resolves the slug
  (an archived project opened by link is fetched by slug), calls `setScopedPrefix(<served
prefix>)` and runs every registered reset hook on a project change before loading the
  scoped region profile and vocabularies.
- A section is for a project kind (`kinds` in the one table in `$lib/projectPaths`): a library
  has Library, Ingest, Models and Settings only, because the server answers it `409
project_is_library` on the workspace routes that read photos. The nav reads the table, and
  the project layout's load sends a library that opens another section (`sectionRedirect`) to its
  home; `/p/<slug>` lands on `defaultSectionFor(kind)`. A new section picks its kinds in that table.
  What a library lacks inside Ingest and Settings (the Test panels, the import tab, the
  clustering panels, the scores page) is the one table in `$lib/projects/projectPanels`
  (`panelFor`, `pageFor`, `pageRedirect`); no component asks the kind itself.
- The top bar's space switch (`components/shell/SpaceSwitch.svelte`, "Library | Workspace") checks the
  active project's served `kind` and picks where the other kind goes in `$lib/projects/spaceSwitch`
  (last used in this tab from `sessionStorage`, the only one, the project switcher on that kind,
  or `/projects?create=<kind>`); the switcher groups its list by `kindOf`. No other client source of kind.
- Combine projects and model sharing show served refusals and `class_mapping` verbatim.
  Class identity is the name, never an index.

### Data integrity

- Every label change is an immediate API call. No save button.
- Optimistic UI with an error-rollback toast on API failure.
- Bulk operations show a confirmation dialog with the affected count (served dry run first
  where the backend offers one).
- The audit trail lives server-side (`label_source`, `label_validated`, `class_source`,
  `updated_at`, `class_id_history`).
- Test-holdout crops (`test_holdout=true`) never reach the UI and must never be relabeled
  by the VLM or cluster auto-suggest. The backend filters; the UI is the second line.
- Refusals render the served `detail.message` verbatim.

### Health split

`GET {API_PREFIX}/health` (global) carries deployment facts; the scoped
`{prefix}/health` carries the project's region profile and `api_features`. The root layout
reads the global one once (bounded retries); `healthStore.poll()` keeps the scoped facts
fresh, and a successful poll seeds the region slot. The top bar shows nothing while the API is
healthy; `healthNotice()` (`$stores/health.svelte`) says when it is down or degraded and links to
Settings, System status (`/settings/system`), which lists the served services.

### Viewer context

A grid that opens a photo hands the viewer its list through `photoHref(id, ctx)`
(`$lib/library/viewerContext`), never a bare `/library/photo/<id>`: the viewer walks that list's served neighbours.
A list the library filter describes (Photos, a newest-first album, a person, a keyword, Hidden, a map
area) is `context: 'timeline'` with its filter and `order`; an album in another order is `album:<id>`;
Search is `context: 'search'` with `q`; a track is `track:<id>`. The grid also records the photo it
opened so Back returns to it (`GridReturn` for month grids, `SearchReturn` for the results).

### Served per-tab filters

`GET {prefix}/review/tabs` serves each tab's `filters`, `filter_defaults` and
`filter_specs`. `/review` renders each control through `filterVisible(param)`
(`reviewTabsVocabularyStore.filterSupported`), which defaults to visible when the tab id is
unknown (not loaded, or a tier-2 slot tab). Option labels that name a default read the served
default. Every other served `filter_specs` entry renders by its kind. When a UI test races a
value that settles after the filter specs load, wait for it to stabilise rather than reading once.

### Keyboard shortcuts

- Class assignment is the per-class `hotkey_letter` (set on `/classes` or in the `~`
  overlay), routed through `dropOnClassStore` by the layout-level keydown listener. There
  is no `1-9, 0` scheme.
- Every other shortcut is a named action `<context>.<verb>` (`review.queue.discard`,
  `box_edit.nudge_up`, `cluster.undo`, ...), declared once with its defaults in
  `src/lib/keymapFallback.ts` and read through `keymapStore`
  (`keysFor`, `label`, `glyph`, `actionFor`). Pages call
  `keyboardStore.registerAction(id, handler, scope)`; dispatch resolves keys at keypress
  time, so a rebind needs no re-registration.
- **Hard constraint for every new control:** no new global keydown binding. A new key is
  a new action id in the fallback keymap; component tests assert no `window`/`document`
  keydown listener is added (`AssistScopeBar`, `StrategyBar`, `EmbeddingPlot`,
  `SemanticSearchBox`).
- Printed keys always come from `keymapStore.glyph(id)`. `keymap.literals.scan.test.ts`
  fails on a literal `<kbd>`, "Press X" or "(X)" outside the keymap's own files.
- Locked keys: Esc, Enter and the four arrows. Fixed form and a11y keys (Enter submits,
  Esc cancels, listbox arrows, Tab) are not actions.
- One box-edit handler: `MultiBoxCanvas.handleKey` resolves through
  `keymapStore.actionFor('box_edit', ...)`; the page and `SlotBboxEditor` forward to it.
- The served keymap (`GET/PUT {prefix}/keymap`) is loaded once from the root layout; a
  404/501 leaves the store on `FALLBACK_KEYMAP` and hides the editor card. A
  `config.changed axis=keymap` SSE frame refetches and applies live.

### Cluster list and facets

The server sorts, filters and pages the Workspace Clusters view (`GET /clusters`): the page sends `sort` and the card filters as query
parameters and renders the served order as it comes (`clusterList.scan.test.ts` fails on a client
sort or re-rank). Sort labels, the flag vocabulary and flag descriptions are served. Thumbnails come
from the list call's representatives window (`offset`/`limit`), never one request per card. The
cluster page's chips come from `GET {prefix}/clusters/{id}/facets`; a chip sends the matching
`/crops` parameter and the count it shows is the served one.

### StrategyBar

The Workspace (an open cluster) and `/review` render a collapsed `StrategyBar`: independent,
stackable controls (review-sort dropdown, score chips, diverse stepper) that never replace
the production defaults. There is no cluster-method picker and no detection-profile
control on it; the deployment-wide defaults (cluster method, sort, prompt pack, VLM) live
on `/settings`, where the control shown for each axis is decided only by the served
per-entry `settable` flag on `/methods`. An empty queue shows the served reason.

### Slots and regions

- Region work is slot-generic: UI copy names the region by `slot.label`, the served tab
  label or the dataset-export blurb, never a fixed noun. A tier-2 profile may add
  capabilities; the served region slot is built by `servedRegionSlot.ts`.
- A permanent false-positive bucket is recognised only by the served
  `cluster_kind === 'false_positive'`, never by an id constant.
- Regions are lists of boxes. Per-box actions come from the multi-box surface; a stale box
  state is refused by the backend and shown as served.
- `api_regions.ts` wrappers of `/regions` endpoints use `Region`; the view layer uses `Slot` or
  no prefix. No rename crosses the wire: paths and JSON keys are the backend's.

### Domain neutrality

`src/lib/domainNeutral.scan.test.ts` fails on any plate noun, `LPR`/`lpr_` or vehicle-domain word
under `src/`; fix the file, never widen the allow-list. Tests use the neutral widget domain
(`WIDGET_TAG_PROFILE`, `widgetTagSlot` in `src/lib/test/fixtures/regionSlot.ts`; `installServedRegionProfile`,
`resetDeploymentSlots`); `exampleProfile.test.ts` parses `examples/annotation-profiles/*.json`.

### Shared helpers (one home each)

- Formatters: `src/lib/format/` (`duration.ts`, `bytes.ts`, `count.ts`, `date.ts`, `latency.ts`, `time.ts`).
  `format.scan.test.ts` fails on a second definition of `formatDuration|fmtBytes|formatTime|fmtEta`.
- Dialogs: `lib/components/Modal.svelte` only; `modal.scan.test.ts` fails on a hand-rolled backdrop.
- Server streams: `openStream()` in `src/lib/sse.ts`; the library layout holds the one `library.changed` stream and announces it on `$lib/library/libraryChanges`, which every timeline and the Phones list listen to.
- Long lists: only the rows near the screen are in the page; nothing is pressed to read more.
  `InfiniteFooter` reads the next page a screen early (`$lib/actions/infiniteScroll`). A list that
  can pass a few hundred rows draws through `$components/ui/VirtualList.svelte` (virtua; `pack`:
  `listPack`, `gridPack`, `justifiedPack`): a WAI-ARIA feed, Page Down and Up by `global.feed_*_item`.
  `createPager` and `CursorList` keep rows for Back in `$lib/listCache`, never `localStorage`. Idle:
  the next screen's thumbnails warm (`warm`, bounded, off on Save-Data) and `pager.prefetch()`
  reads the next page. Tests: `stubSentinels()`, `laidOut()`.
- Tile size: each family of grids (`$lib/library/tileLadder`) has one `TileSizeSlider` (keys
  `global.tile_*`); the rung is the person's served preference (`uiPreferencesStore`,
  `/account/ui_preferences`; never `localStorage`). A screen gets pixels from `tileSizeStore.px()` in
  a `$derived` pack (a new pack repacks in place, top item kept) or `--tile-size` on `.tile-grid`; a
  photo `<img>` takes `pictureSet()` (`srcset`, `sizes`), never the original.
- Counts that may be `null` (an artifact written before the field existed) render through
  `formatCount()` as an em dash, never 0.

### Styling

Dark theme. The design tokens are in `src/app.css` `@theme` (surfaces `surface-0..3` and
`surface-nav`, lines `line` and `line-strong`, text `fg-1..3`, `accent`, `success`, `warn`,
`danger`, `info`, `holdout` each with `-soft`, `-line` and `-text` variants, elevation
`shadow-e1..e3`, radii, the type scale `text-caption` (11px, the minimum) to `text-kpi`). Use
the token classes, never a palette colour (`bg-zinc-900`), a pixel size (`text-[10px]`), an emoji
or a Unicode glyph as an icon: `designRules.scan.test.ts` fails on each. Icons are Lucide SVGs
through `$components/ui/Icon.svelte` (add a name to `iconRegistry.ts`). Pages are built from the
kit in `$components/ui/` (PageShell for width, PageHeader for the h1, Card, Section, Tabs,
SidebarNav, Segmented, Button, Chip, Badge, Kbd, EmptyState, ErrorState, Skeleton, Drawer,
Popover, Menu); `.btn`, `.chip`, `.input` and `.select` in `app.css` are the control tiers the
kit renders. Page and nav labels come from the one table in `$lib/projectPaths`. The way back is
`back={backTo('/library/albums')}` on a PageHeader, or `BackButton` where there is none;
`backLinks.scan.test.ts` fails on a hand-made one. A default rule that sets a colour (`* { border-color }`) must sit in a CSS layer, or it beats every
utility. Never fetch full-resolution images in grids; use
`{prefix}/crops/{id}/thumbnail` or `pictureSet()`. The API serves all images. The one exception is library video bytes:
the API answers those with `X-Accel-Redirect` and nginx sends the file from the read-only `/data/store` and
`/data/source` mounts (`nginx.conf`, `nginx-accel-file.conf`); the frontend code is unaware of it.

### Security

The curation API has no request authentication. Every write is reachable by anyone who can
reach the nginx origin. Never expose Cropwright or the API it proxies to the public
internet; run it on a trusted LAN/VPN or behind an authenticating reverse proxy.
The container serves https only when a certificate and key are mounted at `/run/secrets/op_tls`
(`frontend/nginx-tls.conf`), sends HSTS when `OP_TLS_HSTS` is on, and carries the content security
policy (`frontend/nginx-csp.conf`, `kit.csp`). The old shared basic-auth login is gone. See the repository `SECURITY.md`.

## API contract

The tests read the backend's generated files in the repository's `contracts/` directory
(`$contracts`), so a backend rename fails a frontend test instead of rendering blanks.
Never hand-edit `contracts/`; regenerate with `make contracts` at the repository root.
Under `src/lib/contract/`:

- `wireKeys.test.ts`: `RAW_CROP_KEYS` and every built-in slot's `*Field` references vs the
  backend item and region wire keys (`KNOWN_STALE` allow-list, empty today).
- `regionStatus.test.ts`: slot lifecycle states vs the backend `RegionStatus` enum.
- `classSources.test.ts`: `sourceBadge` handles every backend `class_source`.
- `endpointCatalog.test.ts`: every `${API_PREFIX}/...` call site (extracted mechanically by
  `apiCallScanner.ts`) resolves to a real path and method in the OpenAPI spec, with query
  params checked. A file that references `API_PREFIX` outside the scanned set fails the
  completeness guard. Runtime-composed paths are anchored `MANUAL_OVERRIDES`.
- `bakeoffContract.test.ts` pins `types_bakeoff.ts` to the OpenAPI spec.

## Testing

- **Unit and component:** vitest + jsdom. `vite.config.ts` sets
  `resolve.conditions: ['browser']` under `VITEST`, so a `.test.ts` mounts Svelte 5
  components directly. Page logic lives in controllers (`*.svelte.ts`) and is tested there.
  Write the test first and watch it fail. Do not skip or relax assertions.
- **Stubbed e2e (`e2e/stubbed/`, CI job `e2e-stubbed`):** `npm run build` + `vite preview`,
  driven by pytest + Playwright, never against a real backend. It is fail-closed: a request
  under `{API_PREFIX}` that no test registered gets 501 and is recorded in `stub.unhandled`;
  every test asserts at teardown that it is empty and that at least one stub fired.
  - The `stub` fixture serves the app's own files through the harness (`route.fetch()`),
    because Chromium aborts queued requests with `net::ERR_NETWORK_CHANGED` whenever the
    host network changes. Keep it; `test_harness_serves_app.py` fails without it.
  - No fixed sleeps (tests run in parallel): wait on a real selector, response or state.
    The host is often loaded, so give builds and first navigations generous timeouts.
  - The preview server runs in its own process group (`scripts/lib/previewServer.mjs`)
    and the whole group is stopped on exit; never leave one running.
  - A failed test writes a screenshot, console, request log, stub lists and DOM to
    `artifacts_local/e2e-failures/<test id>/`; read those first when a test flakes.
  - A worktree does not install its own packages: it links `frontend/node_modules` and
    `frontend/e2e/.venv` to the main checkout's. `vite.config.ts` allows the link's real path in
    `server.fs.allow` (Vite otherwise answers "Denied ID" for the maplibre worker import), and `tsconfig.json` sets
    `rootDirs` itself because SvelteKit writes its generated `node_modules/$app/tsconfig.json` with
    paths relative to the install that is shared.
  - `test_a11y_axe.py` runs axe-core (devDependency, injected from `node_modules`) on the main
    pages and fails on any violation. A new page or page state adds a row to its `PAGES` list.
    Controls need accessible names, no interactive element nests inside another, and an
    empty table header carries a visually hidden label (`tableHeaders.scan.test.ts`).
  - A `py_compile` hook and CI step gate `scripts/*.py` and `e2e/**/*.py` syntax.
- **Live read-only tier (`e2e/live/`):** drives the real deployed build against a real
  backend (`OP_CROPWRIGHT_LIVE_URL=... npm run test:live`; skipped when unset, never in CI).
  Structurally read-only: the `guarded_page` fixture aborts any non-GET/HEAD request under
  the API prefix and its teardown fails if one was attempted; the one exception is a POST
  the generated contract marks `x-op-read-only` (a preview or preflight, a read with a body;
  `e2e/fixtures/read_only_posts.py`), so nothing is allowed by a hand-kept list; the view beacon (`x-op-telemetry`, a write the product sends
  on its own as a side effect of viewing) is answered 204 locally and never reaches the backend. It is project-aware
  (`live_project` resolves the served default slug; reads go through
  `api_get(live_url, live_project, path)` and navigation through `page_path(...)`), and it
  preflights the global `/health`. Tests assert no page error, no unexpected 4xx/5xx
  (`ALLOWED_4XX_5XX` is explicit), no `NaN`/`undefined` text, visible images load, no
  horizontal overflow at 800 px, and that the UI agrees with the API. Its screenshots are
  not a substitute for a human looking at them.
- **UI acceptance (`e2e/live/test_ui_label_train.py`, marker `ui_acceptance`):** the click-through
  label-and-train check on a throwaway project, at a chapter gate; off by default (`e2e/pytest.ini`)
  and not read-only, so it drives the plain `page`, not `guarded_page`. Stages by
  `OP_UI_ACCEPTANCE_STAGE` (`prepare` or `apply`; else skips): prepare ingests the sample and writes each cluster's crops to
  `<run>/pending/` (four 512 px cells a sheet, every member); a hosted model writes `<run>/verdicts/<sheet_id>.json` for every sheet (`scripts/research/judge_ui_sheets.py`, public photos only); apply labels the clusters by clicks, trains on the created classes,
  promotes, infers, checks the served model's class names equal the trained classes by name, and
  deletes. Needs `OP_CROPWRIGHT_LIVE_URL`, `OP_UI_ACCEPTANCE_RUN`, `OP_UI_ACCEPTANCE_DIR` and, to
  prepare, `OP_UI_ACCEPTANCE_DATA_ROOT`. Optional: `_TRAIN_GPU` (default: what `GET /train/gpus`
  serves), `_KEEP_ON_FAIL=1` (a failed stage keeps the project), `_LEVEL` / `_SUBJECT` (neutral
  judge prompt words). Split-coverage-blocked classes are left out and named in the report.
- **Mutation testing:** `npm run test:mutation` checks that the tests notice a broken line.
- **Visual check:** a fresh-start run on public datasets only (COCO, license-checked Open
  Images); never a private dataset or deployment detail in a screenshot.
- GPU 1 is reserved for other projects; do not target it in training-form tests or fixtures.

## Chunk-load recovery

A failed module chunk (flaky network, a deploy that replaced hashed chunks) is detected by
`isChunkLoadError` (`src/lib/chunkRecovery.ts`) in `hooks.client.ts` (`handleError` and
`vite:preloadError`): one `location.reload()` guarded by a `sessionStorage` timestamp
(`cropwright.chunkReloadAt`, 30 s; unreadable storage fails closed), then `+error.svelte`.
`kit.version.pollInterval` is 60 s, the root layout shows a "new version available" banner, and
`nginx.conf` serves `/_app/version.json` with `no-cache`. Tests: `chunkRecovery.test.ts`,
`e2e/stubbed/test_chunk_recovery.py`.

## Deployment

The image needs the generated `contracts/ts` (outside the `frontend/` context), passed as the named build
context `contracts` (`docker build --build-context contracts=contracts ...`, compose `additional_contexts`).
The image is built from `frontend/Dockerfile` by the root compose `cropwright` profile
(`deploy/compose/docker-compose.dev.yml` builds from source) and published by the repository's
`scripts/release/build_and_publish.sh`. nginx proxies `/curation/*` to
`API_UPSTREAM`, runs as a non-root user and listens on 8080 inside the container. In
gateway mode it proxies the sub-paths in `OP_GATEWAY_SUBPATHS`. Docs are served by the
repository `docs-site/` (Cropwright section in `docs-site/docs/cropwright/`).

## Documentation and changelog discipline

Enforced by CI (`.github/workflows/frontend.yml`, `changelog` job):

- A push or PR that changes `frontend/src/` or `frontend/scripts/` must also touch
  `frontend/CHANGELOG.md` with an entry under `## [Unreleased]` (Keep a Changelog). One
  consolidated entry per batch is fine.
- `[skip-changelog]` in the last commit message is for a change with no user-facing or
  architectural effect (a test-only fixture tweak, a typo). Do not use it to avoid a real entry.
- An architecture-level change (new route, renamed core mechanism, new slot capability,
  cross-repo contract change) also updates this file in the same push. Keep this file under
  400 lines (a repository guard enforces it): rules and orientation, never history.
- A non-trivial change leaves a plan under the repository's `docs/design/`.
- Code comments say why, not what. No wave, round or work-package ids.

## Known constraints

- Use `svelte-dnd-action` (pointer-based) only; never HTML5 DnD.
- Never fetch full-resolution images in grids.
- The frontend never holds a copy of the wire contract; it reads `contracts/`.
- Do not split large files here unless the task is a split; see `CONTRIBUTING.md`
  "Guards and baselines" for the file-size ratchet.
