# End-to-end tests and the UX audit tooling

`stubbed/` is the CI suite (see `../CLAUDE.md`, Testing); `live/` is the read-only tier against a
real backend. `audit/` holds the UX audit's scripted checks (step A of the audit).

## Running an audit

From `frontend/`, with the e2e environment (`e2e/.venv`) and a built app. Serve it once with
`npm run build && npx vite preview --port 4173 --strictPort`, then pass `--app-url`
(or set `E2E_APP_URL`); without one each script builds and serves the app itself.

```bash
URL=http://localhost:4173
OUT=../artifacts_local/ux_audit/<chapter>_<point>
e2e/.venv/bin/python e2e/audit/collect_controls.py $OUT --app-url $URL
e2e/.venv/bin/python e2e/audit/press_controls.py   $OUT --app-url $URL
e2e/.venv/bin/python e2e/audit/collect_words.py    $OUT --app-url $URL
```

Add `--route TEXT` (repeatable) to keep only the views whose id or path contains any of the texts,
and `--jobs N` to work with N browsers at once, each on its share of the views (results come back in
view order). Every script answers requests with the stub, so no backend runs.

A whole round is one command, with no shards: it builds, serves the app once and runs the three
scripts side by side, each on `JOBS` browsers (default 4):

```bash
JOBS=4 e2e/audit/run_round.sh ../artifacts_local/ux_audit/<chapter>_<point> [ROUTE...]
```

With no ROUTE it covers every view (the `projects` screens included) and writes `controls.json`,
`presses.json` and `words.json`. Run it only when the host is quiet.

| Script                | Writes                                                           | Exits non-zero when                                                                                                                                                                                          |
| --------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `collect_controls.py` | `controls.json`, `<view>/<state>-<width>.png` at 1440 and 430 px | a control has no accessible name; an icon-only control has no tooltip; a target is under 24 px; text is clipped; the page scrolls sideways at 430 px; a console error or failed request; a route has no view |
| `press_controls.py`   | `presses.json` (1440 px)                                         | a control does nothing visible; a console error or failed request follows a press; a dialog does not close on Escape or does not return focus                                                                |
| `collect_words.py`    | `words.json`                                                     | a view would not open; a route has no view                                                                                                                                                                   |

The `loading` and `failed` states expect failed requests and are not failed for them, nor is a
state built with `expects_failures=True` (a source file that is missing on purpose).

What the scripts do not count, so that every reported failure is a finding about the product:

- `audit/baseline.py` serves the reads every project screen makes (dashboard stats, readiness,
  keymap, map, settings and preset lists) from the stubbed tests' fixtures before a view's own
  stub, so a press that opens another screen finds its reads served. A view's own `serve` wins.
- Text that is visually hidden (`sr-only`, the router announcer) is not "wider than its box", and
  a full-width area that scrolls inside its own box (a table, the filmstrip) is listed as
  `wide_containers` for the vision audit, not counted as the page scrolling sideways.
- A press on a link that opens another screen is judged by that screen having loaded; the
  requests it makes belong to that screen's own view. A control behind an open dialog is skipped
  (`skipped: covered`), not timed out.
- A landmark or group role (`region`, `navigation`, `group`, `toolbar` and the other landmarks of
  WAI-ARIA 1.2) is not pressed: MapLibre's canvas is `role=region`, a surface to pan and zoom. The
  press of a row that an earlier press has already chosen (`aria-pressed` read when it is pressed)
  is skipped as `already chosen`.
- Repeats of one kind (the cards of a list: the same role and test id, more than four of them)
  are pressed for the first three and the last; the others are recorded as
  `skipped: sampled: same kind as <audit_id>` and counted in the summary line ("N sampled"), so
  a long list does not use the view state's press budget. A descriptor made of a class name
  (`a.flex`) stands for no kind.

What the pictures show (`collect_controls.py`):

- `<state>-<width>.png` shows each scroll container in full (the window is grown to the longest
  scroller, up to 8000 px) after every image has loaded, so the end of a long list and the lower
  sections of a panel are pictured.
- The app is dark only, so there is no light-scheme picture; add one when a light theme exists.
- The 430 px pass emulates touch (`hover: none`, `pointer: coarse`), so a control shown only on
  hover is shown as on a phone.
- A state with a dialog open is pictured at the window size (the dialog is not lost in a tall page).
  A scroller longer than the window also gets `<state>-<width>-top.png` and `-end.png` at full size,
  listed under `crops`.
- `<first state>-1440-focus.png` per view: the first control that takes keyboard focus, named in
  `controls.json` under `focus`; and `<first state>-1440-focus-<n>.png`, a close picture of the focus
  ring on each of the view's main acts (primary, danger, submit; else its first content controls),
  with `ring` saying whether an outline or shadow is drawn (`focus_acts`). A main act with `ring: false` fails.
- A target's size counts a `::before`/`::after` laid over it (what a finger hits), measured by hit
  testing around the control.
- Presses: a control the page drew again (a toolbar after "Select all") is found again by role and
  name; only a control with no twin is skipped as gone.
- Extra failures: a primary or submit button under 44 px at 430, a control visible only on hover.
  A link that is most of a list row is measured as the row.

## Live mode, the route sweep and the video pictures (gate tooling)

All of this reads a running deployment and writes nothing to it.

- `collect_controls.py`, `press_controls.py` and `collect_words.py` take `--live --app-url URL`
  (or `E2E_APP_URL`). No stub: the views are every `+page.svelte` route with ids read from the
  deployment's own list routes (`fixtures/live_routes.py`); a library screen whose id cannot be read
  fails the run and is listed under `unresolved_routes` in the JSON. The owner signs
  in as `fixtures/live_auth.py` says: `OP_API_KEY`, or `OP_LIVE_SESSION_FILE` (a file holding a session
  cookie value), or `OP_LIVE_OWNER_EMAIL` plus `OP_LIVE_OWNER_PASSWORD_FILE` (a path). A key signs only the
  plain HTTP calls; a run that opens pages needs one of the two logins, with or without the key. The projects are
  `OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT` (library routes) and `OP_CROPWRIGHT_LIVE_PROJECT` (the rest),
  else the first served of each kind.
- Writes are refused in the browser before they leave (`live_views.guard_live_page`; the live
  tier's rule: GET, HEAD and the contract's read-only POSTs pass). A destructive control is therefore
  pressed only as far as its dialog, which Escape cancels; a button that acts at once is recorded as
  `blocked_writes` and counts as doing something.
- `e2e/live/test_route_sweep.py::test_every_app_route_mounts_with_real_ids` is one browser pass per
  route: it mounts, no console error, no failed request, no sideways scroll at 800 px, and axe at
  1440 and 430 px finds nothing serious or critical. Every axe finding is written to `axe.json`
  (`OP_LIVE_AXE_OUT`, else beside the pictures; one `axe-gwN.json` per worker under `-n`). The video page is not opened there: it writes when
  it opens (it asks the server for a playable version), so `live_routes.py` lists it as covered by
  the writes tier and `e2e/live/test_live_video_page.py` (marker `writes`) opens it and waits for a
  playable state.
- `e2e/live/test_seed_sweep_ids.py` (marker `writes`, run it before the sweep) makes sure the three
  documents the sweep needs a real id of exist, by name and only when missing: a smart album
  ("gate smart album") in the library project, an open-vocab set ("gate-vocab") and a region
  profile ("gate-region") in the workspace project (`fixtures/live_seeds.py`).
- `--screenshots-dir DIR` (pytest option) makes the video-on-map tests shoot the marker at the start,
  middle and end of each video into `DIR`, named by video id. The live run is
  `e2e/live/test_live_video_on_map.py` (marker `writes`: opening a video starts the media workers):
  `OP_CROPWRIGHT_LIVE_URL=... e2e/.venv/bin/python -m pytest e2e/live/test_live_video_on_map.py -m writes --screenshots-dir DIR`.

## The registry of views

`audit/states.py` lists every view and its states (`full`, `empty`, `loading`, `failed`,
`many`), each with the stub that shows it. `full` states come from `PAGES` in
`stubbed/test_a11y_axe.py`; `loading` and `failed` are derived from them. A frontend lane that
adds a screen appends a `View(...)` to `EXTRA_VIEWS` (`audit/project_views.py` holds the project and
deployment screens, `audit/confirm_views.py` the confirmations, results and busy or failed
states that follow a press on the library screens). `uncovered_routes()` lists the routes under
`src/routes/` that no view opens; each one fails the audit.

The tooling's own tests are `audit/test_*.py` (fixture pages, the view registry, the route table). They
run in the same `npm run test:e2e` as `stubbed/`: with no argument `scripts/run-e2e.mjs` runs
`e2e/stubbed` and `e2e/audit`; give targets to run others.

## Manual measurements

`scripts/bench/tile_size_perf.py` is not a test: it measures what a screen of tiles costs (tiles, images, stored
renditions and bytes) at the smallest, middle and largest tile size, and asserts nothing. It borrows this
harness (`stub`, `page`, `app_url`); its docstring has the command.

## Visual references

`stubbed/visual/` compares the browser look of the screens a person reads (processing, skip-stages, models and
its accuracy badge, plate text, faces off, video states, Analyze again with, send to project, cluster scope)
with committed pictures at 1440 and 430 px, using `pytest-playwright-visual-snapshot` (pixelmatch under
it; `assert_snapshot`). Each test reuses the stub of the behavior test of the same screen. Video frames and
spinners are masked (`looks.MOVING`). The references are in `stubbed/visual/__snapshots__/` and are taken with
this repository's pinned Chromium on Linux, drawn in software (its SwiftShader), so a graphics card or its driver changes nothing: a change that is wanted is accepted with
`--update-snapshots`, and the new pictures are looked at in the diff before they are committed. A failure
writes `actual_`, `expected_` and `diff_` pictures to `e2e/.visual-failures/`.
