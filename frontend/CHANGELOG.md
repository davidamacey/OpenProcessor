# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-17

### Added

- A photo's item shows the outline of a rotated box and what a crop classifier suggested, with its confidence.
- The reprocess choices include rotated boxes and classification.
- The auto-label loop run view has a review screen and a metrics block. **Review the labels** opens the verify queue (the loop's label with its class: Accept, Correct, No class fits, Skip) and the blind audit (never a class); answers are sent in batches with the served time and the time the person was looking, which stops while the tab is hidden; a locked item shows the refusal and is not counted. The metrics show labels per hour, VLM crops per label, the audit agreement, the precision against a person with its Wilson range and the review minutes per 100 labels, or "not measured yet". The loop wire types are pinned to the contract by `assistLoopContract.test.ts`.
- Settings now has Email and Groups under Account (`/account?tab=email`, `/account?tab=groups`) and, for an administrator, Remote access (`/admin/remote-access`): the sharing email choices, the groups of people an album is shared with, and the server's remote-access checks.

- The VLM endpoint form offers the served setting "Crops in a labeling call": one image per crop, or a contact sheet of four.
- **Models** (Settings, Administration; it replaces the "Add a detector" page) lists every model of the server with what it is for, the stages that use it, its state and card memory, and a switch that turns it on or off, beside a bar of the card's memory. A model that cannot be turned off says why. **Add a detector** is a button on the same screen, and an uploaded or trained detector has **Use in processing**, which opens the ingest profile of the chosen library or project with that detector picked.
- Albums in your own order can select all, select a Shift range and use the favorite, trash and flag keys.
- Reconnecting a CalDAV calendar fills in the server and user name, and the person picker can be searched.
- The Jobs page shows how many videos are waiting to be analyzed and about how long is left.
- Calendar: connect and reconnect a CalDAV account (Reconnect opened the Google dialog before), see the reason a
  calendar stopped syncing in words, and link, change or remove the person of a birthday.
- Memories: make a memory from words you type. Print and book documents can be deleted, after asking.
- A hand-made album in "The order I set" has **Arrange**, which moves its photos one place at a time.
- A phone on the Phones page shows **Backing up N of M** while a pass runs and **Waiting for the phone** when the pass is
  deferred, from the served pass fields; an idle phone shows nothing extra.
- **Build memories now** on the Memories page makes the library look for memories at once, shows the job's progress while it
  runs and how it ended ("Made 3 memories", or the server's refusal such as memories being switched off), and reads the lists
  again when it finishes. When a build makes nothing new (up to date, too few photos, paused, memories off) the page shows
  the sentence the server serves for that outcome.
- The library follows itself: every timeline (Photos, an album, a person, Recently added) reads again when the server says
  photos were added (`library.changed` on the project's event stream), so a phone's backup shows with no reload. The scroll
  position and the selection stay. One stream serves every screen; a burst of changes is answered by one read.
- The Phones page keeps its numbers true while it is open: it reads the phones again when the library changes and every 15 seconds
  while the tab is visible, shows **Last seen** beside the last backup, and says when a read failed so the numbers may be behind.
  The counts, the state words and the last error are the server's; nothing is added up in the page.
- The Processing page of a library has a Videos section: presets, a task list, a detector and
  class picker and a still interval picker, all read from the served video choice.
- The Videos section has a **Keep stills for labeling** switch, a note under a task no video engine here runs, the
  videos that are waiting for it and a **Run now** step for each task turned on.
- **Analyze videos again with...** on the video page and in the selection bar: Library default or chosen tasks, a second
  step that lists what the run would replace or drop, and **Analyzed with** under the player.
- Send to project counts a video as its kept stills and their objects.
- The item viewer draws the key points of a person as a skeleton over the photo and shows the **Video time** of a still
  copied from a video; the item filter has a pose chip bound to the served `has_pose` filter.
- The Models page shows an amber accuracy warning on a card whose served precision keeps less than 99% of the FP32 score,
  and says when it was not measured on this card.

### Changed

- Unused locals, parameters and unreachable code fail `svelte-check` (`noUnusedLocals`, `noUnusedParameters`, `allowUnreachableCode: false`), and `knip --production` (`knip.production.jsonc`) reports exports only specs use. Removed with them: `hasAcceptedBox`, `dominantShareTitle`, `conditionAt`, `orderOf`, `rejectKeyGlyph`, `endpointForTab`, `putBatchRegions` and `unloadRefusalConfirmMessage`'s unused model argument. The test seams `resetDeploymentSlots`, `resetDeploymentProfileLoad`, `setNavigator`, `scopeGeneration`, `PALETTE_SIZE`, `PRIMARY_NAV` and `WORKSPACE_URL_KEYS` are tagged `@internal`.

- Crop details shows the crop large, up to 1024 px, and the review of the auto-label loop shows it at 384 px from a
  1024 px picture, so small details such as a badge can be read. Both used a small thumbnail.
- The app reads the API's new names for the model server: `served_name`, `suggested_served_name`, `served_model`, the `frame_engine_*` fields, the `frame_engine` health key, model kind and detector source, and the `frame_engine_unreachable` issue code. It needs the backend of the same release. Screens say "frame engine" and "served model name" (the promote dialog is now **Promote to frame engine**).
- A refusal for a full card lists the loaded models again, each with its size and why it stays ("in use", "needed by this call"). It needs the backend of the same release, which serves them as objects.
- **Add a detector** asks what the model is for, a required line of up to 256 characters. The upload sends it as `purpose`, which the server now requires; without the field every upload from the page was refused.

### Fixed

- An export that left images out is marked in the dataset picker, and an older export is no longer shown as the latest one without saying so.
- A person's deletion is no longer offered as cancelable once the time to cancel is over, and the Users screen says what an unfinished deletion is waiting on.
- Direct upload to a bucket is no longer blocked by the page's content security policy.
- An export that had to leave images out now says how many and what to do, and is not shown as complete.
- A large export no longer shows "failed" while the server is still writing it: the web server waits ten minutes for the two export builds (it was two), and when no answer comes back the screen says the server may still be working and where the export will appear. An export that is refused no longer leaves the progress dialog saying the earlier one completed.
- The tests of the nginx configuration remove their temporary folders.
- The Detector label on the processing screen no longer spans the whole row (its press area was 22 px high, under the 24 px target); only the words are pressed.

- A Live Photo that cannot play says why in the server's own words (not "could not be played"), and pressing Live again asks
  the server again. A contract test now sends the first playback request through the real request builder and checks it
  against the served route, which fails while the route requires a `supported` list the empty first call cannot send.

- On a person's page, **Back** always goes to People, and switching between Photos and Faces replaces the history entry
  instead of adding one, so Back no longer walks through the tabs and the photos opened from them. Route tabs take a
  `replace` setting for this, and a back target an `exact` one.

- After sign-in, `/` opens the person's photo library instead of the workspace the server lists as the default: the served
  default when it is a library, else the only library, else the one this tab used last, else the project list. A person with
  no library on an install that serves the library alone is led to **Create your library** (`/projects?create=library`).

- The built-in library offers no phone pairing: its Phones page and the empty library's **Connect a phone** show the server's
  `project_reserved` refusal (no Retry, no Connect button) instead of a QR code that cannot work. A read that failed for another
  reason keeps its Retry.

- On a narrow screen the arrows of the video page stand in its bottom corners; they lay on the names of the people under
  the video.
- The region gallery shows its count once the first page is read; it said "0 / 0 listed" while it was loading.
- The bar that shows while a page loads is announced by screen readers; it lay outside every landmark and live region.
- Pictures on cluster cards, photo tiles, region tiles, the table and near-duplicate groups that a busy server refused are asked for again by themselves (after about 2 and 5 seconds) instead of staying blank.
- Review: the details panel no longer repeats the rejection reason the review pane beside it shows.
- The docs screenshot capture follows the current pages and fails a picture that shows an error page, a not-found page, the sign-in page, a document that did not load or a request its read-only guard blocked. `docs_screenshot_fixtures.py` needs no container: it uploads public photos (`--images`), and `life` makes the project the ingest and open-vocabulary pictures need.
- The docs screenshot capture signs in (`OP_LIVE_OWNER_EMAIL`, `OP_LIVE_OWNER_PASSWORD_FILE`) and trusts the install's own certificate authority (`SSL_CERT_FILE`); against an install that requires sign-in it stops with the settings to set instead of failing on 401 or capturing the sign-in screen.
- Upload: a run that could not send every file ended as "complete"; it now says how many were not sent and why, lists them and offers Retry. Files of an unsupported type are counted instead of dropped silently, the over-limit message names the limit and the file's size, the progress bar follows the bytes sent, and a library's upload speaks of photos and links to them.
- History names an act that is not finished ("In progress", or "Interrupted" when its job died part way). Undo is offered on an interrupted act, not on one still being made, and the undo key passes over the latter; before, a failed bulk act looked finished and its Undo answered that it was busy for ever.
- A smart album whose landmark is no longer in the loaded places of interest is listed with the reason in place of its count; before, it stopped the whole Smart albums list from loading.
- The lock on a crop card is announced as "Label locked": its mark has the image role that an accessible name needs.
- A video with no poster (waiting to be analyzed, analyzing, not analyzed, refused, or analyzed with no preview) shows a video mark titled with the reason and no longer asks for a picture that does not exist.
- Back from a photo to the search results or a person's faces keeps the list at the photo's place: the position is set again until the tile has stood still for a few frames, because the virtual list's own correction could land after it and leave the list a row off.
- An album's own page follows its **Photo order**: oldest first and your own order were shown newest first.
- Sharing: files sent into a shared album from a phone or computer are counted ("3 of 12 sent") and can be stopped,
  a video somebody else added shows its length, and the move buttons stay on their own tile on a narrow screen.
- The timeline keeps updating during a long import, and a failed background read keeps the photos on screen.
- A video page follows its analysis and shows the people, plates and moments when it ends; a preparation that stalls
  offers Retry instead of spinning.
- A memory video or zip started in this tab is shown again when its dialog is reopened, a failed video says why, and
  **Make video** is off, with the reason, where slideshow videos are not installed. The music list and a starter track
  say the same.
- Jobs, Health, Statistics, people, rules, exclusions, settings and sharing screens follow the jobs they start to their
  end, show why one failed and read their lists again. A report that was never run says "Not checked yet".
- A refused setting is shown beside its control, and the empty Things screens link to Jobs.
- Send to project says how many photos could not be copied.
- On a phone, Review's collapsed source strip shows the photo again: the box controls filled its 120 px and left the picture 2 px tall. They now appear when the strip is expanded.

## [0.7.0] - 2026-12-08

### Highlights

Cropwright 0.7.0 is the web app of a photo library as well as a curation workspace. The library has a timeline, albums and smart
albums, a map, people, memories, search, videos, print products, sharing, accounts and backup, and it works on a phone-width
screen. The workspace (clusters, detections, Review, Train, embedding spaces, near-duplicates) is rebuilt on the PostgreSQL
backend: every list is paged by the server's cursor and every screen reads the facts and words the server serves.

### Upgrade notes / behaviour changes

- Cropwright 0.7.0 needs the 0.7.0 backend. The app asks who is signed in before anything else and sends a person without a
  session to `/login`; the first owner is made from the one-time link printed by `./openprocessor user setup-link`.
- The shared basic-auth login in front of the container is gone, and so are its environment variables; sign-in is the account
  system of the backend (password, passkey or single sign-on).
- The workspace is one page, `/workspace`, with Clusters, Detections and Review views; Review is a view of it
  (`/workspace?view=review`), not a page of its own.
- `scripts/capture_docs_screenshots.py` is replaced for the user pages by `scripts/capture_user_screenshots.py`, which signs in as
  a demo account.

### Added

- **Library screens.** A timeline with a zoom and a tile-size slider, albums and smart albums, events and trips, stacks,
  duplicates and clean up, places and a map with GPS tracks, things, folders, metadata, statistics and a health report. A
  filmstrip photo viewer with an info panel, "What is this?", editing, marks and picks, a command palette (Ctrl+K or Cmd+K) and a
  layout that works at 430 px.
- **People and pets.** People, groups, "Often with", birth dates, choosing many faces as a gallery, "Add a face" for a face the
  detector missed, and a person's page of memories.
- **Memories and calendars.** A memory player that follows the server's motion plan, "Why this memory", calendar albums and
  suggestions with Accept and Reject, holidays picked by country, and rules that act on photos by themselves.
- **Videos.** A Videos screen, playback with captions, a search hit that opens the right frame, tracks and a video's people.
- **Print products.** A dialog that starts a photo book, calendar, prints, collage or contact sheet, with the list and export.
- **Search.** A sentence search with the words it understood, search in six languages, plate text and colours.
- **Accounts and administration.** Sign-in (password, passkey, provider), the account page (profile, sign-in, sessions, API keys),
  the Users and audit pages for an administrator, and a locked folder behind a PIN.
- **Sharing.** Share an album with people and groups, a partner's library, public links with an optional password, comments and
  likes, and uploads into a shared album; a share link's page is its own page with no app chrome.
- **Backup.** The Backup page: places, schedules, restore points, checks and a restore with the server's reason when a button is off.
- **Workspace.** Clusters and Detections with the server's queues and classes, label operations with undo (Z), Review queues,
  Train with cohorts and a preflight, Embedding spaces, Near-duplicates levels and runs, Data quality, Projects with exact counts,
  and auto-label runs with pause, resume and cancel.
- `scripts/capture_user_screenshots.py` takes the signed-in app screenshots for the docs-site user pages as WebP at 1440 px, plus
  430 px for the pages with a phone layout.

### Changed

- Every grid pages by the server's `next_cursor`, and long lists draw only the rows near the screen.
- Tile sizes and other interface preferences are kept by the server for every device, not in the browser.
- Dates, times and numbers follow the person's locale; user-visible text is US English.
- Screens switch layout on the width of their pane, and touch controls are at least 44 px.
- The event streams resume from `Last-Event-ID` after a reconnect; a failed network call says the server could not be reached.

### Removed

- The dedup threshold of the exports, the region-cluster, refine and status calls, and the screens that used them.
- The path of a photo on the server is no longer shown in the item panel.

### Fixed

- The Projects page header has the account menu, so a member there can reach the account; it is the same component the other pages use.
- A member no longer sends `GET /curation/projects/<default slug>` on every page, a 404 and a console error each time. The project list reads
  the served default project by slug only when the served list is a partial page that lacks it; a complete list without it means the person has no access.
- A member who opens the Backup screen by address no longer sees a blank "Library section" select on a phone. The sidebar and the select
  keep the entry of an administrator screen the member is on, so both name where they are; the page says only an administrator manages backups.
- Add to album in the bulk bar: a dialog with a searchable list of your albums, or a new album by name.
- The Backup screen and its sidebar entry are for administrators; a member who opens the address sees "Only an administrator can manage backups".

- Controls that did nothing when pressed in a state with nothing to do, and controls below the 24 px pointer target.
- Opening a drill-down and going back keeps the search query, the grid position and the selection.
- A thumbnail on the first screen of a grid is fetched at once.
- Emptying the trash counts the videos in it, and a video still being analysed no longer says nobody was found in it.

## [0.6.0] - 2026-10-16

### Highlights

Cropwright 0.6.0 adds **Assist…** (send a crop, a box, a selection, a cluster or a sub-cluster to the VLM, review the proposed label and apply it explicitly), a bulk-ingest panel with Preview, a sources panel for S3 buckets and watched folders, detection-only ingest settings, and a tidier, split-by-concern codebase with one accessible dialog component.

### Upgrade notes / behaviour changes

- The container reads `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (were `CROPWRIGHT_*`); a container started with an old name set exits with the new name in the message. `OP_CROPWRIGHT_IMAGE`, `_BIND_ADDRESS` and `_PORT` are the compose-side names.
- The "Run VLM on cluster" dialog and the cluster page's "Run VLM" are replaced by **Assist…**, which needs a backend with `/assist/runs` (0.6.0).
- `scripts/capture_docs_screenshots.py` requires `--public-projects`.

### Added

- The sub-cluster tabs on the cluster page list the ids the server serves on the cluster card (`subcluster_ids`), so a sub-cluster whose members are not on the loaded page still has its tab. The assist dialog has an **Agreement needed** field (`min_agreement`) for a cluster classify run: the server's default shown, the contract's 0.5 to 1.0 range.

- The audit queue shows, on each drawn crop, the machine label and its source the crop carried when it was drawn (`audit_label_name`, `audit_label_source`, now on the item wire, #166).

- **Assist…** on the cluster page (the cluster or the open sub-cluster, or the selected crops), on one crop's details
  panel, on one box in `/review`, and on Matching items (a filter): a dialog that posts one assist run
  (`POST {prefix}/assist/runs`). It offers what the VLM sees (selected, all members, a seeded representative sample with
  size, seed and spread), the actions (classify, attributes, verify, segment, with the segmenter's verify choice), the
  VLM endpoint (with the external-endpoint acknowledgement) and the prompt pack. Each change re-asks the server for a dry
  run and shows its counts (members sent, estimated VLM calls, strata, what was left out, the endpoint and pack pinned) or
  its refusal verbatim; Start run stays disabled on a refusal. The run is followed to its end, including `waiting_region`
  for a segment run, with the served result counts; Cancel run stops it.

- The newest label proposal for the viewed cluster or sub-cluster is a folded line above the grid and opens a proposal
  card: the proposed class, the agreement and gate, the votes, new-class names (with Add class…), attribute suggestions
  marked "not labels", a stale banner from the served `scope_now`, and **Apply {class} to {N} members**, the explicit
  button, with the server's dry-run count first. The backend's `scope_changed` and `class_not_in_registry` refusals are
  shown as served, and the override is offered only after the refusal.

- Attribute chips (`assist.attributes`, per box `assist.boxes`) on the crop card, the details panel and `/review`, dashed
  and labelled "VLM suggests"; "VLM said: {class}" when the VLM's answer differs from the item's class.

- The VLM scope panel on Settings has a **Region verification** choice (`region_verify`: verify with the VLM, or accept
  without a VLM).

- Wire types `types_assist.ts`, `api_assist.ts` and the contract test `assistContract.test.ts`; the item wire's `assist`
  object; `cluster_subid` on the item filter and the reprocess filter; `assist` and `attributes` in the pack test calls.

- The ingest-policy page offers the `none` embedding mode (detection only: no vector of any kind) and a
  "Cluster automatically" checkbox (`clustering.automatic`), both written to the policy the backend serves.

- The Bulk ingest panel has a **Preview** button: it asks `POST /ingest/bulk/preview` what the folder or
  manifest holds and shows the served file count, bytes, extensions, image-size sample, skipped entries
  and the estimated time and index size with the measured figures behind them. A capped scan is marked
  "partial" (every figure a lower bound); pressing the button again while it scans cancels it.

- `/ingest` has a "Bulk ingest (folder or manifest)" panel, shown with the server-path ingest it sits beside: start a
  run over a folder or a manifest the backend has mounted, follow served progress (counts, speed, time left,
  seconds per stage), cancel, resume, and read the failed images with their reasons. Everything shown and every
  allowed action (`can_cancel`, `can_resume`) comes from the backend's `/ingest/bulk*` routes.

- `/ingest` has a "Sources (S3 buckets and watched folders)" panel: list, create, edit and remove sources (S3
  bucket and prefix or a server folder; poll interval, cron schedule, webhook), **Run now** and **Retry** for
  objects that gave up. Counts, trigger times, the webhook path, the last run, failures, `can_run` and the
  `blocked_reason`/`blocked_message` are served by `/ingest/sources*`; the panel renders them and refreshes after the
  served `poll_after_s`. No credential is entered or shown.

### Changed

- The sub-cluster tab asks the server for the sub-cluster (`GET /crops?cluster_subid=`) instead of filtering the loaded
  page, so a sub-cluster larger than a page is shown whole. The tab list is the sub-clusters seen while the whole cluster
  is shown.

- The dashboard's quick action links to the clusters (where Assist runs) instead of opening a "Run VLM on cluster"
  dialog.

- The docs screenshot capture (`scripts/capture_docs_screenshots.py`) now requires `--public-projects` and
  refuses any project outside that list, and refuses pages that list every project while the backend holds
  another project, so a capture can never show private data.

- **BREAKING**: the container reads `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (were `CROPWRIGHT_*`), and `docker-entrypoint.sh` exits 2 at
  start while a retired `CROPWRIGHT_*` name is still set. The browser-side `window.__CROPWRIGHT_*__`
  globals are unchanged. `.env.example` and the README drop the container-name variables only the
  removed standalone compose used.

- The oversize frontend files are split by concern, with no behavior change. `lib/api.ts` is the HTTP core and
  the calls live in `lib/api_<domain>.ts` modules (`api_errors`, `api_projects`, `api_review`, `api_clusters`,
  `api_train` and the rest); `lib/types.ts` keeps the core entities and the rest are `types_<domain>.ts`. The
  review, train, export, clusters, cluster detail and classes pages are thin pages over controllers in
  `lib/<area>/*.svelte.ts` and components in `lib/components/<area>/`; `CropMetaPanel`, `KeymapCard`,
  `TrainForm`, the slot-config parser and the slot gallery controller are split the same way, the e2e
  `conftest.py` is a set of `e2e/harness/` plugins and `capture_docs_screenshots.py` is the `docs_screenshots/`
  package. Oversize test files are split by behavior with the same test cases.

- Every dialog is the one shared `Modal` component: `role="dialog"`, `aria-modal`, an accessible name, focus
  moved in on open and trapped while open, Escape and a click on the dimmed backdrop close it, and focus returns
  to the control that opened it. The 28 hand-rolled dialogs and their `a11y_click_events_have_key_events`
  suppressions are gone; the lightboxes in the card and the embedding plot, and the keymap save and reset
  confirms, now also close on Escape and carry a name. A scan test fails on a hand-rolled dialog.

- Durations read `1h 05m`, `5m 03s` or `42s` on every panel (dashboard ETA, training ETA, auto-label elapsed and
  ETA, bulk ingest); the dashboard no longer prints minutes alone or days, and the training ETA now shows
  seconds. One byte formatter (`/projects` heap size now reads B, KB, MB, GB or TB like the combine pages) and
  one time-of-day formatter replace the copies; the bake-off run list shows its start time as UTC
  (`2026-09-24 21:13:41 UTC`) like the other served timestamps. All formatters live in `src/lib/format/`.

- The three server-event subscriptions (project events, scoped events, pipeline events) share one open,
  backoff and reconnect helper; behavior is unchanged and now covered by tests.

- The `$lib`, `$components`, `$stores` and `$contracts` import aliases are configured in `vite.config.ts` and
  `tsconfig.json` instead of the deprecated SvelteKit `alias` option; the build no longer prints the
  deprecation warning, and CI fails if it comes back.

- `frontend/CLAUDE.md` is cut from 3,104 to about 300 lines of current rules (history lives here).

- Dead code removed: 46 exports no other file used are now file-local, an unused declaration file and the `tslib`
  dev dependency are gone, and `knip` runs in CI to keep it that way.

- `ProjectCounts.images` and `.items` are `number | null` (the API serves `null` when OpenSearch could not be counted); the project list already renders `null` as an em dash.

- Work-package ids and history names are gone from comments, JSDoc and test titles in `src/` and `e2e/`,
  and the route tests under `src/routes/p/[project]/` are named by what they test (for example
  `reviewDismissedPanel`, `clusterPurityDisplay`, `servedTrainingCohorts`) instead of by the pass that
  wrote them. Same 4,575 tests; no rendered change.

- `scripts/capture_docs_screenshots.py` gains states for the sources panel and the bulk-ingest panel (idle, running, failures), the ingest
  policy page, a project with its VLM off, the audit page, a cluster page, the dataset imports list and the prompt-pack,
  region-profile and open-vocabulary lists. `scripts/docs_screenshot_fixtures.py` gains `bulk` and `vlm-off` to set up
  throwaway `cwlife-*` projects for them.

### Removed

- Standalone-repository leftovers: the release scripts (`scripts/release.sh`, `scripts/release/`,
  `scripts/release-smoke.sh`), the frontend's own compose files, pre-commit config, diagram and GIF scripts,
  and its own `SECURITY.md` and `CONTRIBUTING.md`. The Cropwright image ships through the repository's
  `scripts/release/build_and_publish.sh`; the README and docs point at the root files.

- `runVlmOnCluster`, `pollAutoLabelJob` and `getAutoLabelJobStatus`, the dashboard's "Run VLM on cluster" modal and the
  cluster page's "Run VLM" button: the backend deleted its per-cluster label route; an assist run replaces it.

### Fixed

- At narrow widths the top navigation wraps onto a second row, so Export, Models, Train, Bake-off and Settings are reachable without scrolling a clipped strip.

- The dashboard "Run VLM Labeling" action becomes a link to the Models settings ("activate a VLM first") when the backend serves the project's VLM source as `off`, instead of a ready primary button.

- Model titles on the Models page wrap instead of truncating.

- Ingest policy cost preview marks its figures as belonging to the previous policy while a new preview is computed (a large project takes seconds), instead of showing stale numbers as current.

- A project with no classes says "No classes yet" on the Classes page and "No classes in this project yet" on Export instead of "No classes match this filter" and "ingest some data first".

- Removed the internal "Plan §B4" reference from the test-holdout texts.

- At 430 px the Settings page selects (long option text) and the Review sort button no longer widen the page, and served filter fields wrap instead of overflowing when "More filters" is open.

- Review, multi-box tabs: after Tab moved to the next box, the response of the previous accept or reject re-seeded the
  controller and snapped the selection back to box 1, so a fast `R`, `Tab`, `Y` accepted the wrong box. A re-seed of
  the same crop now keeps the selection (clamped to the boxes that remain).

- Infinite-scroll grids (`createPager`) stop requesting pages after three in a row add nothing. A server whose
  `total` outruns what it serves (it still counts a crop just moved out of `/clusters/[id]`) made the scroll
  sentinel fetch pages without end.

- Stubbed e2e suite: a key pressed right after a write's response met the app before it had recorded the undo entry
  ("Nothing to undo", then a 45 s `expect_response` timeout), and a boot chunk fetched with `socket hang up` was not
  retried. The tests now wait for the app's own signal (the success toast) and the harness retries both spellings
  of a closed keep-alive socket.

- Stubbed e2e suite: the project-switch test judged "requests to the previous project" by an index into the stub's
  answered list, which counted requests sent before the switch; it now listens to the requests the page sends. The
  harness gains `E2E_CPU_THROTTLE` to run the suite as a slow runner would, and its docstring states the stability
  rules.

- `/clusters` semantic search no longer throws `each_key_duplicate` (and re-requests `/search/text` in a loop)
  when the backend serves one crop id more than once: the first, best-ranked hit per id is kept.

- At 430 px the ignore-reason menu on `/clusters/[id]` opens inside the viewport, the `/train` past-runs table keeps a
  readable Name column (the table scrolls sideways instead), and the `/clusters` error state shows no count.

- A per-box accept or reject key (`y`/`r`) pressed while the previous box write is still in flight is applied in
  order instead of being silently dropped; this was the cause of the intermittent
  `test_per_box_accept_and_reject_keys_patch_immediately_without_removing_from_queue` CI timeout.

## [0.5.0] - 2026-10-09

Cropwright joins the OpenProcessor repository as `frontend/` and from here on is versioned with
the monorepo: this release is 0.5.0, not 0.1.2, and requires OpenProcessor 0.5.0 (the earlier
standalone 0.1.x numbering ends at 0.1.1). Its image is built from `frontend/Dockerfile` by the
repository's release flow and pinned in `images.lock`.

### Added

- The served pack schema gains a `detector_hint_min_confidence_pct` row with `kind: "int"` (the optional per-item detector-name hint, 0 = off). The pack editor shows an unknown kind read-only and saves it unchanged, so the value round-trips; `PackSchemaField.kind` lists `int`.
- Gateway mode: with `OP_GATEWAY_SUBPATHS=true` the entrypoint installs
  `nginx-gateway.conf`, which proxies `/grafana/`, `/prometheus/`, `/dashboards/` and
  `/mlflow/` to the compose services (bare service names only, overridable with
  `GRAFANA_UPSTREAM`, `PROMETHEUS_UPSTREAM`, `DASHBOARDS_UPSTREAM`, `MLFLOW_UPSTREAM`),
  with the websocket upgrade for Grafana Live. No ports are hardcoded in the app.
  With the switch off those four paths answer 404 instead of the app shell, and an
  `https` `X-Forwarded-Proto` from an outer TLS proxy is kept on the gateway locations.
- Label confirmation (#119): a VLM label is a suggestion until a human validates it.
  - `/settings` has a **VLM scope** panel (`GET/PUT /vlm/policy`): the four served scopes
    (everything, uncertain only, cluster representatives, off), the knobs each scope reads
    (confidence limit, representatives per cluster, random sample fraction, crops per day),
    a save that sends the revision it read, and Reload / Keep my edits on a 409.
  - A crop card, the item detail and `/review` show the detector's own class and score
    beside a VLM-sourced label, and the label source reads "VLM suggestion",
    "Human-confirmed" or "Auto-validated" (from the served source role and the validated flag).
  - `/review` has a **Detector Disagreements** tab, offered only while `GET /review/tabs`
    serves it (label and description as served); a `?tab=detector_disagreements` link
    against a backend without it falls back to All with the usual notice.
  - `/audit` (new route and nav link): draw a stratified sample of machine-labelled crops
    (`POST /audit/start`), see the served detector and VLM precision per class with Wilson
    95% intervals and the `insufficient_sample` flag, the confusion matrix, the outcome
    counts and the queue of crops waiting for a human label (each links to `/review`).
  - `/export` says how many of the crops are validated and that only validated crops are
    exported; `/dashboard` says labels are not ground truth and names the VLM row "VLM suggestions".
- The item wire carries `detector_class_name`, `detector_class_id` and `detector_confidence` (the detector's own class, kept next to the VLM or human label); `RawCrop` and the test fixtures list them.
- The frontend moved into the OpenProcessor repository with its history (OpenProcessor #85). Its tests read the repository's generated `contracts/` directory instead of a vendored copy, and the Cropwright documentation is a section of the one docs site (`docs-site/`).

### Changed

- The region-profile body and schema no longer carry `ocr_det_model`, `ocr_det_version`,
  `ocr_det_input_size` or `ocr_det_prob_floor` (OpenProcessor #181), and `choices_from`
  no longer offers `ocr_det_models`; fixtures and the contract pin follow. The
  read-only OCR detector list in the vocabulary panel is unchanged.
- Moved to SvelteKit 3 and `@sveltejs/adapter-static` 4 on TypeScript 6. SvelteKit
  options now live in `sveltekit.options.js` and are passed to the `sveltekit()` Vite
  plugin; `svelte.config.js` is gone. `goto` options use `replace` and `reset: false`
  in place of `replaceState` and `keepFocus`.
- `projectHref` and `switchProjectHref` return `string`, which is what SvelteKit 3's
  `resolve()` accepts for a path built at run time.
- `tsconfig.json` extends `$app/tsconfig` (SvelteKit 3 no longer writes `.svelte-kit/tsconfig.json`) and
  lists its sources explicitly, so root config scripts are not type-checked.
- Dropped the `cookie` override; SvelteKit 3 depends on the fixed 2.x line.

### Fixed

- The VLM scope panel's "Cluster representatives" text no longer says the rest keep their cluster membership: a labeled representative moves to its class cluster, and the next members are not picked in its place (#192).
- The VLM scope panel's "Uncertain only" copy says what the selector does: crops whose detector confidence is below the limit or was not recorded (OpenProcessor #195).
- No page overflows horizontally at 430px (#184). The project top bar wraps to two rows below 768px (logo, project switcher, Resources and the API chip on the first, the scrolling nav strip on the second; the wordmark and breadcrumb are hidden below 640px). `/review`'s tab strip and queue counter wrap the same way, so the tabs are no longer squeezed. On `/projects` an `sr-only` table header escaped its scroll container and widened the page; the container is now positioned so it clips it. New stubbed e2e `test_narrow_viewport_430.py` asserts no horizontal overflow at 430px on every project route and `/projects`.
- nginx uses `absolute_redirect off`, so redirects no longer point at container port 8080.
- A long project display name no longer widens `/projects` at 430px (the "Open <name>" header link truncates) and the project switcher is capped at `min(16rem, 55vw)`; the 430px e2e now uses a long display name and slug (#274).
- `scripts/capture_docs_screenshots.py` no longer aborts after the first image when `--out` is outside `frontend/` (it printed the path with `relative_to`, which raised `ValueError`).

## [0.1.1] - TBD

Adopts the OpenProcessor 0.4.1 API.

### Changed

- Promote to Triton runs as a background job: the dialog follows the served
  phases (exporting, loading, building, warming), shows failures with their
  status, and re-opens on a running promote after a reload.
- Cluster cards read `label_agreement` for label quality; `purity` stays
  geometry-only.

### Added

- Proposal denylist (case-insensitive glob patterns) in the prompt-pack editor.
- Model delete shows the served reason when the model is the project's ingest
  detector (or the check is unavailable) and offers a confirmed force retry.

### Fixed

- Boxes line up with the image in the box editor and the crop detail modal.

## [0.1.0] - TBD

First public release. Cropwright takes you from raw images to a trained
detector without labeling one box at a time: clusters and a
vision-language model do the bulk labeling, you confirm at keyboard speed,
and export, training, model comparison and promotion happen in the same
app. It is the human-in-the-loop frontend for
[OpenProcessor](https://github.com/davidamacey/OpenProcessor), has no
database of its own and requires a running OpenProcessor backend.

### Added

- **Dashboard** (`/dashboard`): live dataset stats, recent labels, "Run
  Clustering Now" with stage progress, and an optional per-class VLM
  assist scope when the backend advertises a prompt pack.
- **Ingest** (`/ingest`): chunked browser upload of files and folders with
  pause, resume and cancel, duplicate pre-filtering, per-file results with
  stable error codes, an optional server-path batch mode, ingest status by
  source, a region-drain panel and a clustering handoff gated on the
  served "drained" verdict.
- **Clusters** (`/clusters`, `/clusters/[id]`): cluster cards with served
  cohesion and tiers, semantic and OCR-text search, an Ignored bucket with
  restore, an optional embedding-plot lasso, and a triage grid with
  pointer-based drag and drop, bulk operations, VLM accept/run, AHC refine,
  a strategy bar (sort, score chips, diverse overlay) and undo.
- **Review** (`/review`): keyboard-driven queues (All, Uncertainty, Model
  Disagreements, Classifier Blind Spots, New Class Proposals and a region
  tab), preset chips, served per-tab filters, deep links, served
  empty-queue reasons and a fuzzy class picker.
- **Classes** (`/classes`): add, rename, merge, deprecate and restore
  classes, per-class hotkeys with server-served reserved keys, and bulk
  resolution of VLM-proposed new classes.
- **Export** (`/export`): balance and trainability gaps, test-holdout
  freeze, YOLO export with served image/object/split counts and
  downloadable registry artifacts.
- **Train** (`/train`): preflight, launch, live progress and log, finished
  run results (test-split evaluation, lineage, MLflow link), promote to
  Triton with the served gate report, reproduce, probe predictions and a
  training-cohorts preview.
- **Bake-off** (`/bakeoff`): compare trained and baseline models on
  evaluation datasets in a model × dataset matrix with ranked and
  per-class results (present only when the backend mounts it).
- **Models** (`/models`) and **Settings** (`/settings`): inference-service
  status with gated unload (an optional model that isn't installed reads
  "optional · not installed", not a warning), deployment-wide curation
  defaults, and curation-score computation.
- **Domain-agnostic annotation slots**: the region feature is synthesized
  from the backend's served region profile; deployments can add or
  customize slots with a validated tier-2 `annotation-profiles.json`
  (examples under `examples/annotation-profiles/`).
- **Vendored API contract** (`contracts/openprocessor/`) with tests that
  fail on a backend wire rename.
- **Tests**: vitest unit and component tests, a fail-closed stubbed
  Playwright suite (`npm run test:e2e`), an env-gated read-only live tier
  (`npm run test:live`) and mutation testing (`npm run test:mutation`).
- **Docker image** `davidamacey/cropwright`, multi-arch (`linux/amd64`
  and `linux/arm64`): multi-stage build on Node 26, nginx running as
  non-root (uid 101) on port 8080 from an exact-pinned
  `nginx-unprivileged` base, runtime-configurable API prefix and
  upstream.
- **Pull-based install**: `docker-compose.yml` only pulls the published
  image, so running Cropwright needs just that file and a `.env`, no
  clone. `CROPWRIGHT_TAG` pins a version; building from source uses the
  `docker-compose.build.yml` overlay.
- **Release pipeline** (`scripts/release.sh`): staged and resumable
  (preflight, verify, build, scan, smoke, tag, publish, finish), building
  both architectures, scanning each with Trivy and smoke-testing each
  image before a single multi-arch publish with an SBOM.
- **Documentation site** (`docs-site/`, Docusaurus): quick start, a guide
  per page, configuration, operations and developer docs, interactive
  Archify architecture diagrams, a roadmap, and screenshots plus a
  walkthrough GIF captured from public sample data (COCO val2017 and Open
  Images).

### Security

- **The curation API has no authentication.** Anyone who can reach the
  Cropwright origin can label, ingest, export and train. Run it only on a
  trusted network or behind an authenticating reverse proxy; never expose
  it to the public internet. See [SECURITY.md](../SECURITY.md).
- nginx sends X-Frame-Options, X-Content-Type-Options, Referrer-Policy and
  Permissions-Policy on every response and does not reveal its version.
- The container drops all capabilities and sets `no-new-privileges` in
  the provided compose file; CI workflows run with read-only
  permissions.

[0.1.0]: https://github.com/davidamacey/OpenProcessor/releases/tag/v0.1.0
