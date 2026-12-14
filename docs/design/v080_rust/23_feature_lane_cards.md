# Plan 23: the feature lanes of the 0.8.0 finish (camera RAW, face filters in projects, tracker, vehicle following, sharing screens, issue work)

Status: **plan only; nothing here is built.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e`; revised the same day
after an independent review (wave placement of F3 and F7, F10's index and queue facts, F13's red rule, F14 and F15
withdrawn pending the owner). Master plan, order and
traceability: [21_release_finish_plan.md](21_release_finish_plan.md). Plug-in detectors have their own plan:
[22_plugin_detectors_plan.md](22_plugin_detectors_plan.md). Repo quality lanes: [24_repo_quality_plan.md](24_repo_quality_plan.md).
Paths are relative to the repository root; find code by symbol, line numbers drift. **[E]** read in the code at
`7df2d2306e`, **[P]** this plan's design, **[U]** unknown until the lane reads it.

## 1. The user's job, and why these lanes

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. The same engine runs a self-hosted photo library (faces, places, memories, sharing, phones). The owner decided
on 14 Dec 2026 that these features finish in 0.8.0: camera RAW decoding, face filters inside labeling projects, the
last two tracker cards, vehicle following, the three sharing settings screens linked into the app, and the valid
GitHub issue work. Each card below is complete for the lane that reads it.

Already done (verified at `7df2d2306e`, nothing to code): videos count in the shared-album "N new in album" email
(`src/services/periodic/share_notify.py` `_count` through `where_media`, commit `207368b1ab`) and "copy into my library" copies videos
(`src/services/sharing/copy.py` `_own_photos`, merge `307967bcc6`); their database rows run in the test round.

## 2. Rules for every lane

- **Worktree and branch:** `.claude/worktrees/<lane>`, branch `lane/<lane>`, from `int/v080` at the wave's base.
  Never another checkout, never push, never merge, never `git stash`.
- **Shared environments:** the main checkout's `.venv` (by absolute path), `frontend/node_modules` (linked), a per-lane
  `CARGO_TARGET_DIR` that the coordinator cleans at merge. No `pip install`, no `npm ci` in a lane.
- **Rust builds and disk:** one shared `sccache`; at most **two** lanes build Rust at the same time (the coordinator
  starts a third only when one has merged and its target was cleaned); builds are `-p <crate>` only, never the whole
  workspace; `df -h` on the data disk before each build, and below 250 GB free no new build starts until targets are cleaned;
  `cargo clean` of the lane's `CARGO_TARGET_DIR` at merge, in the same turn.
- **Frontend types:** library wire types are generated (`scripts/codegen/export_api_contracts.py`,
  `LIBRARY_MODEL_MODULES`, into `contracts/ts/libraryWire.ts`); other wire types are hand-written in
  `frontend/src/lib/types_*.ts` and pinned to `contracts/openapi/*.json` by a contract test in
  `frontend/src/lib/contract/`. A card says which; no unpinned hand-written wire type.
- **Commits:** one per concern, conventional (`feat(raw): ...`), hooks on, never `--no-verify`.
- **Red first:** every behaviour test is seen failing on the old code before the fix; the hand-back quotes the failing
  line. A test that never went red is not evidence.
- **Light checks only:** unit and contract tests of the touched modules, ruff, mypy, eslint, svelte-check, clippy and
  `cargo test` of the touched crates (through `scripts/dev/native_cargo.sh`), hooks on touched files. **No database,
  compose, GPU, full suite or `--all-files` in a lane.** Database, live and GPU tests the lane writes are listed as
  **pending wave run**.
- **Names from the code:** each card's names table was read at `7df2d2306e`; the lane re-checks each with `rg` first and
  stops on a mismatch.
- **Docs first:** each card names the official pages to read for the libraries it touches; the hand-back cites them.
  No hand-rolled replacement for a library feature.
- **Standards:** integer keys inside, public UUIDs outside; SQL only in `src/db/repos` or `src/db/queries`; a query-plan
  test (as the app role, through `tests/db/_site_plan.py`) for every new statement; keyset paging, never `OFFSET`; no
  query per row; thin routes over services; long work in a Celery job on its routed queue; `make contracts` in the
  same commit as a wire change; frontend types from `contracts/`; served words and served option lists only; fail
  closed; class identity by name; no dead code, no shims; retired settings go to `src/config/retired_env.py`.
- **CHANGELOG:** lanes do not edit `CHANGELOG.md`. Each hand-back carries its CHANGELOG sentences and its upgrade-note
  sentences; the release-notes lane (plan 24, card Q9) writes them once.
- **Migrations:** a lane that needs one writes it as the next free revision; the coordinator renumbers at merge so
  there is one Alembic head (`tests/db/test_migrations.py`).
- **Corner-cut checklist** (answer each line in the hand-back): tests written after code that never went red; features
  dropped silently; field names guessed; spec choices swapped without asking; option lists hardcoded in the frontend;
  tests bent around a bug; the same fix in two lanes; `pkill` used; docs claimed as read but not read.
- **How quality is proven, for every card:** (1) tests seen red then green; (2) the gates on touched files; (3) a review
  at merge by the coordinator against the card (Sonnet), plus an Opus review where the card says so; (4) the wave's
  full tiers on the merged tree.

## 3. Cards

### F1 Camera RAW decode in the frame engine [R2, `v8-raw-host`] (Sonnet, effort high; wave 1)

Design: [08_raw_and_formats_plan.md](08_raw_and_formats_plan.md) sections 4.2 to 4.6 and 4.11 (read them first).
Only lane R1 (the vendored LibRaw crate `engine/crates/libraw_sys`, merge `4b21ccb9ac`) is built; no crate uses it [E].

- **Files it owns:** `engine/crates/frame_engine/src/host/raw.rs` (new), `host/mod.rs` (container detection order),
  `host/need.rs`, `photo/source.rs`, `photo/host_tests.rs`, `metrics.rs`
  (`op_frame_engine_host_refusals_total{container,reason}`), `engine/crates/frame_engine/src/main.rs` (a **new**
  `host-decode` subcommand beside `health`, `self-check` and `engines` [P]),
  `engine/crates/frame_engine/Cargo.toml` (the `libraw_sys` dependency), `tests/golden_raw.rs` (new),
  `tests/golden/raw/**` (new), `tests/host_need.rs` (the committed RAW rows only), `tests/golden/metrics_families.json`;
  `engine/crates/op_config/src/formats.rs` (`decoders_of`, `upload_extensions`);
  `engine/crates/op_engine_client/src/answer/branches.rs`; `examples/formats/accepted.tsv`;
  `src/domain/accepted_formats.py`, `src/domain/decode_route.py` (route `cpu_raw`, `CPU_REASONS`; its module
  docstring says every CPU reason comes from `jpeg_header.rs`, and `cpu_raw` comes from `photo/source.rs` `decide`, so
  the docstring changes too);
  `contracts/json/frame_engine_v1.json` (generated); `scripts/codegen/frame_engine_raw_corpus.py` (new); one
  `host-decode` case under `tests/native/`; Python tests in `tests/domain/` for the above.
- **Names:** `libraw_sys` (bindings from `engine/crates/libraw_sys/src/bindings.rs`), `orient_host`, `container`,
  `decode(data, scale, memory)`, route `cpu_raw`, refusal statuses `decoder`, `corrupt`, `huge` (no new status).
- **Read first and cite:** LibRaw API pages (https://www.libraw.org/docs/API-C.html,
  https://www.libraw.org/docs/API-datastruct.html, the memory-limit and `open_buffer` sections); the bindgen
  user guide; `image` crate docs at the pinned version.
- **Red first:** plan 08 section 4.11's engine list: goldens from the tiny DNG, the orientation table, the container
  order (including the bare CISZ H.265 buffer, which is not a RAW), each refusal status, the `cpu_raw` route, the floor
  rows; a TIFF that LibRaw cannot open stays `image`.
- **Light checks:** `cargo test -p frame_engine --locked` on the touched tests, clippy, doc; `make contracts-check`;
  touched pytest files; hooks on touched files.
- **Standards:** every `unsafe` call lives in `host/raw.rs` with a `// SAFETY:` comment; memory bounded by LibRaw's
  documented raw-memory limit and `host/need.rs`; refusals fail closed with plain reasons.
- **Done when:** every section 4.11 engine test is green; `make contracts-check` is clean.
- **Pending wave run:** plan 08's F8, the fuzz smoke, the RAW coverage row (section 5.4), F1 to F7.
- **Merge order:** before F2 (plan 08 section 7).

### F2 RAW hybrid: the embedded preview when it is large enough, else the full decode [R3, `v8-raw-hybrid`] (Sonnet, effort high; wave 1, beside F1)

Design: plan 08 sections 4.7 to 4.10 and 4.11 "The hybrid".

- **Files it owns:** Python: `src/domain/raw_formats.py` (`RAW_PREVIEW_MIN_LONG_SIDE = 3000`, `preview_serves`),
  `src/domain/jpeg_markers.py` (`jpeg_size`), `src/services/curation/raw_preview.py` (`DecodeInput`, the rule, the
  no-preview fallback), `src/services/curation/ingest_gpu_decode.py` (`call_engine` passes `derived` to
  `decode_input`, the one retry with the RAW, `_raw_failure`, `_RAW_REFUSAL_KINDS`, the `_undecodable` wording),
  `src/services/engine_inference.py`, `src/services/curation/ingest_models.py` and
  `src/services/curation/bulk_ingest/source_queue.py` (`ERROR_KIND_NO_EMBEDDED_JPEG` removed),
  `src/clients/photo_path_answers.py` (`full_width`, `full_height`), the ingest step that writes `photos.width` and
  `photos.height` (found from `src/services/curation/ingest_index.py`), `src/core/metrics.py`
  (`op_raw_decode_source_total{source,reason}`); Rust: `engine/crates/op_media/src/raw_size.rs` (new),
  `op_media/src/lib.rs`, `op_media/Cargo.toml`, `op_media/tests/fixtures/exiftool/*.json` and the `pick` tests,
  `engine/crates/op_api/src/photo_path/raw_preview.rs`, `engine/crates/op_api/tests/front/photo_raw_preview.rs`,
  `scripts/codegen/check_layering.py` (the `op_media` row); scripts: `scripts/bench/library_metadata_parity.py`,
  `scripts/bench/library_picture_check.py`; tests of plan 08 section 4.11 "The hybrid".
- **Change from plan 08's card:** `requirements-test.txt` (the `rawpy` pin) is owned by lane LD2 (plan 24), which
  merges first; the coordinator installs `rawpy` into the shared `.venv` before F2 starts.
- **Names:** fallback reasons `preview_small`, `no_embedded_jpeg`, `not_a_jpeg`, `preview_aspect`, `preview_unreadable`,
  `cut_too_large`; refusal `not_a_raw`; `derived_files._render`, `call_engine`.
- **Read first and cite:** LibRaw thumbnail docs (`libraw_unpack_thumb`, thumbnail formats including
  `LIBRAW_THUMBNAIL_H265`); the rawpy docs at the pinned version (test-side second decoder only).
- **Red first:** `preview_serves` at the 3,000 px edge and each cut rule; `no_embedded_jpeg` now sends the RAW, not an
  error; the one retry; an 8,192 px whole-frame request on a 4,416 px preview sends the RAW; `developed_size` of the
  tiny DNG; the GH6, Phase One and R5 Mark II fixture rows.
- **Light checks:** the touched Rust crates' tests, clippy, doc; the touched pytest files, ruff, mypy; hooks on
  touched files.
- **Standards:** no change to photo normalisation; every reader of `photos.width` and `photos.height` listed in the
  report and checked; counters for every fallback reason.
- **Done when:** the tests are green and the reader list is in the report.
- **Pending wave run:** plan 08's F9, F10 and the three fallback rows on real public files.

### F3 Public format test set [S1, `v8-format-set`] (Sonnet, effort medium; wave 2, after F2 merges)

- **Files it owns:** `scripts/datasets/fetch_format_set.py` (new), `scripts/datasets/manifests/format_set_v1.json`
  (new), tests under `tests/scripts/` (fake downloads, licence refusal, selection rules).
- **Read first and cite:** plan 08 section 5.1; the licence pages of each public source it lists.
- **Red first:** a row without a licence is refused; the scene rule picks the same id from a fixture annotation file;
  the RAW pick is stable for the seed; the 26 survey files carry the path `preview_serves` gives for their recorded
  sizes (imported from `src/domain/raw_formats.py`, merged by F2; no interim copy of the table).
- **Light checks:** touched pytest files, ruff, mypy, hooks on touched files.
- **Done when:** `--list-only` prints the plan; the `encode` subcommand prints the container argv and runs nothing.
- **Owed to the coordinator:** `fetch` and `encode` before the RAW wave rows (network, Docker).

### F4 Format sweep tool [S2, `v8-format-sweep`] (Sonnet, effort medium; wave 1)

- **Files it owns:** `scripts/research/bench3/format_sweep.py` (new), `docker/bench/three_stacks/up.sh` and
  `docker/bench/three_stacks/config.env` (model-set option), tests under `tests/scripts/` with canned `/analyze` and
  photo-detail answers.
- **Read first and cite:** plan 08 sections 5.2 to 5.5.
- **Red first:** each bar F1 to F7, F9 and F10 fails on a planted difference (a box below IoU 0.9, a missing face,
  cosine 0.998, one OCR line changed, a signal off by 2 %, a preview at 39 dB, a RAW on the unexpected path, a
  4,416 px answer to `max_dim=8192`, a second full decode on the repeat); class identity by name (a swapped class index
  with the same name passes).
- **Light checks:** touched pytest files, shellcheck on `up.sh`, hooks on touched files.
- **Done when:** `--dry-run` against canned answers prints the report shape.
- **Pending wave run:** F1 to F7, F9, F10 on the three-stack bed.

### F5 Memory formulas from real samples [M1, `v8-host-need-real`] (Sonnet, effort medium; wave 2, after F1 merges)

- **Files it owns:** `engine/crates/frame_engine/tests/host_need.rs` (the `HOST_NEED_SAMPLES` mode only).
- **Red first:** with the variable naming a missing file, the test fails.
- **Done when:** the mode builds and is inert without the variable.
- **Pending wave run:** plan 08 section 6 (peak RSS for RAW, HEIF, AVIF, JPEG XL, JPEG 2000 at 24 to 151 MP; need
  between 1 and 1.5 times the measured peak). A red row opens plan 08's M2 card.

### F6 RAW docs [R4, `v8-raw-docs`] (Sonnet, effort medium; wave 2, after F1 and F2 merge)

- **Files it owns:** the pages plan 08 section 4.8 names: `docs/CURATION.md`, `docs/design/photo_library/90_owner_questions.md`,
  `docs-site/docs/developer-guide/image-engine.mdx`, `docs-site/docs/developer-guide/library-memories-dev.mdx`,
  `docs-site/docs/guides/library-gallery.mdx`, `docs-site/docs/guides/library-memories.mdx`. Not `CHANGELOG.md` (its
  sentences go to the release-notes lane).
- **Checks:** `scripts/docs/check_docs_vs_code.py --only <page>` for each page; the naming-leak scan.
- **Done when:** every sentence names code that exists after F1 and F2.

### F7 Face filters inside labeling projects [CQ15, `v8-cq-workspace-faces`] (Sonnet, effort high; wave 2, after F2 merges, because it edits `ingest_gpu_decode.py` after F2; Opus review before merge: privacy)

Design: [17_culling_and_photo_quality_plan.md](17_culling_and_photo_quality_plan.md) section 3.6 (the owner chose its
recommended answer to question 3 on 14 Dec 2026): a workspace stage `face_traits` with branches `faces` and
`expressions`, **no `face_embed`** (no identity vector, no person, no clustering of people), off by default, under the
deployment ceiling `OP_FACES_ENABLED`, and the faces purge covers workspace faces. Its prerequisites CQ7, CQ14 and PV3
are merged (`cd68c2259a`, `4d37d52ec0`; the switch API is `src/services/curation/stage_switches.py`).

- **Open point resolved by this plan [P]:** a workspace has no library settings, so `switches()` returns `NONE` for it
  today [E]. The workspace's opt-in **is the stored stage**: `face_traits` is in no workspace preset, so it is off until
  a person stores it in the workspace's processing choice; it is allowed only while the deployment allows `faces`
  (`deployment_allowed()`); for a workspace, `switches()` returns `Switches(allowed=deployment_allowed() & {'faces'},
  on=allowed)` so `switch_needs` keeps working, and `plates` stays off for workspaces. No new settings row. If the lane
  finds that a workspace's face rows would start a library-only job (people grouping, memories, face clustering), it
  stops and reports before coding.
- **Files it owns:** `src/domain/processing_choice.py` (`ProcessingStage` gains `face_traits`, `KIND_ALLOWED['workspace']`,
  `SWITCH_NEEDS`, `STAGE_REQUIRES`, the words in `src/domain/processing_words.py`); `src/domain/processing_plan.py`
  (`FACE_BRANCHES`, the workspace branch set without `face_embed`); `src/services/curation/stage_switches.py`
  (workspace switches); the workspace ingest write of faces [U: the workspace answer path in
  `src/services/curation/ingest_gpu_decode.py`]; `src/domain/item_filter.py` (`face_eyes: Literal['open','closed'] |
  None`, `face_smiling: bool | None`, `min_face_sharpness: float | None`); `src/db/queries/item_filter/faces.py` (new,
  registered in `FAMILIES` of `src/db/queries/item_filter/registry.py`); `src/services/curation/review_filters.py`; the
  filter wire models and `contracts/`; `src/db/repos/erasure_purges.py` (`projects_with_faces` covers workspaces);
  the review filter controls in the frontend [U: found from `frontend/src/lib/types_itemFilter.ts` and
  `frontend/src/lib/itemFilter/`; if CQ14's box filters have no control on any screen, the lane adds the box and face
  filters to the review filter panel together, from served option lists]; `docs-site/docs/guides/projects.mdx`;
  tests beside each.
- **Names:** `KIND_ALLOWED`, `SWITCH_NEEDS`, `Switches`, `NONE`, `switches`, `deployment_allowed`, `faces_enabled`,
  `ItemFilter`, `item_filter_sql`, `FAMILIES` (item filter); frontend types `frontend/src/lib/types_itemFilter.ts`,
  pinned by `frontend/src/lib/contract/itemFilterContract.test.ts` and `frontend/src/lib/itemFilter/filterKeys.contract.test.ts`
  (both extended); `projects_with_faces`, `PhotoFaceTrait`
  (`photo_face_traits`), `FaceTrait` (`src/domain/face_expressions.py`), `Face` (`faces`, `src/db/models/items.py`).
- **Membership rule:** a face belongs to an item when the face box centre lies inside the item's detection box on the
  same photo. One statement per page in `faces.py`, an index on the face rows by photo [U: the lane names the index from
  `head.sql`; a missing one is a migration with a plan test].
- **Read first and cite:** PostgreSQL docs on row security (https://www.postgresql.org/docs/18/ddl-rowsecurity.html)
  and partial indexes; the repo rules "Fail closed" and "Lock rule" in `CLAUDE.md`.
- **Red first:** a workspace plan with `face_traits` carries `faces` and `expressions` and never `face_embed`; with
  `OP_FACES_ENABLED` off a write naming `face_traits` is refused `faces_disabled` and a stored one stores nothing;
  `face_eyes='closed'` keeps only items whose face inside the box has closed eyes; `min_face_sharpness` drops a soft
  face; a face outside the box does not count; the purge lists a workspace that holds faces; no person or face
  cluster row is written for a workspace; the training export with the filter drops the filtered crops.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, vitest and svelte-check on touched
  frontend files, hooks on touched files.
- **Pending wave run:** `tests/db/test_item_filter_faces_plans.py` (each new statement as the app role); the purge
  against a seeded workspace; one ingest of public photos with faces into a workspace with the stage on, then the
  filter in the review screen (browser, desktop and 430 px).
- **Done when:** the tests are green and the Opus review has no blocking finding.

### F8 Tracker: rectangular shape buckets in the PE exporter [TK8b, `v8-trk-pe-rect-export`] (Sonnet, effort medium; wave 1)

The Rust side (TK8, `vit_rs` `(height, width)` buckets) is merged (`f466981ad2`); the exporter is square only [E].

- **Files it owns:** `export/weights/pe.py` (`parse_buckets` returns `(height, width)` pairs, `default_buckets`,
  `describe_model` checks each side against the patch size, the `spec['buckets']` written in the manifest form
  `vit_rs` reads), `export/weights/pe_numpy.py` (`expected_shapes`, `interpolate_grid` and `rope_tables` per
  `(gh, gw)` grid), their tests [U: found with `rg -l "weights.pe|pe_numpy" tests/`].
- **Names:** `parse_buckets`, `default_buckets`, `describe_model`, `expected_shapes`, `interpolate_grid`, `rope_tables`;
  Rust reader `engine/crates/vit_rs/src/arch/spec.rs` (`grid_of`, the bucket manifest form).
- **Read first and cite:** `vit_rs`'s manifest form in `spec.rs`; plan 14 card TK8 (section of
  [14_tracker_reid_plan.md](14_tracker_reid_plan.md)).
- **Red first:** `--buckets 192x256` parses to `(192, 256)`; a square `336` stays `(336, 336)` and the written manifest
  is byte-identical to today's for square buckets (guard); a 128 x 384 bucket's NumPy reference forward equals the
  PyTorch tower within the PE tolerance on a fixture computed out of tree; a side that is not a multiple of the patch
  size is refused.
- **Light checks:** touched pytest files, ruff, mypy, hooks on touched files.
- **Done when:** a written rectangular manifest is read by `vit_rs`'s spec tests (one Rust test reading a fixture
  manifest the Python side wrote, under `engine/crates/vit_rs/tests/`).
- **Pending wave run:** plan 14 rows R2b and R5 (arm A10).

### F9 Tracker: adopted values per class group [TK9, `v8-trk-adopt`] (Sonnet, effort medium; after the tracker comparison run of the close-out)

- **Starts only after** the comparison run (plan 21, step C3: replay arms A0 to A11 scored, rows R4, R5, R6) and the
  owner's answers that plan 14 section 10 names.
- **Files it owns:** `engine/crates/frame_engine/configs/tracker/default.toml` and its group files
  (`default_group.yml`, and new group files if the results adopt per-group values), `docs-site/docs/` video pages
  [U: found with `rg -l tracker docs-site/docs`], `docs/research/video_trackers.md` (dated record, numbers only for our
  own arms); the deletion of any mode, encoder path, crop geometry or rectangular bucket that plan 14 section 7.5 drops,
  with its tests (if arm A10 shows no gain anywhere, the rectangular path of F8 and TK8 is deleted).
- **Names:** `SHIPPED_PROFILES` (`engine/crates/frame_engine/src/video/wiring.rs`), `OP_VIDEO_TRACKER_PROFILE`,
  `gpu_track::profile`.
- **Red first:** the profile parse test of the adopted values (`engine/crates/gpu_track/tests/profile.rs`) and a guard
  that every shipped profile parses; deleted paths leave no reader.
- **Done when:** the shipped default equals the adopted rows; the docs state the evidence by row id.
- **Pending wave run:** the video tier with the new default (one public clip set).

### F10 Vehicle following: the rule, the sweep, routes and settings [PV6 and PV7's following half, `v8-vf-following`] (Sonnet, effort high; wave 1; Opus review before merge: new job, privacy, rule)

Owner decision 14 Dec 2026: vehicle following is **in** 0.8.0. Design: [15_plates_vehicles_privacy_plan.md](15_plates_vehicles_privacy_plan.md)
section 4.8 (tables, the rule, the camera's drives, look edges at scale, the sweep, the merge, routes) and card PV6;
the redaction of alert covers and members from card PV7. The tables `following_alerts`, `following_alert_sightings`
and `following_known` exist (migration `0082_privacy_and_video_reads`, models in `src/db/models/following.py`), with
`ix_following_alerts_recent`, `ix_following_alerts_open`, `ix_following_alerts_text`, `ix_analysis_ledger_video_done`
and `ix_video_object_tracks_seen` (`(project_id, start_utc, photo_key, track_no) WHERE start_utc IS NOT NULL`) [E,
`engine/crates/op_db/schema/head.sql`]. Only `ix_video_still_boxes_parent`, which plan 15's Q6 also names, is not in
`head.sql` [E]: the lane writes Q6, reads its plan, and adds that index in a migration (next free revision) only if the
plan test needs it. It never re-adds an index that exists.

- **Files it owns:** new `src/domain/following.py`, `src/domain/following_words.py`; `src/db/repos/following_alerts.py`
  (Q6 to Q8, Q12, the merge, known; beside `delete_memberless_alerts`); `src/db/repos/video_track_vectors.py` (the
  batch reader Q6v); new `src/services/library/following/{sweep,alerts,drives}.py`; new
  `src/services/periodic/following_tick.py`; `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`,
  `src/config/task_routes/periodic.py` (the tick, queue `periodic`); new `src/config/job_kinds/library_following.py`,
  new `src/tasks/library_following.py`, new `src/config/task_routes/library_following.py` (the sweep task routed to
  `TaskQueues.JOBS`, consumed by `jobs-worker` in every layout; the lane checks the queue lists of
  `docker-compose.yml`, `docker-compose.home.yml` and `deploy/helm/openprocessor/templates/workers.yaml` and changes
  none unless one lacks `jobs`), `src/tasks/app.py`, `src/config/job_kinds/__init__.py`,
  `src/config/task_routes/__init__.py`; `scripts/codegen/export_api_contracts.py` (`LIBRARY_MODEL_MODULES` gains the
  new schema module, so `contracts/ts/libraryWire.ts` carries the following types for F11); new `src/routers/curation/library_following.py`,
  `src/routers/curation/__init__.py` (one import line); new `src/schemas/curation/library_following.py`;
  `src/services/library/settings.py` (the `following_*` keys, bounds in `_checked`, the machine key
  `following_swept_to`); `src/schemas/curation/library_create.py` (`LibrarySettings`, `LibrarySettingsPatch`);
  `tests/curation/cross_project_leak/_route_bodies.py` (`alert_id`); the registries a new route and job touch
  [U: `src/db/table_use.py` writer names, the endpoint catalogue, the access table in `src/routers/_access.py`];
  the migration if Q6 needs one; `contracts/`; `docs-site/docs/guides/following.mdx` (new) and its entry in
  `docs-site/sidebars.ts`.
- **Names:** settings `following_enabled`, `following_min_minutes`, `following_min_km`, `following_min_episodes`,
  `following_episode_gap_s`, `following_min_places`, `following_place_separation_m`, `following_min_turns`,
  `following_look_similarity`, `following_text_max_edits`, `following_window_minutes`; job
  `library_following_sweep`, exclusive group `library_following`; `VEHICLE_CLASSES` (`src/config/library_plates.py`);
  `scipy.cluster.hierarchy.DisjointSet` (SciPy is pinned in `requirements.txt`); routes `GET {L}/following`,
  `GET {L}/following/{alert_id}`, `PUT {L}/following/{alert_id}/review`, `GET {L}/following/known`,
  `PUT {L}/following/known/{vehicle_id}`, `DELETE {L}/following/known/{vehicle_id}`; wire `FollowingAlert`;
  `delete_memberless_alerts`, `VehicleSighting`.
- **Read first and cite:** Celery beat docs (https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html); SciPy
  `DisjointSet` (https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.DisjointSet.html); the
  rapidfuzz `Levenshtein.distance` docs; NumPy `matmul` docs (the one 3,000 x 3,000 similarity product); PostgreSQL
  docs on keyset paging (https://www.postgresql.org/docs/18/queries-limit.html).
- **Red first:** plan 15 card PV6's `tests/domain/test_following.py` list (staged synthetic drive flagged; highway
  neighbour without turns flagged only at `following_min_turns = 0`; two confident different plates never merge;
  `ABD123` and `AB0123` both confident stay apart; a one-edit misread merges; a look-only group gets the look sentence;
  a known plate never flags; front and rear clips form one drive and `path_m` counts each second once);
  `tests/library/test_following_sweep.py` (late footage before the cursor is swept; plates read later re-sweep; a
  dismissed alert stays dismissed when it grows; two sweeps give one alert; memberless alerts deleted; window split
  above 20k tracks; look candidates capped at 3,000 and counted); redaction: an alert's cover and members follow the
  in-app privacy action (no text while plates are hidden; `text` and `vehicle_id` null for a look alert);
  `tests/db/test_following_plans.py` (Q6, Q6v, Q7, Q8, Q12) **pending wave run**. Synthetic data is right here: the rule
  is geometry and counting; the quality claim is row W3.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files.
- **Standards:** the sweep is a Celery job on its routed queue (no `queue=` on the decorator), one transaction per
  window, the cursor advanced after the write; settings bounded; a person's review state is never overwritten by the
  sweep (lock rule); keyset lists; no per-track query (one statement per window, one matrix product).
- **Done when:** tests green; the Opus review has no blocking finding.
- **Pending wave run:** the DB plan tests; W1 (a GPS dashcam clip pair with plates on, owner's own clips, not
  committed); W3 (look-similarity calibration on real vehicle tracks; the default `following_look_similarity` is set
  from it); W7 timings. W4 (a staged follow drive) is the owner's, later (plan 21, owner question 9).

### F11 Vehicle following screen and settings section [PV9's following half, `v8-vf-ui`] (Sonnet, effort medium; wave 2, after F10 merges)

- **Files it owns:** a Following screen in the library sidebar, a new route beside the vehicles analyst screen
  `frontend/src/routes/p/[project]/library/vehicles/+page.svelte` [U: the lane finds the sidebar list from that
  route's entry]: alert cards (cover, plate or "looks like", the
  served `why` sentences, span, distance), the detail with the drive's path and sightings (reusing
  `frontend/src/lib/components/library/vehicles/VehicleMap.svelte`), Dismiss and
  "Known vehicle" actions; the settings section for the thresholds in library Settings [U: beside the other library
  settings sections]; the client calls; vitest and stubbed e2e tests.
- **Rules:** types from `contracts/ts/libraryWire.ts` (F10 adds them); served words and served bounds only; Lucide
  icons, no emoji; `frontend/src/lib/components/privacy/RedactLayer.svelte` draws the served `redact` boxes on covers as on every other surface.
- **Red first:** the list pages by the served cursor; Dismiss sends `expected` and shows the 409 sentence on a race;
  a look alert shows no plate text; the settings form refuses out-of-bounds values with the server's words.
- **Light checks:** `npm run check`, lint, vitest on touched files, the stubbed e2e files it adds.
- **Pending wave run:** plan 15 row W6 (screens at desktop and 430 px, viewed) for Following.

### F12 Sharing settings screens linked into the app [`v8-share-screens`] (Sonnet, effort medium; wave 1)

Owner decision 14 Dec 2026: link `EmailSection`, `GroupsSection` and `RemoteAccessPage` into settings and test them
like every screen. They exist in `frontend/src/lib/components/sharing/owner/` and are imported only by
`AccountSections.test.ts` [E]; their routes exist in `contracts/openapi/curation.json`:
`/curation/account/notifications` (GET, PUT), `/curation/account/groups` (GET, POST),
`/curation/account/groups/{group_id}` (PATCH, DELETE), `/curation/account/groups/{group_id}/members` (PUT),
`/curation/server/remote_access` (GET, admin) [E].

- **Files it owns:** `frontend/src/lib/settings/accountTabs.ts` (`ACCOUNT_TABS` gains email and groups rows),
  `frontend/src/routes/account/+page.svelte` (two branches), `frontend/src/lib/settings/hubNav.ts` (`ADMIN_ITEMS` gains
  remote access; `hubCurrent` maps its path), new `frontend/src/routes/admin/remote-access/+page.svelte`,
  `frontend/knip.production.jsonc` (the `entry` pattern for the three unmounted screens is deleted: they are now
  reached from routes), tests `hubNav.test.ts`, `SettingsHub.test.ts`, `routes/account/accountPage.test.ts`, the
  stubbed e2e tests for the three screens, and their visual references under
  `frontend/e2e/stubbed/visual/__snapshots__/`.
- **Names:** `SettingsHub.svelte`, `hubGroups`, `ACCOUNT_TABS`, `ADMIN_ITEMS`, `hubCurrent`, `getNotifications`,
  `putNotifications`, `listGroups`, `getRemoteAccess` (`frontend/src/lib/api_sharing.ts`).
- **Read first and cite:** SvelteKit routing docs; the repo's frontend standards in
  `docs/design/engineering_standards.md`.
- **Red first:** the hub lists Email and Groups under the account and Remote access under admin (red today); the
  account page renders each section for its tab; a non-admin does not see Remote access and its route answers with the
  server's refusal; knip production with the entry removed reports no unused file.
- **Light checks:** `npm run check`, lint, vitest on touched files, the stubbed e2e files it adds, the knip hooks on
  touched files.
- **Done when:** screenshots at desktop and 430 px viewed by the lane (stubbed) and reported.
- **Pending wave run:** live browser rows on the test stack (send a test email through the stack's mail catcher if the
  stack has one [U], create a group, read remote access as admin).

### F13 Issue tests and database details [`v8-issue-db-tests`] (Sonnet, effort medium; wave 1)

One lane for small, test-led items that land in the database tier. Most of the behaviour is already built, so a new
test would be green on its first run: **for each test the lane plants a mutation in the code under test (for example
`author()` returning the system label, or `set_sharing` adding a project created later), runs the test offline where
it can, or states the exact failing assertion the mutation causes for a DB test, reverts the mutation, and quotes both
in the hand-back.** A DB test the wave shows red goes to this lane's follow-up.

- **#497 the config store records who changed a config** [E: `src/services/config_store/authors.py` `author()`,
  `updated_by_user_key`]. The issue asks for a save through **each** config route: prompt packs, region profiles, the
  VLM activation and ingest profiles [U: the lane lists the revisioned documents from `src/services/config_store/`]. One
  route-level test per document kind: the save stores the signed-in account's key and the revision list shows its
  public id; a machine write shows the system label.
- **#490 model sharing names its consumers** [E: `model_shares` rows set through `set_sharing`
  (`src/services/training/model_registry.py`), `require_consumers_owned`, tests `tests/promote/test_model_share_by_name.py`].
  New DB tests: a project created after a share sees nothing; a person can share only with projects they own. No
  upgrade test: 0.7.0 already wrote explicit rows (`git show v0.7.0:src/routers/curation/_models_sharing.py`, the
  consumer rows), so there is no share-all form to expand. The Cropwright sharing control (consumer pick) is a C6
  browser row.
- **VectorChord prefilter under row security** (old list 9.5): new `tests/db/test_vchord_prefilter_rls.py`: a vector
  query bound to project A never returns a row of project B, and the prefilter index is used (plan as the app role
  through `tests/db/_site_plan.py`).
- **Identical still bytes, locked-folder video, ledger stage-off row** (follow-ups of 12 Dec): DB tests that identical
  still bytes across pages map to one target photo, that a video in a locked folder is excluded like a photo, and that
  `index_items` under a project recipe does not clear a `stage_off` ledger row [U: the lane reads `src/db/repos/` for
  the three code paths first and names them in the report].
- **Files it owns:** the new test files above and their seeds under `tests/db/`, `tests/curation/` and
  `tests/promote/`; code files only in the follow-up, named then.
- **Read first and cite:** pytest docs on fixtures and markers; PostgreSQL row security
  (https://www.postgresql.org/docs/18/ddl-rowsecurity.html); the VectorChord docs on prefiltering.
- **Light checks:** ruff and mypy on the new test files; collection (`pytest --collect-only`) of each; the offline ones
  run.
- **Pending wave run:** all DB tests (tier `py-db`, run in gate G0).

### Not in this round unless the owner says yes: #509 and #512 (owner questions OQ1 and OQ2)

Both are recommended for a later release (plan 21 section 3). If the owner says yes, a short planning pass writes
full cards for wave 2 before any code. What is already known, so that pass starts from facts:

- **#509 processing plans P2 to P4** (breaking API change). The legacy flags (`enable_ocr`, `include_embedding`,
  `include_face_embeddings`, `enable_*`, `detect_near_duplicates`) are read in `src/routers/analyze.py`,
  `src/schemas/analyze.py`, `src/routers/ingest/directory.py`, `src/schemas/ingest.py`,
  `src/services/engine_inference.py` (F2's), `src/services/analyze_pipeline.py`, `src/routers/query.py`,
  `src/schemas/query.py`, `src/services/core_query.py`, `src/services/core_ingest_adapter.py`,
  `src/schemas/curation/internal_ingest.py`, Rust `engine/crates/op_ingest/src/upload/core.rs` and
  `engine/crates/op_api/tests/front/core_ingest.rs`, `benchmarks/ingest_benchmark*.go`, `Makefile`, three scripts
  under `scripts/bench/`, and `docs-site/docs/api-reference/core.mdx`; `src/domain/processing_plan.py` `resolve` is
  P1. The issue's design lives only in the issue (its plan file was deleted). Its before/after speed rows need a
  "before" measured on a commit before the change, and the paper benchmark (v0.7 against v0.8 with the same request)
  needs the old request shape on both stacks.
- **#512 assist-loop review queue and metrics.** The loop routes are in `src/routers/curation/assist_loop.py`
  (`/assist/loops`, nodes, members); the table `assist_loop_reviews` (`src/db/models/assist_loop.py`
  `AssistLoopReview`: queue, machine source, decision, active time, batch size, blind audit, human class) holds the
  review records; the measured label rate and precision need a live catalog VLM run on public COCO. New routes would go
  in `assist_loop.py` (not a new router module, so no shared `src/routers/curation/__init__.py` with F10).
