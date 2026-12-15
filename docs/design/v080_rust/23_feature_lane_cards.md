# Plan 23: the feature lanes of the 0.8.0 finish (camera RAW, face filters in projects, tracker, sharing screens, issue work, the auto-label review, the car-wheel example, the move to a bucket, captions, the API cleanup)

Status: **plan only; nothing here is built.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e`; revised the same day
after an independent review (wave placement of F3 and F7, F13's red rule), and again the same day from the owner's
answers to plan 21 section 3: F10 and F11 (vehicle following) held and moved to plan 15 section 14; new cards F14 to
F19, A0 and A1, read at `430cd60681`. (The codes F14 and F15 of the review notes in plan 21 section 7 meant two
withdrawn drafts; they are reused here.) Master plan, order and
traceability: [21_release_finish_plan.md](21_release_finish_plan.md). Plug-in detectors have their own plan:
[22_plugin_detectors_plan.md](22_plugin_detectors_plan.md). Repo quality lanes: [24_repo_quality_plan.md](24_repo_quality_plan.md).
Paths are relative to the repository root; find code by symbol, line numbers drift. **[E]** read in the code at
`7df2d2306e`, **[P]** this plan's design, **[U]** unknown until the lane reads it.

## 1. The user's job, and why these lanes

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. The same engine runs a self-hosted photo library (faces, places, memories, sharing, phones). The owner decided
on 14 Dec 2026 that these features finish in 0.8.0: camera RAW decoding, face filters inside labeling projects, the
last two tracker cards, the three sharing settings screens linked into the app, the valid GitHub issue work, the
auto-label loop's review queue and its measured rate shown in the app (#512), the car-wheel example as an end-to-end
test (#84), the move of a local store into a bucket with a two-host run (#483), captions made in the background,
request-driven processing plans with the legacy request flags removed (#509), and a clean API surface (no unneeded
routes). Vehicle following is held until after the release (plan 15 section 14). Each card below is complete for the
lane that reads it.

Already done (verified at `7df2d2306e`, nothing to code): videos count in the shared-album "N new in album" email
(`src/services/periodic/share_notify.py` `_count` through `where_media`, commit `207368b1ab`) and "copy into my library" copies videos
(`src/services/sharing/copy.py` `_own_photos`, merge `307967bcc6`); their database rows run in the test round.

## 2. Rules for every lane

- **Worktree and branch:** `.claude/worktrees/<lane>`, branch `lane/<lane>`, from `int/v080` at the wave's base.
  Never another checkout, never push, never merge, never `git stash`.
- **Shared environments:** the main checkout's `.venv` (by absolute path), `frontend/node_modules` (linked), a per-lane
  `CARGO_TARGET_DIR` that the coordinator cleans at merge. No `pip install`, no `npm ci` in a lane.
- **Rust builds and disk:** one shared `sccache`; at most **three** lanes build Rust at the same time (plan 21 section
  5 names the Rust lanes and their slots; a lane with a Rust part does its Python part first and waits for a slot);
  builds are `-p <crate>` only, never the whole
  workspace; `df -h` on the data disk before each build, and below 250 GB free no new build starts until targets are cleaned;
  `cargo clean` of the lane's `CARGO_TARGET_DIR` at merge, in the same turn.
- **Frontend types:** library wire types are generated (`scripts/codegen/export_api_contracts.py`,
  `LIBRARY_MODEL_MODULES`, into `contracts/ts/libraryWire.ts`); other wire types are hand-written in
  `frontend/src/lib/types_*.ts` and pinned to `contracts/openapi/*.json` by a contract test in
  `frontend/src/lib/contract/`. A card says which; no unpinned hand-written wire type.
- **Commits:** one per concern, conventional (`feat(raw): ...`), hooks on, never `--no-verify`.
- **Red first:** every behaviour test is seen failing on the old code before the fix; the hand-back quotes the failing
  line. A test that never went red is not evidence.
- **Strict hooks on the whole repo are the standard** (owner, 14 Dec 2026). Every lane brief points at
  `docs/development/code_standards.md` (the one agent-facing standard, added by lane `v8-standards`), and **every
  card's light checks end with `scripts/dev/lane_check.sh` green** (added by lane `v8-standards`: both hook stages over
  every file the lane changed since its base, plus the whole-repo ratchets). A lane hands back only with it green; the
  hand-back quotes its last line. Merges into `int/v080` run the `pre-merge-commit` hook stage (added by lane
  `v8-standards`).
- **Size and start:** each lane is sized for about 4 to 6 hours (plan 21 section 5 gives each lane's hours) and starts
  as soon as the lanes its card names have merged. A card reads another lane's code only if that lane is in an
  earlier wave.
- **Tests run in rounds, never per commit or per lane:** the lane runs the light checks below and stops there; the
  coordinator merges lanes in batches, runs the offline guard tests and `pre-commit run --all-files` plus
  `pre-commit run --hook-stage pre-push --all-files` on `int/v080` after each batch (a red whole-repo hook blocks the
  next wave until one fix lane clears it), then one gate (G0) and one full
  round (R) on the merged tree of all waves, then one fix round (plan 21 sections 4 and 5). A red goes back to one fix
  lane; the next run covers the fix with everything merged since.
- **Light checks only:** unit and contract tests of the touched modules, ruff, mypy, eslint, svelte-check, clippy and
  `cargo test` of the touched crates (through `scripts/dev/native_cargo.sh`), hooks on touched files. **No database,
  compose, GPU, full suite or `--all-files` in a lane.** Database, live and GPU tests the lane writes are listed as
  **pending wave run**.
- **Names from the code:** each card's names table was read at `7df2d2306e`; the lane re-checks each with `rg` first and
  stops on a mismatch.
- **Docs first:** each card names the official pages to read for the libraries it touches; the hand-back cites them.
  No hand-rolled replacement for a library feature.
- **Start on the cleaned tree:** wave 0 cleans the repo first (plan 24 Q2d, Q3a to Q3d, Q4, Q5, Q6); the ratchets keep
  it clean. A lane adds no suppression (`noqa`, `type: ignore`, `eslint-disable`, `svelte-ignore`, `allow`) without a
  written reason on the line, and never grows a baseline.
- **Breaking changes are allowed this round** (owner, 14 Dec 2026): no deprecation period, no shim, no unused route;
  each lane hands Q9 the upgrade-note sentences for every wire change.
- **Standards:** integer keys inside, public UUIDs outside; SQL only in `src/db/repos` or `src/db/queries`; a query-plan
  test (as the app role, through `tests/db/_site_plan.py`) for every new statement; keyset paging, never `OFFSET`; no
  query per row; thin routes over services; long work in a Celery job on its routed queue; `make contracts` in the
  same commit as a wire change; frontend types from `contracts/`; served words and served option lists only; fail
  closed; class identity by name; no dead code, no shims; retired settings go to `src/config/retired_env.py`.
- **CHANGELOG:** lanes do not edit `CHANGELOG.md`. Each hand-back carries its CHANGELOG sentences and its upgrade-note
  sentences; the release-notes lane (plan 24, card Q9) writes them once.
- **Shared registries:** a few files are lists that several lanes of one wave add a line to (`src/db/table_use.py`, F14
  and F18; `tests/curation/cross_project_leak/_route_tables.py` and `_route_bodies.py`; `tests/live/_classes.py`;
  `src/routers/_access.py`). A lane only adds its own lines there, never reorders or rewrites another's, and the
  coordinator merges them hunk by hunk.
- **Migrations:** a lane that needs one writes it as the next free revision; the coordinator renumbers at merge so
  there is one Alembic head (`tests/db/test_migrations.py`).
- **Corner-cut checklist** (answer each line in the hand-back): tests written after code that never went red; features
  dropped silently; field names guessed; spec choices swapped without asking; option lists hardcoded in the frontend;
  tests bent around a bug; the same fix in two lanes; `pkill` used; docs claimed as read but not read.
- **How quality is proven, for every card:** (1) tests seen red then green; (2) the gates on touched files; (3) a review
  at merge by the coordinator against the card (Sonnet), plus an Opus review where the card says so; (4) the wave's
  full tiers on the merged tree.

## 3. Cards

### F1 Camera RAW decode in the frame engine [R2, `v8-raw-host`] (Sonnet, effort high; wave 1, 5 to 6 h, Rust slot 1)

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

### F2 RAW hybrid: the embedded preview when it is large enough, else the full decode [R3, `v8-raw-hybrid`] (Sonnet, effort high; wave 1, beside F1, 5 to 6 h, Rust slot 2)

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

### F3 Public format test set [S1, `v8-format-set`] (Sonnet, effort medium; wave 2, after F2 merges, 3 h)

- **Files it owns:** `scripts/datasets/fetch_format_set.py` (new), `scripts/datasets/manifests/format_set_v1.json`
  (new), tests under `tests/scripts/` (fake downloads, licence refusal, selection rules).
- **Read first and cite:** plan 08 section 5.1; the licence pages of each public source it lists.
- **Red first:** a row without a licence is refused; the scene rule picks the same id from a fixture annotation file;
  the RAW pick is stable for the seed; the 26 survey files carry the path `preview_serves` gives for their recorded
  sizes (imported from `src/domain/raw_formats.py`, merged by F2; no interim copy of the table).
- **Light checks:** touched pytest files, ruff, mypy, hooks on touched files.
- **Done when:** `--list-only` prints the plan; the `encode` subcommand prints the container argv and runs nothing.
- **Owed to the coordinator:** `fetch` and `encode` before the RAW wave rows (network, Docker).

### F4 Format sweep tool [S2, `v8-format-sweep`] (Sonnet, effort medium; wave 1, 3 h)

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

### F5 Memory formulas from real samples [M1, `v8-host-need-real`] (Sonnet, effort medium; wave 2, after F1 merges, 2 h, Rust slot)

- **Files it owns:** `engine/crates/frame_engine/tests/host_need.rs` (the `HOST_NEED_SAMPLES` mode only).
- **Red first:** with the variable naming a missing file, the test fails.
- **Done when:** the mode builds and is inert without the variable.
- **Pending wave run:** plan 08 section 6 (peak RSS for RAW, HEIF, AVIF, JPEG XL, JPEG 2000 at 24 to 151 MP; need
  between 1 and 1.5 times the measured peak). A red row opens plan 08's M2 card.

### F6 RAW docs [R4, `v8-raw-docs`] (Sonnet, effort medium; wave 2, after F1 and F2 merge, 2 h)

- **Files it owns:** the pages plan 08 section 4.8 names: `docs/CURATION.md`, `docs/design/photo_library/90_owner_questions.md`,
  `docs-site/docs/developer-guide/image-engine.mdx`, `docs-site/docs/developer-guide/library-memories-dev.mdx`,
  `docs-site/docs/guides/library-gallery.mdx`, `docs-site/docs/guides/library-memories.mdx`. Not `CHANGELOG.md` (its
  sentences go to the release-notes lane).
- **Checks:** `scripts/docs/check_docs_vs_code.py --only <page>` for each page; the naming-leak scan.
- **Done when:** every sentence names code that exists after F1 and F2.

### F7 Face filters inside labeling projects [CQ15, `v8-cq-workspace-faces`] (Sonnet, effort high; wave 2, after F2 merges, because it edits `ingest_gpu_decode.py` after F2, 5 to 6 h; Opus review before merge: privacy)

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

### F8 Tracker: rectangular shape buckets in the PE exporter [TK8b, `v8-trk-pe-rect-export`] (Sonnet, effort medium; wave 1, 3 h, a small Rust test in the third build slot)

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

### F9 Tracker: adopted values per class group [TK9, `v8-trk-adopt`] (Sonnet, effort medium; wave 3, after the tracker comparison C3, which runs beside waves 1 and 2; 3 h)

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

### F10 and F11 Vehicle following: held, pending after 0.8.0

The owner held vehicle following on 14 Dec 2026 (plan 21, OQ11): it ships only with his staged follow drive (row W4),
after the release. The two cards (F10 the rule, sweep, routes and settings; F11 the Following screen) are kept whole in
[15_plates_vehicles_privacy_plan.md](15_plates_vehicles_privacy_plan.md) section 14. No lane of this round touches
following; its tables (`following_alerts`, `following_alert_sightings`, `following_known`) stay as they are.

### F12 Sharing settings screens linked into the app [`v8-share-screens`] (Sonnet, effort medium; wave 1, 3 h)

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

### F13 Issue tests and database details [`v8-issue-db-tests`] (Sonnet, effort medium; wave 1, 3 to 4 h)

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


### F14 Assist-loop review queue, metrics and measured label rate: the server [#512, `v8-loop-review`] (Sonnet, effort high; wave 1, 5 h; Opus review before merge: label writes, lock rule)

Owner decision 14 Dec 2026 (plan 21, OQ2): in 0.8.0, so that the auto-labeler loop works and is shown properly. Design:
[v070_rebuild/09e_research_auto_label_assist.md](../v070_rebuild/09e_research_auto_label_assist.md) section 7.3 (the
two queues, the decision body, the metrics) and the line of section 5.4 on the `assist_loop.review_queue` event. What
exists [E]: the loop routes in `src/routers/curation/assist_loop.py` (create, list, get, nodes, members, cancel, pause,
resume, budget, rollback; its docstring: "nothing here writes a label except `rollback`"); the table
`assist_loop_reviews` (`AssistLoopReview` in `src/db/models/assist_loop.py`: `queue` in `REVIEW_QUEUES` =
`verify`, `blind_audit`; `machine_source`, `machine_class_name`, `shown_class_name`, `decision` in `REVIEW_DECISIONS` =
`accept`, `correct`, `reject`, `skip`; `human_class_name`, `served_at`, `decided_at`, `active_ms` 0 to 600,000,
`batch_size` 1 to 200, `label_op_id`, `reviewer`, `reviewer_user_key`; the checks `blind_audit_hides_class` and
`human_class_iff_accepted`; unique `uq_assist_loop_reviews_item_queue` on `(run_id, item_id, queue)`), which **nothing
writes or reads today** (`src/db/table_use.py`: "none in 0.7.0 (v0.8.0 routes)"); the pure `loop_metrics`
(`src/domain/assist_loop_metrics.py`: machine labels per wall-clock hour, crops per label, audit agreement; its docstring
says the review numbers "arrive with the review routes"); `wilson_interval` and `allocate_sample`
(`src/domain/audit_math.py`); `wilson_lower_bound` (`src/domain/loop_stats.py`); the label write `write_recorded`
(`src/services/curation/label_ops/record.py`); the lock rule `is_locked_item` (`src/domain/fold_locks.py`).

- **Routes (new, in `assist_loop.py`, so `src/routers/curation/__init__.py` is not touched):**
  `GET /curation/projects/{project}/assist/loops/{loop_id}/review?queue=verify|blind_audit&cursor=` (a keyset page;
  verify grouped by proposed class, largest propagated nodes first, then lowest agreement, with a seeded 5 % random
  share; blind audit a seeded uniform sample of the run's machine labels, at least 30 and about 1 % of written labels,
  never showing the class; the server stamps `served_at` on each item), `POST .../review` (1 to 200 decisions
  `{item_id, queue, decision, class_name, served_at, active_ms}`; accepted and corrected items written as one label
  operation through `write_recorded`; a locked item refused per item with reason `item_locked`, never overwritten; a
  decision repeated for the same `(item_id, queue)` answers the stored row, not a second one), `GET .../metrics`
  (`AssistLoopMetrics`: `labels_per_hour`, `items_labeled`, `vlm_crops_per_labeled_item`, `audit_agreement`,
  `precision_vs_human {n, agreed, estimate, wilson_low, wilson_high}` or null (blind audit only),
  `review_minutes_per_100_labels` or null, `reviewed_items`). Review minutes per 100 labels =
  `100 x sum(min(active_ms, 120 s)) / labels produced`, with `decided_at - served_at` when `active_ms` is absent.
  Access: the `member` rule of the project prefix (`src/routers/_access.py`), no new entry.
- **Files it owns:** `src/routers/curation/assist_loop.py`; `src/schemas/curation/assist_loop.py` (the review page,
  the decision body and answer, `AssistLoopMetrics`); new `src/services/curation/assist_loop/review.py` (the queues,
  the decisions) and `src/services/curation/assist_loop/service.py` (two entry points); new
  `src/db/repos/assist_loop_reviews.py` (every statement on `assist_loop_reviews`: the page, the insert with
  `ON CONFLICT (run_id, item_id, queue) DO NOTHING RETURNING`, the metric sums in one statement); the machine-label
  reads of the queues in `src/db/repos/assist_loop_record.py` (added beside `proposals`); `src/domain/assist_loop_metrics.py`
  (extended, still pure); `src/domain/assist_loop_events.py` (the `assist_loop.review_queue` event, throttled);
  `src/db/table_use.py` (the writer and reader of `assist_loop_reviews`); a migration (next free revision) only if
  the plan test shows an index is needed (for example `(run_id, queue, decided_at)`), read first from
  `engine/crates/op_db/schema/head.sql`, which today has only the unique constraint and
  `ix_assist_loop_reviews_label_op_id`; `tests/curation/cross_project_leak/_route_tables.py` and `_route_bodies.py`
  (the three routes); `contracts/` (`make contracts`); tests below.
- **Names:** as above, read at `430cd60681`; the lane re-checks each with `rg` and stops on a mismatch.
- **Read first and cite:** PostgreSQL `INSERT ... ON CONFLICT` (https://www.postgresql.org/docs/18/sql-insert.html)
  and keyset paging (https://www.postgresql.org/docs/18/queries-limit.html); the Wilson score interval as
  `audit_math.wilson_interval` implements it (its docstring source); FastAPI response models
  (https://fastapi.tiangolo.com/tutorial/response-model/); 09e sections 5.4 and 7.3.
- **Red first:** offline: the metrics function (a 125 s `active_ms` counts 120 s; a missing `active_ms` uses
  `decided_at - served_at`; no blind-audit row gives `precision_vs_human: null`); the verify order and the seeded 5 %
  share are stable for a seed; a blind-audit item carries no class; a decision body of 201 is refused 422; a locked
  item answers `item_locked` and writes nothing; a repeated decision writes one row. DB (**pending wave run**, tier
  `py-db`): new `tests/db/test_assist_loop_review_plans.py` on the pattern of `tests/db/test_assist_loop_site_plans.py`
  (`plan_of_call` and `assert_plan` of `tests/db/_site_plan.py`, as the app role, `never_scanned=('assist_loop_reviews',)`
  and the machine-label tables), one case per new statement; a route test that the decisions become one label
  operation and that another project's loop answers 404 (the cross-project leak tables).
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files.
- **Standards:** thin route over the service; SQL only in the repos; one statement per page and one for the metric
  sums (no query per item); keyset paging; the lock rule; class identity by name; served words only.
- **Done when:** the offline tests are green and the DB tests are written; the Opus review has no blocking finding.
- **Pending wave run:** the DB tests; `tests/live/test_live_assist_loop.py` extended with a review round on the fake
  VLM (decisions written, metrics answered); the **measured rate** in close-out C2 (plan 21): a budgeted loop with the
  catalog VLM of LD6 on public COCO, `GET .../metrics` read at its end (labels per hour, crops per label); the precision
  against a person and the review minutes come from the owner's one-hour blind audit in the F15 screen (owner item).
  Numbers into `docs/research/assist_loop_rate.md` (new, dated, public data only).

### F15 Assist-loop review screen and metrics in Cropwright [#512, `v8-loop-review-ui`] (Sonnet, effort medium; wave 2 after F14 merges, 4 to 5 h)

What exists [E]: the Auto-label loop panel inside the workspace VLM menu
(`frontend/src/lib/components/workspace/VlmMenu.svelte` mounts `AssistLoopPanel`), the components in
`frontend/src/lib/components/assistLoop/` (`AssistLoopPanel`, `AssistLoopStartForm`, `AssistLoopRun`,
`AssistLoopNodes`, `AssistLoopBudgetEdit`, `AssistLoopRollback`), the controller
`frontend/src/lib/assistLoop/assistLoopController.svelte.ts`, the client `frontend/src/lib/api_assistLoop.ts`, the
hand-written types `frontend/src/lib/types_assistLoop.ts` (pinned by no contract test today; only
`frontend/src/lib/contract/endpointCatalog.test.ts` checks its paths), fixtures `frontend/src/lib/test/fixtures/assistLoop.ts`,
the stubbed e2e `frontend/e2e/stubbed/test_assist_loop_panel.py`.

- **Files it owns:** new `AssistLoopReview.svelte` (the two queues: an item card with its crop, the proposed class
  for verify and none for blind audit, Accept, Correct with a class pick from the served class list, Reject, Skip;
  keyboard keys; decisions sent in batches with `served_at` and the measured `active_ms`) and `AssistLoopMetrics.svelte`
  (the served numbers with their units and the Wilson range; "not measured yet" when null) in
  `frontend/src/lib/components/assistLoop/`; `AssistLoopRun.svelte` (a Review button with the pending counts and the
  metrics block); `assistLoopController.svelte.ts`; `api_assistLoop.ts` (three calls); `types_assistLoop.ts` (the new
  types, and every existing loop type) **pinned** by a new `frontend/src/lib/contract/assistLoopContract.test.ts` to
  `contracts/openapi/curation.json`, on the pattern of `itemFilterContract.test.ts`; the fixtures; new stubbed e2e
  `frontend/e2e/stubbed/test_assist_loop_review.py` and its visual references under
  `frontend/e2e/stubbed/visual/__snapshots__/` [U: whether a test can add its own stubs or `frontend/e2e/harness/stub.py`
  needs a line; if the latter, the lane owns that line only]; `docs-site/docs/guides/auto-label-loop.mdx` (the review
  and metrics section).
- **Read first and cite:** Svelte 5 runes docs (https://svelte.dev/docs/svelte/what-are-runes); the repo's frontend
  standards in `docs/design/engineering_standards.md` (served words, Lucide icons, no emoji, `$lib` aliases).
- **Red first (vitest and stubbed e2e):** the blind-audit card never shows a class; a batch sends `served_at` as
  served and an `active_ms` that stops while the tab is hidden; an `item_locked` answer shows the server's sentence
  and keeps the item out of the count; the metrics block shows "not measured yet" for null and the Wilson range when
  set; the contract test fails when a pinned field is renamed.
- **Light checks:** `npm run check`, lint, vitest on touched files, the stubbed e2e files it adds, hooks on touched files.
- **Done when:** tests green; stubbed screenshots at desktop and 430 px viewed by the lane and reported.
- **Pending wave run:** C6 browser row on the live stack (a loop run on public COCO, ten decisions in each queue, the
  metrics block filled), desktop and 430 px.

### F16a and F16b The car-wheel example, end to end: auto-segment, label, train, compare [#84, `v8-wheel-example`, `v8-wheel-tier`] (Sonnet, effort medium; F16a wave 1, 3 to 4 h; F16b wave 2 after F16a and LD6 merge, 2 h)

Owner decision 14 Dec 2026 (plan 21, OQ5): in 0.8.0, as the end-to-end example **and** a test script of the round, on
public COCO only. Earlier work, found with `rg -il wheel` [E]: `scripts/examples/wheel_example_live.py` (creates the
`wheels` project with classes `car` and `wheel`, activates the region profile and prompt pack `vehicle_wheel`,
ingests the `make sample-coco-cars` photos in batches of 16, waits on `ingest/region_drain`, exports
`export/single_class` with `region_class_name=wheel`, `box_source=region`; it **stops at the export**);
`examples/region_profiles/vehicle_wheel.json` (SAM 3, prompt "wheel", parent class `car`, `detector_model` empty);
`examples/prompt_packs/vehicle_wheel.json`; `examples/bakeoff/vehicle_wheel/profile.json` (`class_names ["wheel"]`,
`triton_model` empty, `rank_metric` `map_50_95`); `docs-site/docs/guides/wheel-example.mdx`; the offline walk
`tests/integration/test_wheel_example_e2e.py` with `tests/integration/wheel_worker.py` (fakes at the engine, segmenter
and VLM; tier `py-db`); the Makefile target `sample-coco-cars` (60 photos, manifest
`scripts/datasets/manifests/coco_car_60.json`). No earlier run trained a wheel detector and no wheel result table
exists (the run logs in the private round folders only show the offline test). Missing: a larger pinned sample and a
held-out split, the train, promote and compare steps, the detector-leg profile, the results, the tier.

- **Steps the script runs** (one script, `wheel_example_live.py` extended, not forked): (1) fetch: train photos from
  COCO train2017 cars and a held-out set from val2017 cars (`scripts/datasets/fetch_coco_subset.py --classes car
  --licenses by --seed ... --manifest`, two new pinned manifests with ids and SHA-256: `coco_car_train_3000.json`,
  `coco_car_heldout_500.json`; `--size smoke` takes the seeded first 300 and 100); (2) the teacher: ingest the train
  photos into project `wheels`, SAM 3 boxes through the region stage, auto-confirmed by the profile's area rule and,
  when a VLM is active, verified by the prompt pack (no person in the loop: SAM 3 is the teacher); (3) export
  `export/single_class` (existing); (4) train: `train/preflight`, `train/start` with YOLO26n on that export, follow
  `train/status/{job_id}`; (5) promote: `train/promote/{job_id}`, follow its job, the model listed ready by `GET /models/`;
  (6) compare on the held-out set: the bake-off (`bakeoff/run` with a copy of `examples/bakeoff/vehicle_wheel/profile.json`
  naming the promoted model, the held-out photos labelled by SAM 3 in the same project as the evaluation set) for
  mAP50, mAP50-95 and recall against the SAM 3 boxes, and a second project whose region profile is the new
  `examples/region_profiles/vehicle_wheel_detector.json` (the detector leg, no segmenter) for images per second
  against the SAM 3 leg on the same photos; (7) write one results JSON (counts, times, the metrics, the model name,
  the manifests' hashes). Request bodies: the lane reads them from `contracts/openapi/curation.json` [U].
- **Files it owns:** `scripts/examples/wheel_example_live.py`; the two manifests under `scripts/datasets/manifests/`;
  `Makefile` (target `sample-coco-cars-full`, beside `sample-coco-cars`); new
  `examples/region_profiles/vehicle_wheel_detector.json`; `examples/bakeoff/vehicle_wheel/profile.json` (only if a
  field must change); new `tests/scripts/test_wheel_example_dry_run.py` (the offline dry run with fakes covering every
  step, red first); `scripts/test/tiers.toml` (new tier `example-wheel`) and its tier function in
  `scripts/test/lib/round_*.sh` [U: the file of the `inst` track's functions]; `scripts/test/lib/round_install.sh` only
  if the `op-r3-inst` install lacks the `segmenter` or `trainer` tier [U: the lane reads `_acceptance_flags` and the
  install's `--tiers`]; `docs-site/docs/guides/wheel-example.mdx` (the full loop, the smoke and full sizes, the results
  table form). Not `docs/PERFORMANCE.md`: the coordinator writes the full-size table in C8 from the results JSON.
- **Names:** `fetch_coco_subset.py` flags `--classes`, `--per-class`, `--licenses`, `--seed`, `--val-only`,
  `--manifest`, `--out`; routes as listed (each re-checked in `contracts/openapi/curation.json`); the auth helpers
  `add_api_key_argument`, `headers_for` (`scripts/lib/api_auth.py`).
- **Read first and cite:** the COCO terms of use and the Flickr licence names the fetcher keeps
  (https://cocodataset.org/#termsofuse); the Ultralytics train docs for the pinned version
  (https://docs.ultralytics.com/modes/train/); the repo's tier fields in the header of `scripts/test/tiers.toml`.
- **Red first:** the dry run fails when any step is skipped or reordered, when the class name changes between export,
  training, promote and the detector-leg profile (class identity by name), and when a manifest hash does not match;
  `--size smoke` picks the same ids for the same seed; the tier matrix check (`scripts/codegen/check_tier_matrix.py`)
  fails without the new tier's entry.
- **Light checks:** touched pytest files, ruff, mypy, the tier matrix check, hooks on touched files. No GPU, no stack.
- **Where it runs and what "pass" means:**
  - **Round R**, tier `example-wheel` (kind `script`, track `inst`, needs `install:op-r3-inst`, `owner-key:op-r3-inst`,
    the COCO inputs as `input:OP_EXAMPLE_COCO_CARS_DIR`; GPU 2 with the installs), `--size smoke` (300 train, 100
    held-out). **Budget 60 minutes** (expected: fetch from the host's copy 2 min, SAM 3 region stage about 5 min,
    training YOLO26n 50 epochs 15 to 25 min on an A6000, promote and engine 5 min, compare 5 min). **Pass:** every step
    ends done with no manual action from a clean project; the class is `wheel` by name at every step; the promoted
    model answers ready; held-out recall at IoU 0.5 against the SAM 3 boxes is at least 0.5 (a floor that only catches
    a broken loop: a wrong export, label map or class mapping drops it near zero); the results JSON is written. Each
    miss is a red for this lane.
  - **Close-out C8**, `--size full` (3,000 and 500): **budget 4 hours**; the numbers #84 asks for (images per second,
    GPU time, box IoU and recall of the trained detector against the SAM 3 labels on the held-out set) go into a
    `docs/PERFORMANCE.md` table and the guide. No bar beyond the issue's.
- **Split for speed:** **F16a** owns the script, the two manifests, the `Makefile` target, the detector-leg profile,
  the bake-off profile change and `tests/scripts/test_wheel_example_dry_run.py`; done when the dry run is green.
  **F16b** owns `scripts/test/tiers.toml` (the `example-wheel` entry only), the tier function, the
  `round_install.sh` change if needed, and `docs-site/docs/guides/wheel-example.mdx`; done when the tier matrix check
  passes and `scripts/docs/check_docs_vs_code.py --only docs-site/docs/guides/wheel-example.mdx` is clean. F16b reads
  F16a's merged script for the step names in the guide.

### F17a and F17b Move a local store into a bucket, and the two-host run [#483, `v8-s3-move`, `v8-s3-cli`] (Sonnet, effort high; F17a wave 1, 4 h; F17b wave 2 after F17a and LD1 merge, 4 h; Opus review of each before merge: data safety)

Owner decision 14 Dec 2026 (plan 21, OQ6): in 0.8.0. What exists [E]: the S3 backend (`src/clients/storage/s3.py`
`S3Store` on boto3 `==1.44.13` with managed transfers `TransferConfig`, `put_tree`, `fetch_tree`, `stat`, `exists`,
`list_prefix`; `s3_client_for`, `make_s3_client` in `src/clients/s3_client.py`); the routing (`RootedStore`,
`build_rooted_store` in `src/clients/storage/roots.py`: with an `s3://` store only the `store` and `incoming` roots are
in the bucket, the `store` root is a folder **or** a bucket, never both); the one setting `OP_STORAGE_URL`
(`store_is_bucket()` in `src/config/storage.py`) read by both the Python API and the Rust store (`op_storage` on
`object_store =0.14.2`, `durable.rs`); keys are relative (`src/domain/storage_keys.py`; `photos.storage_key` and the
other `*_storage_key` columns), so **no database row changes**; the local S3 server profile `s3local`; the live tiers
`py-live-s3` and `rust-s3`. Today the installer refuses a change of storage on an installed product
(`storage_resolve` in `setup-openprocessor.sh`: "the storage of an installed product cannot be switched"), and
`docs-site/docs/operations/storage.mdx` says to export, reinstall and import. Missing: the move command and a run
with two hosts.

- **The command:** `./openprocessor storage move --to s3://<bucket> [--dry-run] [--yes]` (bucket endpoint, region and
  key files as the installer's `--storage-*` options take them, written the same way to `secrets/storage_s3/`). It:
  1. refuses unless the install keeps a local store and the stack's writers are stopped (it stops them as
     `backup restore` does, and starts them after) and the bucket is unversioned (`S3Store.check_unversioned`);
  2. `--dry-run` lists the keys under the local `store` root with counts and bytes, writes nothing;
  3. copies each file to the bucket key equal to its relative path, through `S3Store` (no second S3 client); an object
     already present is skipped only when its size and its SHA-256 (recorded as object metadata by this command)
     match the source; a present object that differs stops the move (fail closed, nothing overwritten); a re-run
     resumes from what is there;
  4. verifies **every** key by reading it back and comparing its SHA-256 with the source file (an original's key is
     its own SHA-256, `store/projects/<id>/originals/<xx>/<sha256>`); S3 checksums are not enough, because a
     multipart object's SHA-256 is a composite of its parts, not the file's hash (AWS docs below);
  5. only after a clean verify switches `OP_STORAGE_URL` and its companions in `.env` and the installer state
     through the installer's own storage helpers (so `storage_resolve` agrees), and prints the old folder's path with
     the sentence that it is kept until the person removes it. A failed step leaves the install on its local store.
- **The two-host run:** two compose projects on **this host**: `op-s3-a` (API, PostgreSQL, Valkey, the frame engine
  on GPU 2, the `s3local` server) and `op-s3-b` (the jobs and curation workers, `model-export-worker` and the trainer on
  GPU 0), joined by A's compose network as an external network, each with its **own** volumes and data folder and no
  shared bind mount. Why one host: the property under test is "no shared file system; only the bucket, the database
  and the broker are shared", and separate projects with separate volumes give exactly that; this is the only machine
  with NVIDIA GPUs for the frame engine and the trainer (the Mac Studio has none; the Windows laptop has 4 GB). Steps:
  install A local, ingest public COCO, run the move, bring up B, then ingest more photos on A, train on B, export and
  promote, read the photos and the promoted model back on A. Pass: every step done; every original read on B
  byte-equal; no file of A's data folder opened by B (B has no mount of it).
- **Files it owns:** new `scripts/storage/__init__.py`, `scripts/storage/move.py` (the Python half, run through
  `dc_py_run` as `faces purge` runs `scripts.purge_face_data`); new `scripts/lib/cli_storage.sh` and its loader and
  dispatch line in `openprocessor`; the storage helpers of `setup-openprocessor.sh` it reuses (only the change that
  lets a move switch an installed product, with its refusal kept for every other change); new
  `scripts/test/two_host_s3.sh` (the run above, `--plan` prints the steps and runs nothing) and
  `docker/test/compose.second_host.yml` (B's overlay); tests `tests/scripts/test_storage_move.py` (botocore `Stubber`,
  as `tests/clients/storage/test_s3_store.py` does), `tests/installer/test_cli_storage.py`, a live test
  `tests/live/test_live_storage_move.py` (marker `live_s3`, tier `py-live-s3`, registered in `tests/live/_classes.py`);
  `docs-site/docs/operations/storage.mdx` (the move replaces "cannot be switched"; a two-host section).
- **Read first and cite:** boto3 file transfer and `TransferConfig` (https://docs.aws.amazon.com/boto3/latest/guide/s3.html),
  `upload_file` and `ExtraArgs` (https://docs.aws.amazon.com/boto3/latest/guide/s3-uploading-files.html, and
  `S3Transfer.ALLOWED_UPLOAD_ARGS` for the pinned 1.44.13); S3 object integrity and the composite checksums of
  multipart uploads (https://docs.aws.amazon.com/AmazonS3/latest/userguide/checking-object-integrity-upload.html); S3
  consistency (https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html#ConsistencyModel); the botocore
  `Stubber` docs; Docker Compose external networks (https://docs.docker.com/compose/how-tos/networking/).
- **Red first:** a differing object already in the bucket stops the move and nothing is switched; one corrupted
  read-back stops the switch; a re-run after a kill copies only what is missing; `--dry-run` writes nothing; the
  command refuses while writers run and on a versioned bucket; `.env` and the installer state change only after a clean
  verify; the installer still refuses any other storage change.
- **Light checks:** touched pytest files, ruff, mypy, shellcheck on the touched shell files, hooks on touched files.
- **Split for speed:** **F17a** owns `scripts/storage/__init__.py`, `scripts/storage/move.py` (steps 1 to 4 and the
  switch as a function that takes the env and state writers as arguments, so F17b only wires them),
  `tests/scripts/test_storage_move.py`, `tests/live/test_live_storage_move.py` and its line in `tests/live/_classes.py`;
  done when the Stubber tests of steps 1 to 4 and of the switch order are green. **F17b** owns `scripts/lib/cli_storage.sh`,
  its loader and dispatch line in `openprocessor`, the storage helper change in `setup-openprocessor.sh` (after LD1,
  which owns other functions of both files), `tests/installer/test_cli_storage.py`, `scripts/test/two_host_s3.sh`,
  `docker/test/compose.second_host.yml` and `docs-site/docs/operations/storage.mdx`; done when the installer tests
  and `two_host_s3.sh --plan` pass and the docs check is clean.
- **Done when:** both parts are green; the Opus review of each has no blocking finding.
- **Pending wave run:** the live move test in `py-live-s3`; the two-host run in close-out C2 (about 2 to 3 hours).

### F18 Photo captions made in the background [`v8-captions`] (Sonnet, effort medium; wave 1, 5 h)

Owner decision 14 Dec 2026 (plan 21, OQ10): captions are produced as a background task. Checked at `430cd60681` [E]:
no caption model and no caption job exist. `photo_state.caption` (`src/db/models/photos.py`) is the person's own text
(word search through `src/db/repos/search_copy.py`, XMP export); memory captions are templates ("a caption is never a
model's text", `src/services/library/memories/captions.py`); `library_video_captions` is a video subtitle-track job,
not a model; "What is this?" (`src/services/library/lookup.py`, job `library_lookup` on the interactive queue) asks the
library's VLM about one photo on demand, only when the endpoint runs on this host (`on_this_host` in
`src/services/labeling/vlm_url_policy.py`), and never keeps the answer.

- **Design [P]:** a library job `library_captions` (queue `library`, exclusive group `library_captions`, chunked and
  resumable like `library_graph_build` in `src/config/job_kinds/library_memories.py`), started by an hourly tick
  (`op.periodic.library_captions`, like `library_graph_tick` in `src/tasks/periodic.py`) only while the library's VLM
  endpoint runs on this host and the job has work; it writes one short machine caption per visible photo from the
  preview the viewer shows, in its own table `photo_machine_captions (project_id, photo_key, text, model_label,
  made_at)` (never into `photo_state.caption`: a person's caption is never overwritten, lock rule); the word-search
  copy includes it; the info panel shows it labelled as the model's; hidden, locked and excluded photos are skipped
  (`exclusion_filters`); a library setting `machine_captions` (default on, its own switch, owner rule "each feature its
  own on/off") stops the job and hides the captions; photo erasure and the purge catalogue cover the table.
- **Files it owns:** new `src/services/library/captions.py`, `src/tasks/library_captions.py`,
  `src/config/job_kinds/library_captions.py`, `src/config/task_routes/library_captions.py`, their lines in
  `src/config/job_kinds/__init__.py`, `src/config/task_routes/__init__.py` and `src/tasks/app.py`; the tick in
  `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`, `src/config/task_routes/periodic.py`; the setting in
  `src/services/library/settings.py` and `src/schemas/curation/library_create.py` (`LibrarySettings`,
  `LibrarySettingsPatch`); a migration (the table, its index by `(project_id, photo_key)`); new
  `src/db/repos/photo_machine_captions.py`; `src/db/repos/search_copy.py` (the document adds the machine caption);
  `src/services/library/photo_detail.py` and `src/schemas/curation/library_photo_detail.py` (`PhotoDetail` gains the
  caption and its model label); `src/db/table_use.py` and `src/services/erasure/catalogue.py`; `contracts/`;
  `frontend/src/lib/components/library/viewer/InfoPanel.svelte` and the library settings section [U: found beside
  `PlateTextSettings.svelte`]; docs `docs-site/docs/guides/library-settings.mdx` (the switch) and
  `docs-site/docs/guides/library-ask-and-understand.mdx` (captions in word search); tests beside each.
- **Read first and cite:** Celery beat docs (https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html); the
  vLLM OpenAI-compatible server docs for the image request the labeler already sends; PostgreSQL text search
  (https://www.postgresql.org/docs/18/textsearch-controls.html). Memory titles and captions stay templates; this
  card adds only the per-photo machine caption.
- **Red first:** with the endpoint off this host the tick queues nothing and the job writes nothing; a hidden or
  locked photo gets no caption; a person's caption is unchanged; a search for a caption word finds the photo; the
  setting off stops the job and hides captions in the detail and in search; erasure removes the row.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, vitest and svelte-check on touched
  frontend files, hooks on touched files.
- **Pending wave run:** the DB plan test `tests/db/test_photo_machine_captions_plans.py` (the page of photos without a
  caption, the write, the search document) in `py-db`; a C2 row (captions per minute with the catalog VLM on 500 public
  COCO photos, GPU 1); the C6 browser row (the info panel, desktop and 430 px).

### F19a, F19b, F19c Request-driven processing plans on `/analyze` and core `/ingest`, legacy flags removed [#509 P2 to P4, `v8-plans-analyze`, `v8-plans-ingest`, `v8-plans-bench`] (Sonnet; wave 2, after A0's list is confirmed; F19a also after F2 merges; F19a and F19b effort high, 4 to 5 h each, Opus review of F19a before merge: breaking change; F19c effort medium, 3 h)

Owner decision 14 Dec 2026 (plan 21, OQ1, replacing "later"): **break the API in 0.8.0**, no deprecation period, no
shim. The issue's owner questions are answered as it recommends: Q1 the legacy flags go in the same change; Q5 one
failed branch answers 200 with that branch `status: error` and null output, 502 only when every branch fails; Q6 a
missing dependency is refused `missing_dependency`; Q7 core ingest without `embed_frame` stores no frame vector and
near-duplicates need it. The issue's plan file no longer exists; this card is the design.

What exists [E]: P1, `src/domain/processing_plan.py` (`Branch`, `RouteKey`, `ALLOWED`, `DEFAULT`, `PlanRequest`,
`resolve`, `PlanError` reasons); the core routes already resolve a plan **inside** `src/services/engine_inference.py`
(`resolve(route, PlanRequest(asked), ...)` built from booleans) but take flags on the wire: `/analyze` and
`/analyze/batch` (`src/routers/analyze.py`: `include_embedding`, `include_face_embeddings`, `enable_ocr`;
`src/schemas/analyze.py` texts; `src/services/analyze_pipeline.py`); core ingest: the upload routes `POST /ingest` and
`POST /ingest/batch` are served by the Rust front (`engine/crates/op_ingest/src/upload/core.rs`: form fields
`detect_near_duplicates`, `enable_ocr`, `enable_detection`, `enable_faces`, `enable_clip`, `defer_heavy_ops`), carried
to Python by `src/schemas/curation/internal_ingest.py` and mapped to a stage override by
`src/services/core_ingest_adapter.py`; `POST /ingest/directory` (`src/routers/ingest/directory.py`, the same flags as
query parameters). The curation upload routes already take the stage override `StageOverride`
(`src/schemas/curation/processing.py`) and `narrow` (`src/domain/processing_choice.py`). P4 (the curation policy plan)
is the stored processing choice (`src/services/curation/processing_store.py` with `narrow`) [U: the lane confirms
from the issue's text that nothing else was meant, and the closing comment says so].

- **New wire [P]:** `/analyze` and `/analyze/batch` take `plan` (branch names from `ALLOWED['analyze']`, and
  `if_detected` per conditional branch); no plan means `DEFAULT['analyze']`, as written in P1; the answer carries a
  per-branch `status`. Core `POST /ingest`, `POST /ingest/batch` and `POST /ingest/directory` take the same
  `processing` object (a `StageOverride`) as the curation upload routes: one shape for every ingest. Removed:
  `include_embedding`, `include_face_embeddings`, `enable_ocr`, `enable_detection`, `enable_faces`, `enable_clip`,
  `detect_near_duplicates`, `defer_heavy_ops` on these routes; a request that still sends one is refused 422 naming the
  field and its replacement (the Rust front's form reader refuses unknown fields today [U: the lane confirms; if it
  ignores them, it refuses them]). `include_embedding` on `GET /query/image/{image_id}` is a response option, not a
  processing flag: it stays unless A0's list deletes the route.
- **Files it owns:** `src/routers/analyze.py`, `src/schemas/analyze.py`, `src/services/analyze_pipeline.py`,
  `src/services/engine_inference.py` (the flag-to-plan bridge goes), `src/domain/processing_plan.py` (only if a reader
  needs it; `ALLOWED` entries with no reader after the change are deleted), `src/routers/ingest/directory.py`,
  `src/schemas/ingest.py`, `src/schemas/curation/internal_ingest.py`, `src/services/core_ingest_adapter.py`; Rust
  `engine/crates/op_ingest/src/upload/core.rs` and `engine/crates/op_api/tests/front/core_ingest.rs`; the benchmark
  clients `benchmarks/ingest_benchmark.go`, `benchmarks/ingest_benchmark_batch.go`, `scripts/bench/ingest_sweep_suite.py`,
  `scripts/bench/engine_route_compare.py` and every other sender found with
  `rg -l "enable_ocr|enable_clip|enable_faces|enable_detection|include_embedding|detect_near_duplicates|defer_heavy_ops" benchmarks scripts docker tests frontend phone`;
  `Makefile` (the bench targets that pass flags); `contracts/` (`make contracts`); `docs-site/docs/api-reference/core.mdx`
  (the analyze and ingest sections); tests `tests/test_engine_routes.py`, `tests/test_core_routes_golden.py`,
  `tests/test_core_ingest_adapter.py`, `tests/routers/test_ingest_directory.py`, `tests/curation/test_ingest_stage_override.py`.
- **The paper benchmark (v0.7 against v0.8):** the product has one request shape. The bench clients send each
  version its own shape: a `--api 0.7|0.8` switch in the Go clients and the Python bench scripts maps the same
  intended work (detect, faces, OCR, frame vector) to 0.7's flags or 0.8's `plan` and `processing`. That mapping lives
  in the bench harness only, never in the product; a test pins that both shapes ask for the same branches.
- **Speed rows (#509 acceptance):** "before" on the merged tree just before F19 merges, "after" on F19's merge, both
  with the same bench client on 2,000 COCO val2017 photos on one A6000 (short rows, coordinator, GPU 2): img/s, p50 and
  p99, failed 0; an unrequested branch shows zero time in the stage timers.
- **Read first and cite:** FastAPI query and body models (https://fastapi.tiangolo.com/tutorial/body/,
  https://fastapi.tiangolo.com/tutorial/query-params-str-validations/); axum multipart for the Rust form
  (https://docs.rs/axum/latest/axum/extract/struct.Multipart.html, the pinned version); RFC 9110 on 422.
- **Red first:** each removed field sent to each route is refused 422 naming its replacement; `plan: ["faces"]` with
  faces disabled is refused `faces_disabled`; `face_embed` without `faces` is refused `missing_dependency`; one failed
  branch gives 200 with that branch's `status: error`, all failed gives 502; core ingest with `processing.embed_frame:
  false` stores no frame vector and `near_duplicates: true` with it off is refused; an unrequested branch's stage timer
  is zero; the Rust front's form test refuses `enable_ocr`.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`; `cargo test -p op_ingest` and the
  `op_api` front test through `scripts/dev/native_cargo.sh`, clippy; `go vet` on the bench clients; hooks on touched files.
- **Split for speed** (the new wire above is fixed by this card, so the three parts code against it at once):
  **F19a** owns `src/routers/analyze.py`, `src/schemas/analyze.py`, `src/services/analyze_pipeline.py`,
  `src/services/engine_inference.py`, `src/domain/processing_plan.py`, `tests/test_engine_routes.py`,
  `tests/test_core_routes_golden.py` and the analyze section of `docs-site/docs/api-reference/core.mdx`. **F19b** owns
  `engine/crates/op_ingest/src/upload/core.rs`, `engine/crates/op_api/tests/front/core_ingest.rs` (Rust slot),
  `src/schemas/curation/internal_ingest.py`, `src/services/core_ingest_adapter.py`, `src/routers/ingest/directory.py`,
  `src/schemas/ingest.py`, `tests/test_core_ingest_adapter.py`, `tests/routers/test_ingest_directory.py`,
  `tests/curation/test_ingest_stage_override.py` and the ingest section of `core.mdx`. **F19c** owns the bench clients
  (`benchmarks/ingest_benchmark.go`, `benchmarks/ingest_benchmark_batch.go`, the `scripts/bench/` senders found by
  the `rg` above), the `Makefile` bench targets and a test that both request shapes ask for the same branches. A0's
  list (merged before wave 2) removes from these parts any route A1 deletes. A1-1 edits other sections of `core.mdx`
  in the same wave; the coordinator merges that page hunk by hunk.
- **CHANGELOG and upgrade notes (handed to Q9):** each removed field with its replacement and one old and one new
  request per route.
- **Done when:** each part's red tests are green and its light checks pass; F19a's Opus review has no blocking finding.
- **Pending wave run:** `py-differential` (the v0.7 install is asked with its own shape), `py-live`, `rust-stack`; the
  speed rows.

### A0 API surface audit [`v8-api-audit`] (Opus, effort high; wave 1, first, 2 to 3 h; planning only, no code)

Owner decision 14 Dec 2026: "don't have unnecessary API endpoints, we need a clean project". Facts at `430cd60681`
[E]: `contracts/openapi/core.json` has 102 paths (110 operations), 47 of them `/v1` twins mounted by
`src/routers/v1.py` (its docstring still calls the unversioned routes "backwards compatibility"); the Rust front
serves `POST /v1/ingest` and `POST /v1/ingest/batch` (`CORE_V1_INGEST_ROUTE`, `CORE_V1_BATCH_ROUTE` in
`engine/crates/op_ingest/src/upload/mod.rs`); `contracts/openapi/curation.json` has 758 paths (875 operations) with
no `/v1` twin; `contracts/json/front_routes.json` lists the routes the Rust front answers. No client calls a `/v1` core
route: none in `frontend/src`, `phone/`, `openprocessor`, `scripts/lib/` (its `/v1` hits are the VLM's own
OpenAI-style paths) or `benchmarks/`; the `/v1` callers are tests and three docs pages.

- **Work:** list every route (both OpenAPI files, `front_routes.json`, the Rust front's own routes); for each, its
  callers in each client: Cropwright (`frontend/src`, `frontend/src/lib/contract/endpointCatalog.test.ts` already maps
  scoped calls), the phone apps (`phone/`), the CLI (`openprocessor`, `scripts/lib/`), the scripts and examples, the
  bench clients, the installer, other routes' served links; tests and docs do not count as callers. Mark each route
  keep, delete (no client, duplicate of another route, or legacy of a retired path, for example a route named for a
  search index that no longer exists [U: `/clusters/*/{index}`, `/connection_pool_info` are candidates to check, not
  verdicts]) or merge (two routes doing one job). Recommend on the `/v1` twins with evidence: one prefix only; the
  unversioned set is what every client and the whole `/curation` API use, so the default is **delete the twins** (a
  later breaking version can add a prefix to every route at once; cite Google AIP-185 on versioning,
  https://google.aip.dev/185, for the case against).
- **Output:** the delete list written into this card (route, file and handler, its tests, its docs, its contract and
  frontend type lines, and which round lane owns that file now), split into A1-1 (files no lane of waves 1 and 2 owns)
  and A1-2 (the rest, each naming the lane it waits for). A route whose file
  a running lane owns goes to A1's second part, after that lane merges. Also the routes F19 changes, so A1 deletes
  none of them and F19 rewrites none A1 deletes.
- **Read first and cite:** the FastAPI bigger-applications page (router mounting) and the repo's `src/routers/_access.py`
  rules (a deleted route leaves no access entry).
- **Done when:** the list is committed in this file and the coordinator has confirmed it (owner sees the summary in
  the round report).

### A1-1 and A1-2 API surface cleanup [`v8-api-cleanup-1`, `v8-api-cleanup-2`] (Sonnet, effort high; A1-1 wave 2 after A0, 4 to 5 h, Rust slot; A1-2 wave 3 after the lanes that owned its files, 3 h)

- **Starts after:** A1-1 after A0's list is confirmed and F14 has merged (both edit the cross-project route tables);
  A1-2 after the lanes A0's list names for its files.
- **Files it owns:** the routes, handlers, wire models and services A0's list names, and only those (A1-1: files no
  lane of waves 1 and 2 owns; A1-2: the rest); `src/routers/v1.py` and its mounting
  (`src/app/factory.py`, `src/routers/__init__.py`) if the twins go; the Rust front's `/v1` constants and routes
  (`engine/crates/op_ingest/src/upload/mod.rs`, `engine/crates/op_api/src/routes.rs`, their tests);
  `src/routers/_access.py` entries of deleted routes; `contracts/` (`make contracts`); the frontend types and contract
  tests of deleted routes; the tests and docs that name them (`tests/test_endpoints.sh`, `tests/auth/test_route_access.py`,
  `tests/differential/families.toml` (the v0.7 install is asked on its unversioned paths, which 0.7.0 also serves),
  `docs-site/docs/api-reference/core.mdx`, `docs-site/docs/getting-started/introduction.mdx`).
- **Red first:** a guard test that the served route set equals the committed list (red while a deleted route is still
  mounted); `endpointCatalog.test.ts` stays green (no frontend call to a deleted route).
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, the Rust front's tests through
  `scripts/dev/native_cargo.sh`, vitest on touched frontend files, `scripts/docs/check_docs_vs_code.py` on touched pages.
- **CHANGELOG and upgrade notes (handed to Q9):** every deleted route and what to call instead.
- **Done when:** the guard test is green on the committed list and the light checks pass.
- **Pending wave run:** `py-live`, `py-differential`, `rust-stack`, `fe-e2e`.
