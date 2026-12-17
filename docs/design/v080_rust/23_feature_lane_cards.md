# Plan 23: the feature lanes of the 0.8.0 finish (camera RAW, face filters in projects, tracker, sharing screens, issue work, the auto-label review, the car-wheel example, the move to a bucket, captions, the API cleanup)

Status: **built and merged on `int/v080`, except what the owner moved after the tag (DS1, C3 and F9, C4) and the held vehicle-following cards F10 and F11 (plan 15 section 14).** Written 14 Dec 2026 on `int/v080` at `7df2d2306e`; revised the same day
after an independent review (wave placement of F3 and F7, F13's red rule), and again the same day from the owner's
answers to plan 21 section 3: F10 and F11 (vehicle following) held and moved to plan 15 section 14; new cards F14 to
F19, A0 and A1, read at `430cd60681`. (The codes F14 and F15 of the review notes in plan 21 section 7 meant two
withdrawn drafts; they are reused here.) Reviewed a second time on 14 Dec 2026 against the code at `978724f467`
(names corrected, cards F7 and F18 split, card DS1 added, shared files ordered in section 4, every example and
measured row made a short proof on the owner's direction). Audited on 15 Dec 2026 against `8ebd5cdbe5` (plan 21
section 9): the owner's decisions of that day applied (the `/v1` twins go, uploads on every footprint), the cards
of plan 25 (the minimal env file) put into the shared-file table of section 4, revision numbers reserved, the
migration lane's one red settled. Master plan, order and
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
- **After the layout lane.** The repo layout lane (plan 26: the compose overlays into `deploy/compose/`, the
  requirements files into `requirements/`, `pytorch_models/` replaced by the model cache folder, `models/`
  pruned) merges **before wave 1**, so no card of plans 22 to 25 competes with it for the installer, the compose
  files, the `Makefile` or the requirements files. Cards written before it name the old paths: plan 26's table of
  old and new paths wins, and a moved path is not a mismatch to stop on.
- **Typed fakes, no silenced checker.** The cleanup removed the `# type: ignore` lines of the tests and a ratchet
  (`scripts/codegen/baselines/type_ignore.txt`) refuses new ones. A test that hands a stand-in to code declaring a
  real type uses the helpers of `tests/_fake_args.py` (and `tests/db/_fakes.py` in the database tier).
- **A new environment variable** gets its row in `src/config/env_catalog.toml` once card E1a of plan 25 has merged
  (before that, its `env.template` line; the coordinator writes the row at merge). After E1b, `env.template` is
  generated and holds only the starter names: no lane edits it by hand.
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
  and F18a; `tests/curation/cross_project_leak/_route_tables.py` and `_route_bodies.py`; `tests/live/_classes.py`;
  `src/routers/_access.py`; `tests/db/_schema_head.py` and `tests/db/_storage_plan.py` for lanes with a migration;
  `Dockerfile` and `release-manifest.txt` for lanes that ship a new script; `scripts/test/test_inputs.env.example`;
  `src/routers/curation/__init__.py` for a lane with a new router module; `tests/storage/test_table_use_offline.py`
  for a lane that starts using a table or column listed there; and, for the cards of plan 25,
  `src/config/env_catalog.toml`, `src/config/retired_env.py`, `scripts/lib/retired_env.sh` and
  `tests/test_env_surface.py`).
  A lane only adds its own lines there, never reorders or rewrites another's, and the coordinator merges them hunk
  by hunk. Section 4 lists every other file two lanes touch and the order.
- **Generated files:** `contracts/` (`make contracts`), `contracts/json/front_routes.json`
  (`scripts/codegen/front_routes_contract.py`), `engine/Cargo.lock` and the ratchet baselines are written by tools. A
  lane regenerates what its change needs and commits it with the change (the drift hooks require it) and never edits
  them by hand. When two lanes' generated files conflict at merge, the coordinator takes either side, reruns the tool
  on the merged tree and commits the result in the merge.
- **Migrations:** the head of wave 1's base is `0099_drop_unbuilt_research` (lane `v8-c2-schema`). Revision numbers
  are **reserved**, so two lanes never write the same file names: `0102` F18a, `0103` E2 and `0104` E8 (plan 25),
  `0105` F14 and `0106` F7a (those two only if a plan test asks for an index; an unused number stays unused). A
  lane writes its revision the way the last one was written (`0098_drop_unused_schema`: the revision file
  `src/db/migrations/versions/<number>_<name>.py`, the statements in a package `src/db/migrations/schema_<number>/`,
  an offline test `tests/storage/test_migration_<number>_<name>_offline.py`) with `down_revision` set to the head
  of its base, and sets `HEAD` in `tests/db/_schema_head.py`
  to it (the offline schema tests in `tests/storage/` read that line). There is no schema dump to
  write or to leave red (`head.sql` and `dump_schema.py` were deleted, owner decision 15 Dec 2026, plan 26 OQ-A); the
  schema reference is the models and the migrations. At merge the coordinator chains the revisions (the second to merge
  takes the first as its `down_revision`) and sets `HEAD` once (`tests/db/test_migrations.py`: one Alembic head).
- **A new table** is added the way the last one was (`photo_face_traits`, migration `0085_culling_faces_and_focus`;
  `rg -l photo_face_traits src tests --glob '!src/db/migrations/**'` lists every place it had to appear): the model in
  `src/db/models/`, row security on `project_id` in the migration, its lines in `src/db/table_use.py` and
  `src/services/erasure/catalogue.py`, a hand-written schema plan module `tests/db/_<name>_plan.py` registered in
  `tests/db/_storage_plan.py`, an offline schema test under `tests/storage/`, a seeded row in
  `tests/curation/cross_project_leak/_pg_rows.py`, and, for data made from a photo's pixels, the refresh rule in
  `src/domain/photo_refresh.py` and `src/db/repos/photo_refresh.py`.
- **What an install runs must ship:** the API image copies named folders of `scripts/` only (`Dockerfile`, target
  `api`), and an installed product gets only the files `release-manifest.txt` lists. A lane that adds a script the
  CLI runs in a container adds its `COPY` line; a new `scripts/lib/*.sh` gets its manifest line; a data file read at
  run time lives under `src/` (the `contracts/` folder is not in the Python images).
- **Every pending test names its tier.** "Pending wave run" in a card says which tier of `scripts/test/tiers.toml`
  runs each test the lane wrote (by its marker: `db` is `py-db`, `live` is `py-live` or `py-live-serial`, `live_s3`
  is `py-live-s3`, no marker is `py-offline`; Rust tests are `rust-host`, device tests `rust-gpu-device`; vitest is
  `fe-unit`, the stubbed e2e `fe-e2e`) or which coordinator row (C2, C6). A test the lane cannot place is a
  question in the hand-back, not a guess.
- **Short proofs only** (owner, 14 Dec 2026, binding): every example, training run and measured row before the tag is
  small (a public COCO subset of tens to a few hundred photos, a training run of minutes, one GPU) and passes when
  the chain completes with sane non-zero numbers. No accuracy target, no soak, no long benchmark: those are step C8
  of plan 21, after the tag. A card that seems to ask for a long run is read as the short one.
- **Corner-cut checklist** (answer each line in the hand-back): tests written after code that never went red; features
  dropped silently; field names guessed; spec choices swapped without asking; option lists hardcoded in the frontend;
  tests bent around a bug; the same fix in two lanes; `pkill` used; docs claimed as read but not read.
- **How quality is proven, for every card:** (1) tests seen red then green; (2) the gates on touched files; (3) a review
  at merge by the coordinator against the card (Sonnet), plus an Opus review where the card says so; (4) the wave's
  full tiers on the merged tree.

## 3. Cards

Every card's light checks end with `scripts/dev/lane_check.sh` green (section 2), also where the card's own list
does not repeat it; a lane with a migration hands back with the one red section 2 names.

### F1 Camera RAW decode in the frame engine [R2, `v8-raw-host`] (Sonnet, effort high; wave 1, 5 to 6 h, Rust slot 1)

Design: [08_raw_and_formats_plan.md](08_raw_and_formats_plan.md) sections 4.2 to 4.6 and 4.11 (read them first).
Only lane R1 (the vendored LibRaw crate `engine/crates/libraw_sys`, merge `4b21ccb9ac`) is built; no crate uses it [E].

- **Files it owns:** `engine/crates/frame_engine/src/host/raw.rs` (new), `host/mod.rs` (container detection order),
  `host/need.rs`, `photo/source.rs`, `photo/host_tests.rs`, `metrics.rs`
  (`op_frame_engine_host_refusals_total{container,reason}`), `engine/crates/frame_engine/src/main.rs` (a **new**
  `host-decode` subcommand beside `health`, `self-check` and `engines` [P]),
  `engine/crates/frame_engine/Cargo.toml` (the `libraw_sys` dependency; `engine/Cargo.lock` follows, generated),
  `tests/golden_raw.rs` (new),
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
- **Pending wave run:** its Rust tests in tiers `rust-host` and `rust-host-data`, the `host-decode` case in
  `py-native`, the Python tests in `py-offline` (round R); plan 08's F8, the fuzz smoke, the RAW coverage row
  (section 5.4) and F1 to F7 as short C2 rows on the format set of F3.
- **Merge order:** before F2 (plan 08 section 7). F2 also changes a `Cargo.toml` (`op_media`), so the second merge
  regenerates `engine/Cargo.lock` (section 2, generated files).

### F2 RAW hybrid: the embedded preview when it is large enough, else the full decode [R3, `v8-raw-hybrid`] (Sonnet, effort high; wave 1, beside F1, 5 to 6 h, Rust slot 2)

Design: plan 08 sections 4.7 to 4.10 and 4.11 "The hybrid".

- **Files it owns:** Python: `src/domain/raw_formats.py` (`RAW_PREVIEW_MIN_LONG_SIDE = 3000`, `preview_serves`),
  `src/domain/jpeg_markers.py` (`jpeg_size`), `src/services/curation/raw_preview.py` (`DecodeInput`, the rule, the
  no-preview fallback), `src/services/curation/ingest_gpu_decode.py` (`call_engine` passes `derived` to
  `decode_input`, the one retry with the RAW, `_raw_failure`, `_RAW_REFUSAL_KINDS`, the `_undecodable` wording),
  `src/services/engine_inference.py`, `src/services/curation/ingest_models.py` and
  `src/services/curation/bulk_ingest/source_queue.py` (`ERROR_KIND_NO_EMBEDDED_JPEG` removed),
  `src/clients/photo_path_answers.py` (`full_width`, `full_height`), the ingest step that writes `photos.width` and
  `photos.height` (found from `index_items` in `src/services/curation/ingest_index.py`; the lane names the file in
  its first report line, and no other lane of waves 1 and 2 owns a file under `src/services/curation/ingest_*.py`
  except F7a, which starts after F2), `src/core/metrics.py`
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
- **Pending wave run:** its Python tests in `py-offline`, the `op_media` and `op_api` tests in `rust-host` and
  `rust-host-data` (round R); plan 08's F9, F10 and the three fallback rows on real public files as short C2 rows.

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
- **Light checks:** `cargo test -p frame_engine --locked --test host_need` through `scripts/dev/native_cargo.sh`,
  clippy on the crate.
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

### F7a and F7b Face filters inside labeling projects [CQ15, `v8-cq-workspace-faces`, `v8-cq-workspace-faces-ui`] (F7a the server: Sonnet, effort high; wave 2, after F2 merges, because it edits `ingest_gpu_decode.py` after F2, 5 h; Opus review before merge: privacy. F7b the filter controls: Sonnet, effort medium; wave 3, after F7a merges, 3 h)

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
- **F7a owns (the server):** `src/domain/processing_choice.py` (`ProcessingStage` gains `face_traits`,
  `KIND_ALLOWED['workspace']`, `SWITCH_NEEDS`, `STAGE_REQUIRES`, the words in `src/domain/processing_words.py`);
  `src/domain/processing_plan.py` (`FACE_BRANCHES`, the workspace branch set without `face_embed`; F19a touches only
  the `analyze` and `analyze_batch` entries of `ALLOWED` and `DEFAULT` in the same wave, section 4);
  `src/services/curation/stage_switches.py` (workspace switches); the workspace ingest write of faces in
  `src/services/curation/ingest_gpu_decode.py` (`ingest_engine_plan` builds the branch list and adds `faces` and
  `face_embed` only for `library=True` today; the answer's `library: LibraryAnswer` is `None` for a workspace [E]: the
  lane adds the workspace case with `faces` and `expressions` only and writes the rows through the repository the
  library write uses); `src/domain/item_filter.py` (`face_eyes: Literal['open','closed'] | None`, `face_smiling: bool |
  None`, `min_face_sharpness: float | None`); `src/db/queries/item_filter/faces.py` (new, registered in `FAMILIES` of
  `src/db/queries/item_filter/registry.py`); `src/services/curation/review_filters.py`; the filter wire models and
  `contracts/`; `src/db/repos/erasure_purges.py` (`projects_with_faces` covers workspaces); tests beside each.
- **F7b owns (the screen):** `frontend/src/lib/types_itemFilter.ts` and its two pin tests
  (`frontend/src/lib/contract/itemFilterContract.test.ts`, `frontend/src/lib/itemFilter/filterKeys.contract.test.ts`,
  both extended); `frontend/src/lib/itemFilter/itemFilterControls.ts`, `itemFilterState.svelte.ts` and the controls
  in `frontend/src/lib/components/itemFilter/` (`ItemFilterBar.svelte`, `ServedFilterField.svelte`). CQ14's box
  filters (`min_box_sharpness`, `max_box_exposure`) have no control on any screen today (they appear only in the
  types and the pin tests [E]), so the lane adds the box and the face filters together, from served option lists;
  `docs-site/docs/guides/projects.mdx`; vitest beside each; one stubbed e2e test under `frontend/e2e/stubbed/` with
  its visual references. F7a's wire change adds three optional filter fields; if a pin test of the filter keys goes
  red on F7a's regenerated contract, F7a adds the three keys to the type and the two pin tests in the same commit
  and F7b builds on them.
- **Names:** `KIND_ALLOWED`, `SWITCH_NEEDS`, `Switches`, `NONE`, `switches`, `deployment_allowed`, `faces_enabled`
  (`src/config/faces.py`), `ingest_engine_plan`, `ItemFilter`, `item_filter_sql`, `FAMILIES` (item filter);
  `projects_with_faces`, `PhotoFaceTrait` (`photo_face_traits`, `src/db/models/gallery.py`), `FaceTrait`
  (`src/domain/face_expressions.py`), `Face` (`faces`, `src/db/models/items.py`).
- **Membership rule:** a face belongs to an item when the face box centre lies inside the item's detection box on the
  same photo. One statement per page in `faces.py`. The face rows are read by photo through the existing index
  `ix_faces_photo_key` on `faces (photo_key)` (`src/db/models/` and the migration that made it [E]); a migration (reserved
  revision `0106`, section 2) is needed only if the plan test shows that index is not used.
- **Read first and cite:** PostgreSQL docs on row security (https://www.postgresql.org/docs/18/ddl-rowsecurity.html)
  and partial indexes (https://www.postgresql.org/docs/18/indexes-partial.html); the repo rules "Fail closed" and
  "Lock rule" in `CLAUDE.md`; F7b: Svelte 5 runes (https://svelte.dev/docs/svelte/what-are-runes) and the frontend
  standards in `docs/design/engineering_standards.md`.
- **Red first:** F7a: a workspace plan with `face_traits` carries `faces` and `expressions` and never `face_embed`; with
  `OP_FACES_ENABLED` off a write naming `face_traits` is refused `faces_disabled` and a stored one stores nothing;
  `face_eyes='closed'` keeps only items whose face inside the box has closed eyes; `min_face_sharpness` drops a soft
  face; a face outside the box does not count; the purge lists a workspace that holds faces; no person or face
  cluster row is written for a workspace; the training export with the filter drops the filtered crops. F7b: each
  new control sends its served key and clears it; the options come from the served list; the pin tests fail when a
  key is renamed.
- **Light checks:** F7a: touched pytest files, ruff, mypy, `make contracts-check`. F7b: `npm run check`, lint, vitest
  on touched files, the stubbed e2e file it adds.
- **Pending wave run:** `tests/db/test_item_filter_faces_plans.py` (each new statement as the app role, through
  `tests/db/_site_plan.py`) and the purge against a seeded workspace in `py-db`; F7a's offline tests in `py-offline`;
  F7b's tests in `fe-unit` and `fe-e2e`; a short C2 row: one ingest of about 50 public photos with faces into a
  workspace with the stage on; the C6 browser row: the filter in the review screen at desktop and 430 px.
- **Done when:** F7a: the tests are green and the Opus review has no blocking finding. F7b: tests green; stubbed
  screenshots at desktop and 430 px viewed by the lane and reported.

### F8 Tracker: rectangular shape buckets in the PE exporter [TK8b, `v8-trk-pe-rect-export`] (Sonnet, effort medium; wave 1, 3 h, a small Rust test in the third build slot)

The Rust side (TK8, `vit_rs` `(height, width)` buckets) is merged (`f466981ad2`); the exporter is square only [E].

- **Files it owns:** `export/weights/pe.py` (`parse_buckets` returns `(height, width)` pairs, `default_buckets`,
  `describe_model` checks each side against the patch size, the `spec['buckets']` written in the manifest form
  `vit_rs` reads), `export/weights/pe_numpy.py` (`expected_shapes`, `interpolate_grid` and `rope_tables` per
  `(gh, gw)` grid), their tests `tests/export/test_pe_converter.py` and `tests/export/test_pe_variants.py`, and one
  new Rust test with its fixture manifest under `engine/crates/vit_rs/tests/`.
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
- **Pending wave run:** the two Python test files in `py-offline` or `py-export` by their markers, the Rust test in
  `rust-host` (round R); plan 14 rows R2b and R5 (arm A10) in C3 after this lane merges.

### F9 Tracker: adopted values per class group [TK9, `v8-trk-adopt`] (Sonnet, effort medium; wave 3, after the tracker comparison C3, which runs beside waves 1 and 2; 3 h; a small Rust test, one build slot)

- **Starts only after** the comparison run (plan 21, step C3: replay arms A0 to A11 scored, rows R4, R5, R6) and the
  owner's answers that plan 14 section 10 names.
- **Files it owns:** `engine/crates/frame_engine/configs/tracker/default.toml` and its group files
  (`default_group.yml`, and new group files if the results adopt per-group values; `previous.toml`, `sort.toml` and
  `sort_group.yml` stay unless a row drops them), the tracker paragraph of `docs-site/docs/guides/library-videos.mdx`
  (Q8a leaves this page alone, plan 24), `docs/research/video_trackers.md` (dated record, numbers only for our
  own arms); the deletion of any mode, encoder path, crop geometry or rectangular bucket that plan 14 section 7.5 drops,
  with its tests (if arm A10 shows no gain anywhere, the rectangular path of F8 and TK8 is deleted).
- **Names:** `SHIPPED_PROFILES` (`engine/crates/frame_engine/src/video/test_support.rs`: the folder
  `configs/tracker` of the crate), `OP_VIDEO_TRACKER_PROFILE` (read in `engine/crates/frame_engine/src/video/settings.rs`
  and `video/wiring.rs`), `gpu_track::profile`.
- **Read first and cite:** plan 14 sections 7.5 and 10 ([14_tracker_reid_plan.md](14_tracker_reid_plan.md)); the C3
  result rows by id.
- **Red first:** the profile parse test of the adopted values (`engine/crates/gpu_track/tests/profile.rs`) and a guard
  that every shipped profile parses; deleted paths leave no reader.
- **Light checks:** `cargo test -p gpu_track --test profile` and the frame engine's video settings tests through
  `scripts/dev/native_cargo.sh`, clippy; `scripts/docs/check_docs_vs_code.py --only` the touched page.
- **Done when:** the shipped default equals the adopted rows; the docs state the evidence by row id.
- **If C3 has no result when wave 3 starts:** the lane does not start; the shipped default stays, the card moves to
  the fix round C1 (plan 21) and the round runs on today's values.
- **Pending wave run:** `rust-host` and `rust-gpu-device` (round R) with the new default; one short video row on a
  public clip in C2.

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
  reached from routes; its `ignoreIssues` entry for `src/lib/api_sharing.ts` is re-checked and deleted if no export
  is left unused), tests `frontend/src/lib/settings/hubNav.test.ts`,
  `frontend/src/lib/components/settings/SettingsHub.test.ts`, `frontend/src/routes/account/accountPage.test.ts`, the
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
- **Pending wave run:** its vitest in `fe-unit` and its stubbed e2e in `fe-e2e` (round R); C6 browser rows on the
  final install: create a group, read remote access as admin, and send a test email through the harness mail catcher
  (`docker/test/compose.mailpit.yml` [E]) where the stack has it.

### F13 Issue tests and database details [`v8-issue-db-tests`] (Sonnet, effort medium; wave 1, 3 to 4 h)

One lane for small, test-led items that land in the database tier. Most of the behaviour is already built, so a new
test would be green on its first run: **for each test the lane plants a mutation in the code under test (for example
`author()` returning the system label, or `set_sharing` adding a project created later), runs the test offline where
it can, or states the exact failing assertion the mutation causes for a DB test, reverts the mutation, and quotes both
in the hand-back.** A DB test the wave shows red goes to this lane's follow-up.

- **#497 the config store records who changed a config** [E: `src/services/config_store/authors.py` `author()`,
  `updated_by_user_key`]. The issue asks for a save through **each** config route: prompt packs, region profiles, the
  VLM activation and ingest profiles. The stored document kinds are `CONFIG_KINDS` in `src/db/models/config.py`
  [E]: `prompt_pack`, `region_profile`, `open_vocab_set`, `ingest_profile`, `vlm_endpoint`, `serving_profile`,
  `cluster_profile`, `assist_loop_preset`, `near_dup_profile`, `culling_profile`, `memories_profile`, `meaning_set`,
  `memories_ranking`, `library_automation`, `export_template`. One route-level test per kind **that has a save
  route** (the lane lists kind and route in its report; the four the issue names are the minimum): the save stores
  the signed-in account's key and the revision list shows its public id; a machine write shows the system label.
  For an activation the stored field is `activated_by_user_key` of `config_activations`
  (`src/db/models/config.py`); the column `config_activation_events.by_user_key` is gone (revision 0099), so no
  test reads it.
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
  `index_items` under a project recipe does not clear a `stage_off` ledger row. Starting points [E]: the still's
  `still_sha256` in `src/db/repos/video_frames.py`; the visibility rules of
  `src/db/queries/library_filter/visibility.py` (a locked folder); `clear_stage_off` in `src/db/repos/analysers.py`
  and `index_items` in `src/services/curation/ingest_index.py`. The lane names the statement each test covers in its
  report.
- **Files it owns:** the new test files above and their seeds under `tests/db/`, `tests/curation/` and
  `tests/promote/`; code files only in the follow-up, named then.
- **Read first and cite:** pytest docs on fixtures and markers; PostgreSQL row security
  (https://www.postgresql.org/docs/18/ddl-rowsecurity.html); the VectorChord docs on prefiltering.
- **Light checks:** ruff and mypy on the new test files; collection (`pytest --collect-only`) of each; the offline ones
  run.
- **Standards:** a new `tests/db/` module that runs `EXPLAIN` imports `tests/db/_site_plan.py` (the guard lane Q2d
  added); no local plan helper.
- **Done when:** every test is collected, the offline ones are green, and each mutation's failing line is quoted.
- **Pending wave run:** all DB tests (tier `py-db`, run in gate G0).


### F14 Assist-loop review queue, metrics and measured label rate: the server [#512, `v8-loop-review`] (Sonnet, effort high; wave 1, 5 to 6 h; Opus review before merge: label writes, lock rule)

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
  `src/db/table_use.py` (the writer and reader of `assist_loop_reviews`) and the `assist_loop_reviews` line of
  `PENDING_FEATURE` in `tests/storage/test_table_use_offline.py` (deleted: the guard refuses an entry that code
  has started to use); a migration (reserved revision `0105`, section 2) only if
  the plan test shows an index is needed (for example `(run_id, queue, decided_at)`), read first from
  `src/db/models/` and its migration, which today have only the unique constraint and
  `ix_assist_loop_reviews_label_op_id` (the migration rule of section 2 applies); `tests/curation/cross_project_leak/_route_tables.py`
  and `_route_bodies.py` (the three routes); `contracts/` (`make contracts`); the tests below, which are new files
  under `tests/domain/`, `tests/curation/` and `tests/db/`, and `tests/live/test_live_assist_loop.py` (extended; it
  is already in `ISOLATED` of `tests/live/_classes.py`). No frontend file: F15 adds the types and their pin.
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
- **Pending wave run:** the offline tests in `py-offline`; the DB tests in `py-db` (gate G0);
  `tests/live/test_live_assist_loop.py` extended with a review round on the fake VLM (decisions written as one label
  operation, metrics answered) in `py-live`; the **measured rate** as a short C2 row (plan 21): one loop with a small
  budget (about 300 VLM crops, minutes) with the catalog VLM of LD6 on the 200-photo public COCO sample
  (`scripts/datasets/manifests/coco_va_200.json`), `GET .../metrics` read at its end (labels per hour, crops per
  label); the precision against a person and the review minutes come from the owner's short blind audit in the F15
  screen (30 or more items, about ten minutes; owner item). Numbers into `docs/research/assist_loop_rate.md` (new,
  dated, public data only, said to be a small sample).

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
  `frontend/e2e/stubbed/visual/__snapshots__/` (a test adds its own stubs with `stub.on(method, path_regex, body)`, as
  `test_assist_loop_panel.py` does [E]; `frontend/e2e/harness/stub.py` is not edited);
  `docs-site/docs/guides/auto-label-loop.mdx` (the review and metrics section).
- **Read first and cite:** Svelte 5 runes docs (https://svelte.dev/docs/svelte/what-are-runes); the repo's frontend
  standards in `docs/design/engineering_standards.md` (served words, Lucide icons, no emoji, `$lib` aliases).
- **Red first (vitest and stubbed e2e):** the blind-audit card never shows a class; a batch sends `served_at` as
  served and an `active_ms` that stops while the tab is hidden; an `item_locked` answer shows the server's sentence
  and keeps the item out of the count; the metrics block shows "not measured yet" for null and the Wilson range when
  set; the contract test fails when a pinned field is renamed.
- **Light checks:** `npm run check`, lint, vitest on touched files, the stubbed e2e files it adds, hooks on touched files.
- **Done when:** tests green; stubbed screenshots at desktop and 430 px viewed by the lane and reported.
- **Pending wave run:** its vitest in `fe-unit` and its stubbed e2e in `fe-e2e` (round R); the C6 browser row on the
  live stack (a short loop run on public COCO, ten decisions in each queue, the metrics block filled), desktop and
  430 px.

### F16a and F16b The car-wheel example, end to end: auto-segment, label, export, train, promote, infer [#84, `v8-wheel-example`, `v8-wheel-tier`] (Sonnet, effort medium; F16a wave 1, 3 to 4 h; F16b wave 2 after F16a and LD6 merge, 2 h)

Owner decision 14 Dec 2026 (plan 21, OQ5): in 0.8.0, as the end-to-end example **and** a test script of the round, on
public COCO only. Owner direction the same day (binding): a **simple, clean, short** example that proves the system
works end to end: a small public subset, a training run of minutes, pass when the chain completes with sane non-zero
metrics. **No accuracy target and no long run.**

Earlier work, found with `rg -il wheel` [E]: `scripts/examples/wheel_example_live.py` (creates the
`wheels` project with classes `car` and `wheel`, activates the region profile and prompt pack `vehicle_wheel`,
ingests the `make sample-coco-cars` photos in batches of 16, waits on `ingest/region_drain`, exports
`export/single_class` with `region_class_name=wheel`, `box_source=region`; it **stops at the export**);
`examples/region_profiles/vehicle_wheel.json` (SAM 3, prompt "wheel", parent class `car`, `detector_model` empty);
`examples/prompt_packs/vehicle_wheel.json`; `examples/bakeoff/vehicle_wheel/profile.json` (`class_names ["wheel"]`,
`triton_model` empty, `rank_metric` `map_50_95`); `docs-site/docs/guides/wheel-example.mdx`; the offline walk
`tests/integration/test_wheel_example_e2e.py` with `tests/integration/wheel_worker.py` (fakes at the engine, segmenter
and VLM; tier `py-db`); the Makefile target `sample-coco-cars` (60 photos, manifest
`scripts/datasets/manifests/coco_car_60.json`). No earlier run trained a wheel detector and no wheel result table
exists. Missing: a held-out split, the train, promote, compare and infer steps, the results file, the tier.

- **Sizes (one size, small):** 200 train photos (COCO train2017 cars) and 50 held-out photos (COCO val2017 cars),
  two new pinned manifests with ids and SHA-256: `coco_car_train_200.json` and `coco_car_heldout_50.json`. The
  existing 60-photo set stays the README quick start. No larger size is part of this release.
- **Steps the script runs** (one script, `wheel_example_live.py` extended, not forked): (1) fetch
  (`scripts/datasets/fetch_coco_subset.py --classes car --licenses by --seed ... --manifest`, verified against the
  manifests); (2) the teacher: ingest the train photos into project `wheels`, SAM 3 boxes through the region stage,
  auto-confirmed by the profile's area rule and, when a VLM is active, verified by the prompt pack (no person in the
  loop: SAM 3 is the teacher); (3) export `export/single_class` (existing); (4) train: `train/preflight`,
  `train/start` with YOLO26n on that export for a few epochs (the trainer's `probe` profile, as the acceptance run's
  `ph_train` does; minutes on one card), follow `train/status/{job_id}`; (5) promote: `train/promote/{job_id}`, follow
  its job, the model listed ready by `GET /models/`; (6) compare: the held-out photos are labelled by SAM 3 in the
  same project and the bake-off (`bakeoff/run` with a copy of `examples/bakeoff/vehicle_wheel/profile.json` naming
  the promoted model) reports mAP50, mAP50-95 and recall against those boxes; (7) infer: `POST /detect` with the
  promoted model on each held-out photo, counting photos with a `wheel` box and timing the calls (images per
  second, beside the region stage's time from step 2); (8) write one results JSON (counts, times, the metrics, the
  model name, the manifests' hashes). Request bodies are read from `contracts/openapi/curation.json` and
  `contracts/openapi/core.json`; the lane names each schema in its report.
- **Names:** `fetch_coco_subset.py` flags `--classes`, `--per-class`, `--n`, `--licenses`, `--seed`, `--val-only`,
  `--manifest`, `--out`; routes as listed (each re-checked in the contracts); the auth helpers
  `add_api_key_argument`, `headers_for` (`scripts/lib/api_auth.py`).
- **Read first and cite:** the COCO terms of use and the Flickr licence names the fetcher keeps
  (https://cocodataset.org/#termsofuse); the Ultralytics train docs for the pinned version
  (https://docs.ultralytics.com/modes/train/); the repo's tier fields in the header of `scripts/test/tiers.toml`.
- **Red first:** the dry run fails when any step is skipped or reordered, when the class name changes between export,
  training, promote and inference (class identity by name), and when a manifest hash does not match; the same ids
  are picked for the same seed; the tier matrix check (`scripts/codegen/check_tier_matrix.py`) fails without the new
  tier's entry.
- **Light checks:** touched pytest files, ruff, mypy, the tier matrix check, shellcheck on touched shell files. No
  GPU, no stack.
- **Where it runs and what "pass" means:** round R, tier `example-wheel` (kind `script`, round track `inst`, needs
  `install:op-r3-inst`, `owner-key:op-r3-inst`, `input:OP_EXAMPLE_COCO_CARS_DIR`; the installs' card). **Budget 30
  minutes** (fetch from the host's copy 1 min, SAM 3 region stage about 5 min, training a few minutes, promote and
  engine 5 min, compare and infer 5 min). **Pass:** every step ends done with no manual action from a clean project;
  the class is `wheel` by name at every step; the promoted model answers ready; inference with it returns a `wheel`
  box on at least one held-out photo; the metrics are present and above zero (no bar beyond that: a wrong export,
  label map or class mapping gives zero); the results JSON is written. Each miss is a red for this lane. The numbers
  go into the guide as a small table, said to be an example and not a benchmark.
- **F16a owns:** `scripts/examples/wheel_example_live.py`; the two manifests under `scripts/datasets/manifests/`;
  `Makefile` (target `sample-coco-cars-train`, beside `sample-coco-cars`); `examples/bakeoff/vehicle_wheel/profile.json`
  (only if a field must change); new `tests/scripts/test_wheel_example_dry_run.py` (the offline dry run with fakes
  covering every step, red first). Done when the dry run is green.
- **F16b owns:** `scripts/test/tiers.toml` (the `example-wheel` entry only); its function `tier_example_wheel` in
  `scripts/test/lib/round_install.sh` (the file of the `inst` track's tiers [E]; after LD6, which edits
  `_acceptance_flags` there); the `OP_EXAMPLE_COCO_CARS_DIR` line in `scripts/test/test_inputs.env.example` and its
  check in `scripts/test/lib/round_preflight.sh` (after LD3, which adds its own lines there);
  `docs-site/docs/guides/wheel-example.mdx` (the full loop, the size, the results table form). **First step:** the
  fresh round install is made by `_setup_fresh` with `--footprint small` and no `--tiers`, and the `small`
  footprint starts with `core,cropwright` (`OP_DEFAULT_TIERS` in `scripts/lib/footprint.sh` [E]). The example needs
  the `curation`, `segmenter` and `trainer` tiers. The lane reads how the `acceptance` tier gets its workers and
  trainer on that install and brings the segmenter up the same way, as the tier's first step (a second installer run
  adding tiers keeps the data, `INSTALLATION.md` "Library, projects, or both"); the segmenter's HuggingFace token
  reaches the installer as `HF_TOKEN_FILE` from a round input the lane adds beside the COCO one and never reads. If
  the card of the installs cannot also hold the segmenter, the lane reports the numbers and the coordinator picks the
  card. Done when the tier matrix check passes, `round.sh --dry-run` lists the tier, and
  `scripts/docs/check_docs_vs_code.py --only docs-site/docs/guides/wheel-example.mdx` is clean. F16b reads F16a's
  merged script for the step names in the guide.
- **Pending wave run:** `tests/scripts/test_wheel_example_dry_run.py` in `py-offline`; the tier `example-wheel` in
  round R.

### F17a and F17b Move a local store into a bucket, and the two-host run [#483, `v8-s3-move`, `v8-s3-cli`] (Sonnet, effort high; F17a wave 1, 4 h; F17b wave 2 after F17a and LD1 merge, 4 h; Opus review of each before merge: data safety)

Owner decision 14 Dec 2026 (plan 21, OQ6): in 0.8.0. What exists [E]: the S3 backend (`src/clients/storage/s3.py`
`S3Store` on boto3 `==1.44.13` with managed transfers `TransferConfig`, `put_tree`, `fetch_tree`, `stat`, `exists`,
`list_prefix`, `check_unversioned`; `s3_client_for` in the same file; `make_s3_client` in `src/clients/s3_client.py`);
the routing (`RootedStore`,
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
  with NVIDIA GPUs for the frame engine and the trainer (the Mac Studio has none; the Windows laptop has 4 GB). Steps
  (a short proof, owner 14 Dec 2026: about 40 public COCO photos, a training run of a few epochs with the trainer's
  `probe` profile, **budget 45 minutes**): install A local, ingest 20 photos, run the move, bring up B, ingest 20
  more on A, train on B, export and promote, read the photos and the promoted model back on A. Pass: every step
  done; every original read on B byte-equal; no file of A's data folder opened by B (B has no mount of it).
- **Files it owns:** new `scripts/storage/__init__.py`, `scripts/storage/move.py` (the Python half, run through
  `dc_py_run` of `scripts/lib/compose_files.sh` as `faces purge` runs `scripts.purge_face_data`); the `COPY` line
  for `scripts/storage/` in the `api` target of `Dockerfile` (the image copies named script folders only, so without
  it the command fails in an installed product [E]); new `scripts/lib/cli_storage.sh`, its line in
  `release-manifest.txt` (an installed product gets only the listed files [E]) and its loader (`load_cli_storage_lib`,
  like `load_cli_backup_lib`) and dispatch line in `openprocessor`; the storage helpers of `setup-openprocessor.sh` it
  reuses (only the change that
  lets a move switch an installed product, with its refusal kept for every other change); new
  `scripts/test/two_host_s3.sh` (the run above, `--plan` prints the steps and runs nothing) and
  `docker/test/compose.second_host.yml` (B's overlay); tests `tests/scripts/test_storage_move.py` (botocore `Stubber`,
  as `tests/clients/storage/test_s3_store.py` does), `tests/installer/test_cli_storage.py`, a live test
  `tests/live/test_live_storage_move.py` (marker `live_s3`, tier `py-live-s3`, registered in `tests/live/_classes.py`:
  it runs the Python half, steps 2 to 4, from a temporary folder of files of several sizes, one above the multipart
  threshold, into the harness's S3 server under its own key prefix; the switch of an install is proven by the
  two-host run); `docs-site/docs/operations/storage.mdx` (the move replaces "cannot be switched"; a two-host
  section).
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
  switch as a function that takes the env and state writers as arguments, so F17b only wires them), the `Dockerfile`
  `COPY` line, `tests/scripts/test_storage_move.py`, `tests/live/test_live_storage_move.py` and its line in
  `tests/live/_classes.py`; done when the Stubber tests of steps 1 to 4 and of the switch order are green. **F17b**
  owns `scripts/lib/cli_storage.sh`, its line in `release-manifest.txt`, its loader and dispatch line in
  `openprocessor`, the storage helper change in `setup-openprocessor.sh` (after LD1, which owns other functions of
  both files), `tests/installer/test_cli_storage.py` (it also pins that the manifest lists the new library),
  `scripts/test/two_host_s3.sh`, `docker/test/compose.second_host.yml` and `docs-site/docs/operations/storage.mdx`;
  done when the installer tests and `two_host_s3.sh --plan` pass and the docs check is clean.
- **Done when:** both parts are green; the Opus review of each has no blocking finding.
- **Pending wave run:** the Stubber and installer tests in `py-offline`; the live move test in `py-live-s3`; the
  image tier `py-image` (the script is in the built image); the two-host run as a short C2 row (45 minutes).

### F18a and F18b Photo captions made in the background [`v8-captions`, `v8-captions-ui`] (F18a the server: Sonnet, effort high; wave 1, 5 to 6 h. F18b the screen and docs: Sonnet, effort medium; wave 2, after F18a merges, 2 to 3 h)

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
  endpoint runs on this host and the job has work. **Each run is bounded** (at most 200 photos or 10 minutes, then
  it ends and the next tick continues): the `library` worker has one slot (`-Q library -c 1` in `docker-compose.yml`
  [E]), so a long run would hold every other library job. It writes one short machine caption per visible photo from the
  preview the viewer shows, in its own table `photo_machine_captions (project_id, photo_key, text, model_label,
  made_at)` (never into `photo_state.caption`: a person's caption is never overwritten, lock rule); the word-search
  copy includes it; the info panel shows it labelled as the model's; hidden, locked and excluded photos are skipped
  (`view_filter_of` in `src/services/library/exclusion_filters.py`, which fails closed); a library setting
  `machine_captions` (default on, its own switch, owner rule "each feature its
  own on/off") stops the job and hides the captions; photo erasure and the purge catalogue cover the table.
- **F18a owns (the server):** new `src/services/library/captions.py`, `src/tasks/library_captions.py`,
  `src/config/job_kinds/library_captions.py`, `src/config/task_routes/library_captions.py`, their lines in
  `src/config/job_kinds/__init__.py`, `src/config/task_routes/__init__.py` and `src/tasks/app.py` (and
  `contracts/json/job_kinds.json`, generated); the tick in `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`,
  `src/config/task_routes/periodic.py`; the setting in `src/services/library/settings.py` and
  `src/schemas/curation/library_create.py` (`LibrarySettings`, `LibrarySettingsPatch`); the table as section 2's
  "a new table" rule says: a migration (reserved revision `0102`, section 2: the table, its primary key
  `(project_id, photo_key)`, row security), the
  model in `src/db/models/photos.py`, `src/db/table_use.py`, `src/services/erasure/catalogue.py` (and the purge it
  names), new `tests/db/_captions_plan.py` registered in `tests/db/_storage_plan.py`, an offline schema test under
  `tests/storage/`, the seeded row in `tests/curation/cross_project_leak/_pg_rows.py`, the refresh rule in
  `src/domain/photo_refresh.py` and `src/db/repos/photo_refresh.py` (a photo edited in place loses its machine
  caption and gets a new one), `tests/db/_schema_head.py`; new `src/db/repos/photo_machine_captions.py`;
  `src/db/repos/search_copy.py` (the document adds the machine caption); `src/services/library/photo_detail.py` and
  `src/schemas/curation/library_photo_detail.py` (`PhotoDetail` gains the caption and its model label);
  `contracts/` (`make contracts`: `PhotoDetail` and `LibrarySettings` are generated into
  `contracts/ts/libraryWire.ts`, so no hand-written frontend type changes); tests beside each.
- **F18b owns (the screen and docs):** `frontend/src/lib/components/library/viewer/InfoPanel.svelte` (the caption,
  labelled as the model's, with the served model label); the switch in the library settings
  (`frontend/src/lib/components/library/calendar/LibrarySettings.svelte` and its tests; the pattern is
  `frontend/src/lib/components/library/settings/PlateTextSettings.svelte`); docs
  `docs-site/docs/guides/library-settings.mdx` (the switch) and `docs-site/docs/guides/library-ask-and-understand.mdx`
  (captions in word search); vitest beside each; one stubbed e2e test of the info panel with its visual
  references. Red first: the panel shows no caption block when the served caption is null or the switch is off; the
  label says the text is a model's; the switch sends the served key.
- **Read first and cite:** Celery beat docs (https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html); the
  vLLM OpenAI-compatible server docs for the image request the labeler already sends; PostgreSQL text search
  (https://www.postgresql.org/docs/18/textsearch-controls.html). Memory titles and captions stay templates; this
  card adds only the per-photo machine caption.
- **Red first:** with the endpoint off this host the tick queues nothing and the job writes nothing; a hidden or
  locked photo gets no caption; a person's caption is unchanged; a search for a caption word finds the photo; the
  setting off stops the job and hides captions in the detail and in search; erasure removes the row.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, vitest and svelte-check on touched
  frontend files, hooks on touched files.
- **Done when:** F18a: the offline tests are green, the DB tests are written, and the hand-back names the one
  allowed red of a migration lane. F18b: tests green; stubbed screenshots at desktop and 430 px viewed and reported.
- **Pending wave run:** F18a's offline tests in `py-offline`; the DB plan test
  `tests/db/test_photo_machine_captions_plans.py` (the page of photos without a caption, the write, the search
  document) and the schema tests in `py-db`; F18b's tests in `fe-unit` and `fe-e2e`; a short C2 row (one bounded run
  with the catalog VLM on 50 public COCO photos, GPU 1: captions written, captions per minute noted); the C6
  browser row (the info panel, desktop and 430 px).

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
to Python by `src/schemas/curation/internal_ingest.py` (`CoreOptions`) and mapped to a stage override by
`override_of` in `src/services/core_ingest_adapter.py`; `POST /ingest/directory` (`src/routers/ingest/directory.py`,
the same flags as query parameters). The curation upload routes already take the stage override under the wire name
**`stages`** (`StageOverride` in `src/schemas/curation/processing.py`: `detect`, `pose`, `open_vocab`, `region`,
`embed_crops`, `embed_frame`, `faces`, `expressions`, `ocr`, `plates`, `near_duplicates`; the form field `stages` and
`stages_by_file` in `engine/crates/op_ingest/src/upload/form.rs` and `intake.rs`; `narrow` in
`src/domain/processing_choice.py`). P4 (the curation policy plan)
is the stored processing choice (`src/services/curation/processing_store.py` with `narrow`) [U: the lane confirms
from the issue's text that nothing else was meant, and the closing comment says so].

- **New wire [P]:** `/analyze` and `/analyze/batch` take `plan` (branch names from `ALLOWED['analyze']`, and
  `if_detected` per conditional branch); no plan means `DEFAULT['analyze']`, as written in P1; the answer carries a
  per-branch `status`. Core `POST /ingest`, `POST /ingest/batch` and `POST /ingest/directory` take the same
  **`stages`** object (a `StageOverride`, under the same name) as the curation upload routes: one shape and one name
  for every ingest (the two upload routes as the form field `stages`, the directory route in its JSON body or as the
  curation directory route takes it; the lane copies that route's form). The old flags map onto it as `override_of`
  maps them today: `enable_detection` is `stages.detect`, `enable_clip` is `stages.embed_frame`, `enable_faces` is
  `stages.faces`, `enable_ocr` is `stages.ocr`, `detect_near_duplicates` is `stages.near_duplicates`, and
  `defer_heavy_ops=true` is `stages.near_duplicates=false`. Removed: `include_embedding`, `include_face_embeddings`,
  `enable_ocr`, `enable_detection`, `enable_faces`, `enable_clip`, `detect_near_duplicates`, `defer_heavy_ops` on these
  routes; a request that still sends one is refused 422 naming the field and its replacement (the Rust front lists the
  form fields it knows in `SWITCHES`, `SINGLE_FIELDS` and the batch list of `engine/crates/op_ingest/src/upload/core.rs`
  [E]; the lane confirms what it does with a field outside them and makes it a refusal). `skip_duplicates` stays (it is
  not a processing flag). `include_embedding` on `GET /query/image/{image_id}` (`src/routers/query.py`,
  `src/schemas/query.py`, `src/services/core_query.py`) is a response option, not a processing flag: it stays unless
  A0's list deletes the route.
- **Files it owns:** `src/routers/analyze.py`, `src/schemas/analyze.py`, `src/services/analyze_pipeline.py`,
  `src/services/engine_inference.py` (the flag-to-plan bridge goes), `src/domain/processing_plan.py` (only if a reader
  needs it; `ALLOWED` entries with no reader after the change are deleted), `src/routers/ingest/directory.py`,
  `src/schemas/ingest.py`, `src/schemas/curation/internal_ingest.py`, `src/services/core_ingest_adapter.py`; Rust
  `engine/crates/op_ingest/src/upload/core.rs`, `engine/crates/op_ingest/src/upload/intake.rs` (it reads
  `defer_heavy_ops`) and `engine/crates/op_api/tests/front/core_ingest.rs`; the benchmark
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
- **Speed rows (#509 acceptance):** part of the preliminary speed check S0 of plan 21 (short, minutes, one card):
  "before" is S0's run on the wave-0 images, "after" its run on the round's images, both with F19c's bench client on
  the same public COCO bench set (`scripts/datasets/manifests/coco_bench_2000.json`, one sweep point, about a minute
  of ingest): img/s, p50 and p99, failed 0; an unrequested branch shows zero time in the
  stage timers. No separate run.
- **Read first and cite:** FastAPI query and body models (https://fastapi.tiangolo.com/tutorial/body/,
  https://fastapi.tiangolo.com/tutorial/query-params-str-validations/); axum multipart for the Rust form
  (https://docs.rs/axum/latest/axum/extract/struct.Multipart.html, the pinned version); RFC 9110 on 422.
- **Red first:** each removed field sent to each route is refused 422 naming its replacement; `plan: ["faces"]` with
  faces disabled is refused `faces_disabled`; `face_embed` without `faces` is refused `missing_dependency`; one failed
  branch gives 200 with that branch's `status: error`, all failed gives 502; core ingest with `stages.embed_frame:
  false` stores no frame vector and `stages.near_duplicates: true` with it off is refused; an unrequested branch's
  stage timer is zero; the Rust front's form test refuses `enable_ocr` and accepts `stages`.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`; `cargo test -p op_ingest` and the
  `op_api` front test through `scripts/dev/native_cargo.sh`, clippy; `go vet` on the bench clients; hooks on touched files.
- **Split for speed** (the new wire above is fixed by this card, so the three parts code against it at once):
  **F19a** owns `src/routers/analyze.py`, `src/schemas/analyze.py`, `src/services/analyze_pipeline.py`,
  `src/services/engine_inference.py`, `tests/test_engine_routes.py`, `tests/test_core_routes_golden.py` and the
  analyze section of `docs-site/docs/api-reference/core.mdx`; in `src/domain/processing_plan.py` only the `analyze`
  and `analyze_batch` entries of `ALLOWED` and `DEFAULT` (F7a owns the rest of that file in the same wave; the
  coordinator merges the two hunk by hunk; `resolve`, `PlanRequest` and its `if_detected` already do what the wire
  needs [E]). **F19b** owns `engine/crates/op_ingest/src/upload/core.rs` and `intake.rs`,
  `engine/crates/op_api/tests/front/core_ingest.rs` (Rust slot), `src/schemas/curation/internal_ingest.py`,
  `src/services/core_ingest_adapter.py`, `src/routers/ingest/directory.py`, `src/schemas/ingest.py`,
  `tests/test_core_ingest_adapter.py`, `tests/routers/test_ingest_directory.py`,
  `tests/curation/test_ingest_stage_override.py`, the ingest section of `core.mdx` and the lines of
  `docs-site/docs/architecture/frame-engine-and-ingest.mdx` that name the removed flags. **The `/v1` twins are
  deleted (owner, 15 Dec 2026), so F19b also removes the Rust front's two** (`CORE_V1_INGEST_ROUTE`,
  `CORE_V1_BATCH_ROUTE` and their
  routes in `engine/crates/op_ingest/src/upload/mod.rs`, the `/v1` loop of `core_ingest.rs`, and
  `contracts/json/front_routes.json` through `scripts/codegen/front_routes_contract.py`): it is already rebuilding
  that crate and owns that test, so A1 needs no Rust build. **F19c** owns the bench clients
  (`benchmarks/ingest_benchmark.go`, `benchmarks/ingest_benchmark_batch.go`, `scripts/bench/ingest_sweep_suite.py`,
  `scripts/bench/engine_route_compare.py`, `scripts/bench/retrieval_eval_runs.py` and any other sender the `rg` above
  finds), the `Makefile` lines that pass flags (the bench targets and the `/analyze` example call) and a test that
  both request shapes ask for the same branches. A0's list (merged before wave 2) removes from these parts any route
  A1 deletes. A1-1 edits other sections of `core.mdx` in the same wave; the coordinator merges that page hunk by
  hunk.
- **CHANGELOG and upgrade notes (handed to Q9):** each removed field with its replacement and one old and one new
  request per route.
- **Done when:** each part's red tests are green and its light checks pass; F19a's Opus review has no blocking finding.
- **Pending wave run:** the touched Python tests in `py-offline`, the Rust front tests in `rust-host`;
  `py-differential` (the v0.7 install is asked with its own shape), `py-live`, `rust-stack` (round R); the speed rows
  inside S0.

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
  bench clients, the installer, other routes' served links, and the callers that are easy to miss: the phone core
  crates (`engine/crates/op_phone_core`, `engine/crates/op_phone_ffi`), the Rust front's own forwards
  (`engine/crates/op_api`), container health checks and probes (`healthcheck:` in every `docker-compose*.yml`,
  `scripts/healthcheck/`, `deploy/helm/`), the monitoring scrape config (`monitoring/prometheus.yml`), the acceptance
  and round scripts (`scripts/release/`, `scripts/test/`), `docker/` and `tools/`. Tests and docs do not count as
  callers. Mark each route
  keep, delete (no client, duplicate of another route, or legacy of a retired path, for example a route named for a
  search index that no longer exists [U: `/clusters/*/{index}`, `/connection_pool_info` are candidates to check, not
  verdicts]) or merge (two routes doing one job). **The `/v1` twins are deleted: decided by the owner on 15 Dec
  2026** (the API break is in 0.8.0; one prefix only; the unversioned set is what every client and the whole
  `/curation` API use). A0 lists the 47 twins with their tests and docs for A1-1 and F19b; it does not re-open the
  verdict. Routes already removed before this audit are not listed again: the embedding-space evaluations route
  and the promote request body went with lane `v8-c2-schema`. The four routes plan 25 adds
  (`/curation/admin/settings`, `.../settings/features`, each GET and PATCH) are new and kept.
- **Output:** the delete list written into this card (route, file and handler, its tests, its docs, its contract and
  frontend type lines, and which round lane owns that file now: the lanes of plans 22 to 25, section 4), split into
  A1-1 (files no lane of waves 1 and 2 owns)
  and A1-2 (the rest, each naming the lane it waits for). A route whose file
  a running lane owns goes to A1's second part, after that lane merges. Also the routes F19 changes, so A1 deletes
  none of them and F19 rewrites none A1 deletes.
- **Read first and cite:** the FastAPI bigger-applications page (router mounting) and the repo's `src/routers/_access.py`
  rules (a deleted route leaves no access entry).
- **Deadline:** the list is merged before the first wave-2 lane starts (F19a, F19b, F19c, A1-1 and plan 25's E8 wait
  for it). The lane commits the list of the `/v1` twins and of the routes F19 changes first (inside its first
  hour), then the rest.
- **Done when:** the list is committed in this file and the coordinator has confirmed it.

#### A0 list, part 1: the `/v1` twins and the routes F19 changes (lane `v8-api-audit`, on `int/v080` at `86d7d4db35`)

Counts at `86d7d4db35` [E]: `contracts/openapi/core.json` 102 paths, 110 operations; `curation.json` 757 paths, 874
operations (one fewer than at `430cd60681`: the evaluations route went with `v8-c2-schema`);
`contracts/openapi/library_models.json` 0 paths; `front_routes.json` 8 routes.

**How the twins exist.** `src/routers/v1.py` builds `APIRouter(prefix='/v1')` and calls `include_router` once more on
eleven routers the app already mounts at the root (`src/app/factory.py:290`). FastAPI documents this as including
"the *same* router using different prefixes" (https://fastapi.tiangolo.com/tutorial/bigger-applications/, section
"Include the same router multiple times with different `prefix`"): each inclusion adds its own path operations to
routing and OpenAPI, and the handlers are shared. So deleting the second inclusion removes exactly the 47 `/v1` paths
(51 operations) from routing and from `core.json` and deletes **no handler, wire model or service**: every `/v1`
twin answers through the same function as its unversioned path, which stays (or goes) on its own verdict in part 2.

**The 47 Python twins (51 operations), deleted by A1-1.** The twin of every path of these eleven routers (path
templates as in `core.json`):

| Router (`src/routers/__init__.py` name) | Handler file | `/v1` paths (operations) |
|---|---|---|
| `detect_router` | `src/routers/detect.py` | `/v1/detect`, `/v1/detect/batch` (2) |
| `faces_router` | `src/routers/faces.py` | `/v1/faces/detect`, `/recognize`, `/verify`, `/search`, `/identify` (5) |
| `persons_router` | `src/routers/persons.py` | `/v1/persons`, `/v1/persons/cluster` (GET, POST), `/v1/persons/merge`, `/v1/persons/{person_id}` (GET, DELETE), `/v1/persons/{person_id}/name` (5 paths, 7) |
| `embed_router` | `src/routers/embed.py` | `/v1/embed/image`, `/text`, `/batch`, `/boxes` (4) |
| `search_router` | `src/routers/search/` | `/v1/search/image`, `/text`, `/face`, `/object`, `/ocr` (5) |
| `ingest_router` | `src/routers/ingest/directory.py` | `/v1/ingest/directory`, `/v1/ingest/directory/{job_id}`, `/v1/ingest/directory/{job_id}/cancel` (3) |
| `analyze_router` | `src/routers/analyze.py` | `/v1/analyze`, `/v1/analyze/batch` (2) |
| `clusters_router` | `src/routers/clusters.py` | `/v1/clusters/stats/{index}`, `/v1/clusters/balance/{index}`, `/v1/clusters/{index}/{cluster_id}` (3) |
| `query_router` | `src/routers/query.py`, `query_duplicates.py` | `/v1/query/stats`, `/v1/query/image/{image_id}` (GET, DELETE), `/v1/query/duplicates`, `/v1/query/duplicates/stats`, `/v1/query/duplicates/{group_id}` (5 paths, 6) |
| `ocr_router` | `src/routers/ocr.py` | `/v1/ocr/predict`, `/v1/ocr/batch` (2) |
| `models_router` | `src/routers/models.py`, `models_export.py`, `models_lifecycle.py`, `models_suppression.py` | `/v1/models/`, `/v1/models/exports`, `/v1/models/export/{task_id}`, `/v1/models/upload`, `/v1/models/{model_name}` (DELETE), `.../export`, `.../load`, `.../unload`, `.../status`, `.../suppression` (GET, PUT), `.../test` (11 paths, 12) |

`health_router` and `jobs_router` have no twin. No client calls a `/v1` core path [E: `rg` over `frontend/src`,
`phone/`, `engine/crates/op_phone_core`, `engine/crates/op_phone_ffi`, `openprocessor`, `scripts/lib/`,
`scripts/bench/`, `scripts/examples/`; the `/v1/models` hits in `setup-openprocessor.sh:3144`,
`scripts/lib/install_summary.sh:43`, `scripts/lib/vlm_switch.sh:194` and `scripts/bench/_eval_fake_endpoint.py:34`
are the VLM server's own OpenAI-style route, not ours, and stay]. The one non-test, non-docs sender is the example
target `Makefile:261` (`/v1/faces/recognize`).

**What A1-1 changes with them** (each line read with `rg` at `86d7d4db35`):

- Code: delete `src/routers/v1.py`; `src/routers/__init__.py` (the `v1_router` import line 32, `__all__` entry line
  48, the docstring line 17); `src/app/factory.py` (the `v1_router` import line 55, the mount and its comment lines
  289-290, and "and no /v1 twin" in the timing comment line 144); `src/routers/_access.py` (the `_v1` helper lines
  29-31 goes; each `*_v1(...)` at lines 71, 110, 125, 136, 147, 377 and in `PREFIX_ACCESS` lines 398-402 becomes the
  plain path list, so no `/v1` access entry is left); `src/routers/health.py` `GET /` (lines 346-361: the
  `api_versions` block names a version scheme that no longer exists and goes; each "(or /v1/...)" text goes);
  `scripts/codegen/export_api_contracts.py:16` docstring ("`/v1` twins included"); `scripts/bench/sqlaudit/load/exclusions.toml:35-36`
  (the `* /v1` row matches nothing after); `frontend/nginx.conf:492` drops `v1` from the not-proxied namespaces
  (before E10 edits that file in wave 3) with `frontend/src/lib/nginxEdge.test.ts:393` and `NOT_PROXIED` in
  `scripts/bench/_accounts_wire.py:82` (its test `tests/bench/test_accounts_eval_rows.py:178-188` compares the two).
- Contracts: `make contracts` (`core.json` loses the 47 paths; no TypeScript type names a `/v1` path [E: `rg /v1/
  contracts/ts frontend/src/lib/types*.ts`]).
- Tests that name a twin (each case removed or re-pointed at the unversioned path; a removed case gets a row in the
  lane's parity ledger): `tests/auth/test_route_access.py:85,88`; `tests/test_faces_disabled_routes.py:17`;
  `tests/test_model_suppression_routes.py:42`; `tests/test_timing_middleware_scope.py:70-73,100` (its own probe
  app; the `/v1/detect/probe` case proves nothing once the prefix is gone); `tests/curation/test_activation_response_models.py:23`
  (the `removeprefix('/v1')` goes); `tests/bench/test_sqlaudit_load_plan.py:104` (an input of the family function:
  use a served core path); `tests/bench/test_accounts_eval_rows.py:169,188`; `tests/test_endpoints.sh:182-337` (every
  `$API_URL/v1/...` call to the unversioned path); `tests/differential/families.toml:265-301` (the `/v1/*` entries
  go; the v0.7 install is asked on its unversioned paths). The removed-routes test
  `tests/routers/test_removed_routes.py` (A1's card) lists the 47 twins as one generated tuple from this table.
- Docs: `docs-site/docs/api-reference/core.mdx:8-9`, `docs-site/docs/getting-started/introduction.mdx:43`,
  `README.md:44,303,347`, `docs/ARCHITECTURE.md:76-78`, `docs/WHITEPAPER.md:48`, `docs/FACE_RECOGNITION_IMPLEMENTATION.md:113-149`,
  `docs/research/cluster_types.md:27`, `CLAUDE.md:49-51` (the sentence "All but `/health` and `/jobs` are also served
  under `/v1`" and "no `/v1` twin"). `docs/CURATION.md:36` ("no `/v1` twin") is left to Q8b (F6 owns that file in
  wave 2).
- Not A1-1's: `Makefile:261` is in F19c's `Makefile` hunk in wave 2 (section 4: F19c owns the `Makefile` in that
  wave); F19c changes it to `/faces/recognize`.

**The Rust front's two twins, deleted by F19b** (as its card says): `POST /v1/ingest`, `POST /v1/ingest/batch`
(`CORE_V1_INGEST_ROUTE`, `CORE_V1_BATCH_ROUTE` and their two `.route(...)` lines in
`engine/crates/op_ingest/src/upload/mod.rs:93-96,162-164`); the `/v1` path of the loop in
`engine/crates/op_api/tests/front/core_ingest.rs:89`; `contracts/json/front_routes.json` regenerated by
`scripts/codegen/front_routes_contract.py`; `tests/test_front_routes_contract.py:39-40`.

**The routes F19 changes** (A1 deletes none of them; part 2 deletes none of them):

| Route | Served by | Lane | Change |
|---|---|---|---|
| `POST /analyze`, `POST /analyze/batch` | `src/routers/analyze.py` | F19a | flags `include_embedding`, `include_face_embeddings`, `enable_ocr` go; `plan` comes; per-branch `status` |
| `POST /ingest`, `POST /ingest/batch` | Rust front, `engine/crates/op_ingest/src/upload/core.rs` | F19b | form flags go; form field `stages` comes |
| `POST /ingest/directory` | `src/routers/ingest/directory.py` | F19b | query flags go; `stages` comes |
| `POST /internal/ingest/v1/uploaded` (not in OpenAPI) | `src/routers/internal/ingest.py`, wire `CoreOptions` in `src/schemas/curation/internal_ingest.py` | F19b | the core `options` the front carries follow `stages` |

Read by F19 and kept unchanged: `GET /ingest/directory/{job_id}` and `POST /ingest/directory/{job_id}/cancel` (the
directory job's status and cancel; F19b's file, no wire change). `GET /query/image/{image_id}` keeps
`include_embedding` (a response option) unless part 2 deletes the route.

#### A0 list, part 2: every other route, and the delete list (lane `v8-api-audit`, at `86d7d4db35`)

**How the callers were found.** Every operation of `core.json` and `curation.json` (918 without the `/v1` twins) and
the 8 routes of `front_routes.json` was matched against the path strings of each client: Cropwright
(`frontend/src`, test files excluded), the phone apps (`phone/ios/Cropwright`, `phone/android/{app,core}`), the
phone core crates (`op_phone_core`, `op_phone_ffi`), the Rust front (`op_api`, `op_ingest`, `op_server`), the CLI
and installer (`openprocessor`, `setup-openprocessor.sh`, `scripts/lib/`), the scripts and examples
(`scripts/curation`, `scripts/library`, `scripts/examples`, `export/`, the other `scripts/*` folders), the bench
clients (`scripts/bench`, `scripts/research`), the release and round scripts (`scripts/release`, `scripts/test`),
`docker/`, `deploy/` (helm, compose overlays, cloud), `monitoring/`, `Makefile`, the nginx edge files, and the links
the server serves (`*_url` and `file_url` fields built in `src/schemas`, `src/services`, `src/domain`). Template
parts (`${scoped()}`, `${globalApi()}`, f-string and shell variables, Swift `\(...)`, Rust `{}`) count as one path
segment; the HTTP method was read from the lines around each call. Tests and docs were not counted; a route named
only in `scripts/bench/sqlaudit/load/exclusions.toml` was not counted either (that file excludes routes, it calls
none). 849 operations matched a caller at once; the other 69 were read by hand, below. Internal routes outside
OpenAPI all have their one caller and stay: `/internal/ingest/v1/*` (6, the Rust front's upload path,
`engine/crates/op_ingest/src/upload/`), `/internal/phone/v1/upload_hooks` (tusd, `docker-compose.yml:683`), the 13
`/internal/photo-path/v1/*` routes of `engine/crates/op_api/src/photo_path/` (`src/clients/photo_path.py`).

**The core API rule.** The unversioned core routes (`/detect`, `/faces/*`, `/embed/*`, `/ocr/*`, `/analyze*`,
`/search/*`, `/query/*`, `/persons/*`, `/ingest*`, `/models/*`, `/jobs`) are the documented inference API
(`README.md` route table, `CLAUDE.md` project overview); their clients are programs outside this repo, so "no caller
in the repo" is not a delete reason for them. They stay unless legacy or a duplicate. This is A0's reading of the
card; the coordinator confirms it with the list.

**Hand-read results that stay (caller found by hand):** `GET /curation/about/license`, `/about/notices` (served
`license_path`, `notices_path`, `frontend/src/lib/components/about/AboutLegal.svelte:39,72`); `GET
/curation/auth/admin_check` (`frontend/nginx-gateway.conf:33`, nginx `auth_request`); `GET
/curation/auth/oidc/callback` (the provider's browser redirect, `src/services/accounts/oidc.py:63`); `POST
/curation/notifications/unsubscribe/{token}` (RFC 8058 one-click from the mail client, `List-Unsubscribe-Post` in
`src/services/sharing/email/compose.py:106`); `POST {P}/events/publish` (`scripts/curation/worker/bulk_writer.py:607`);
`POST {P}/ingest/objects` (`src/services/curation/bulk_ingest/sender.py:256`); `POST
{P}/ingest/sources/{source_id}/events` (the S3 event webhook a bucket calls); `DELETE {P}/ingest/sources/{source_id}`
(`frontend/src/lib/api_ingestSources.ts:50`); `PATCH {P}/crops/{crop_id}/region_meta`
(`frontend/src/lib/annotations/servedRegionSlot.ts:151`); `PUT`/`DELETE /curation/serving_profiles/{name}` and the
`/schema`, `/active`, `/{name}/activate` routes of `cluster_profiles`, `assist_loop_presets`, `near_dup_profiles`
(`frontend/src/lib/api_presets.ts`, one URL builder per kind); `GET`/`hls/*` of library videos (the served playback
URL, `src/services/library/video/playback.py:229`); `GET`/`PUT /models/{model_name}/suppression` (the place
`scripts/lib/retired_env.sh:40-42` sends users of the retired detector-output variables); the core routes the bench
clients call (`/query/duplicates*`, `DELETE /query/image/{image_id}`, `/faces/search`, `/persons*`); the curation
routes only the bench clients call (`POST {P}/ingest/image`, `{P}/library/meanings/build`,
`{P}/library/memories/from_prompt`, `{P}/library/memories_ranking/fit`, `{P}/library/stacks`,
`{P}/library/prints/{print_id}/relayout`, `{P}/region_text/reread`, `{P}/source_backfill/runs`, `POST
{P}/region_profiles`, `GET {P}/pipeline/auto_label/status/{job_id}`, `GET /curation/admin/users/{user_id}`): the card
counts the bench clients as callers. `use_cache` on `/embed/*` (plan 26 P18's candidate) is live: it reaches the
cache in `src/services/inference.py:61` and `src/services/engine_inference.py:705`; it stays. The four routes plan 25
adds (`/curation/admin/settings`, `.../settings/features`, GET and PATCH) are new and kept. No flag E8 moves
(`OP_SCORES_ENABLED`, `OP_SCORES_SHADOW`, `OP_SEMANTIC_SEARCH_ENABLED`, `OP_VIZ_PROJECTION_ENABLED`,
`OP_SELECT_DIVERSE_ENABLED`) gates a route of this list.

**The delete list.** `{P}` is `/curation/projects/{project}`. "Tests" are the files A1 edits or deletes (a deleted
test case gets a row in that lane's parity ledger); every deleted route also leaves `contracts/openapi/*.json`
(`make contracts`) and its `src/routers/_access.py` entry where one exists. No deleted route has a TypeScript type in
`contracts/ts/` or `frontend/src/lib/types_*.ts` [E: `rg` of each response model name].

| # | Route | Verdict and reason | Code (file, handler) | Tests | Docs and other lines | Lane |
|---|---|---|---|---|---|---|
| D1 | `GET /connection_pool_info` | delete: legacy of the Triton gRPC pool; its body advertises `?shared_client=` and `localhost:9600/predict/small`, which do not exist (plan 26 P13) | `src/routers/health.py:452-480` `connection_pool_info`; `get_client_pool_stats` in `src/clients/model_client_manager.py:243` (no other reader) and its import `health.py:26`, docstring `health.py:119` | `tests/auth/test_route_access.py:80`, `tests/auth/test_probes.py:5,35`, `tests/backup/maintenance_cases.json:253`, `tests/differential/families.toml:314` | `docs-site/docs/operations/health-and-stalls.mdx:17`, `docs-site/docs/api-reference/overview.mdx:17`; `_access.py:104`; the namespace `connection_pool_info` in `frontend/nginx.conf:492` with `frontend/src/lib/nginxEdge.test.ts:404` and `NOT_PROXIED` of `scripts/bench/_accounts_wire.py:85`; `scripts/bench/sqlaudit/load/exclusions.toml:31` | A1-1 |
| D2 | `GET /health` | merge into `GET /ready`: the handler is `return await ready()` and its docstring calls it the "Backward-compat alias" (plan 26 P18). `/ready` stays: the readiness probe by its name beside `/live`, the one the helm `readinessProbe` (`deploy/helm/openprocessor/templates/api.yaml:78`) and the CLI's readiness check (`scripts/lib/api_ready.sh`) call | `src/routers/health.py:418-427`; `/health` in `PROBE_ROUTES` (`src/domain/access.py:132`) and `Allowed('/health')` (`src/domain/maintenance.py:71`); the module docstring line `health.py:10` | the tests that call `GET /health` move to `/ready`: `rg -l -P "[\"'/]health[\"'?]" tests` less the `/curation/.../health` ones, `tests/test_endpoints.sh`, `tests/differential/families.toml`, `tests/backup/maintenance_cases.json`, `engine/crates/op_server/tests/process.rs:207` (a probe path argument; it stays valid for any path, A1-2 reads it) | callers moved to `/ready`: `openprocessor:397,422`, `setup-openprocessor.sh:3153`, `scripts/lib/setup_services.sh:96,136,259`, `scripts/lib/cli_dev.sh:76`, `scripts/lib/install_summary.sh:35`, `scripts/release/acceptance_phases.sh:28-30`, `docker/test/compose.yml:435`, `scripts/bench/_accounts_wire.py:50,79`, `scripts/bench/suite_probes.py:279`, `scripts/bench/label_op_probe.py:220`; docs pages naming the API's `/health` (`rg -l -P "(:4603\|API_PORT\}?\|API_URL\}?)/health\b\|GET /health\b\|\`/health\`" docs-site/docs README.md INSTALLATION.md docs CLAUDE.md`: 20 files at `86d7d4db35`) | A1-2: its lines in `openprocessor` and `setup-openprocessor.sh` are own lines merged after E4a and before DS1 (section 4's installer chain); the docs sentences are A1-2's, before Q8a and Q8b |
| D3 | `GET /clusters/stats/{index}` | delete: legacy of the retired FAISS index (the wire still serves `faiss`, `is_trained`, `trained_at`, `empty_clusters` always 0, `index_name`); the same clusters of the core library are served by `GET /curation/projects/core/clusters` and `.../clusters/{cluster_uid}` (`bind_core` binds the same project, `src/routers/core_binding.py`) | `src/routers/clusters.py` (whole file: the three handlers, `FaissStats`, `ClusterStatsResponse`, `ClusterMembersResponse`, `BalanceCheckResponse`), `src/services/core_clusters.py`, `src/db/repos/core_cluster_reads.py` (only these read it); `clusters_router` in `src/routers/__init__.py` and its two mount lines in `src/app/factory.py` (`/v1` one goes in part 1); `src/services/core_paging.py:3` docstring | `tests/test_core_clusters_routes.py`, `tests/test_cluster_route_order.py`, `tests/db/test_core_cluster_reads.py`, `tests/db/test_core_cluster_stats_rollup.py`, the cluster cases of `tests/test_core_routes_golden.py` (F19a's file in wave 2), `tests/db/test_core_people_plans.py` and `tests/library/test_media_kind_reads.py:800` (their `core_cluster_reads` lines), `tests/test_faces_disabled_routes.py` (its `/clusters` lines), `tests/differential/families.toml` (`/clusters/*`) | `README.md:331`, `docs-site/docs/api-reference/core.mdx` (the clusters section), `docs/research/cluster_types.md:27`; `/clusters` in `PREFIX_ACCESS` (`_access.py:401`); namespace `clusters` in `frontend/nginx.conf:492`, `nginxEdge.test.ts`, `_accounts_wire.NOT_PROXIED`; `scripts/bench/sqlaudit/load/project_operator.py:116` | A1-2, after F19a (its golden test) |
| D4 | `GET /clusters/balance/{index}` | delete: advises a "rebalance" no route can start (its docstring: "The beat tick starts new runs by itself") | as D3 | as D3 | as D3 | A1-2 |
| D5 | `GET /clusters/{index}/{cluster_id}` | delete: as D3 | as D3 | as D3 | as D3 | A1-2 |
| D6 | `DELETE {P}/crops/{crop_id}/label` | delete: its docstring calls it the "legacy Undo route", the same step back as `POST {P}/crops/{crop_id}/label/undo` (plan 26 P18); no client calls it (Cropwright's label writes are `PUT .../label`, `.../label/undo` and the label-op jobs) | `src/routers/curation/label_undo.py:93-107` `unlabel_crop`; the `require_history=False` path of `step_back` if nothing else passes it (A1-1 reads `src/services/curation/` for it) | `tests/curation/test_label_undo_routes.py:91`, `tests/live/test_live_labels.py:127` (pending wave run), `tests/test_contract_typed_responses.py:91`, `tests/curation/cross_project_leak/_route_tables.py:87` | `docs-site/docs/api-reference/curation.mdx:242`, `docs/design/curation_api_contract.md` (its row) | A1-1 (after F14, the route tables) |
| D7 | `PUT {P}/crops/batch_regions` | delete: no client (Cropwright writes boxes per crop, `PUT {P}/crops/{crop_id}/regions`, and bulk states through `POST {P}/regions/batch_status`) | `src/routers/curation/regions_boxes_edit.py:209-235` `batch_set_crop_regions`, `ItemBatchRegionsRequest` (line 62) and its branch in `_check_put_status` (line 150); `route='PUT /crops/batch_regions'` in `src/config/region_state.py:182`; docstrings `src/domain/claim_builders_region.py:193`, `src/services/curation/region_box_edits.py:187`, `region_writes.py:3`, `src/routers/curation/_region_write_models.py:46` | `tests/curation/test_regions_boxes_edit.py`, `tests/curation/test_no_profile_gating.py`, `tests/curation/test_wire_contract.py`, `tests/test_contract_typed_responses.py`, `tests/live/test_live_regions.py` (pending wave run), `tests/curation/cross_project_leak/_route_bodies.py`, `frontend/src/lib/contract/endpointCatalog.test.ts:798-803` | `docs-site/docs/api-reference/curation.mdx`, `docs-site/docs/guides/multi-box-regions.mdx`, `docs/ARCHITECTURE.md`, `docs/design/curation_api_contract.md` (their `batch_regions` lines) | A1-1 (after F14) |
| D8 | `POST {P}/cluster/umap/rebuild` | delete: legacy of a retired path; it refits a UMAP reducer and writes `projects/<slug>/umap/<state_id>.bin`, which nothing reads (`get_or_fit_reducer` and `load_reducer` have no reader outside `embedding_reduce.py` and the route); no client (the combine and import `next_steps` already serve `POST {P}/clusters/runs`, `src/services/curation/next_steps.py:20-35`) | `src/routers/curation/umap.py`, `src/routers/curation/_umap_models.py`, its mount; `src/services/curation/clustering/embedding_reduce.py` and `umap_state.py` (dead with the route; A1-1 confirms with the vulture and dead-code hooks); docstring `src/routers/curation/viz.py:12-13` | `tests/curation/test_umap_keeps_the_legacy_layout.py`, `tests/curation/test_umap_small_pool.py:72`, the reducer cases of `tests/curation/test_cluster_backend_nonblocking.py:28-46` and `test_clustering_narrow_excepts.py:11-34`, `tests/curation/cross_project_leak/_route_tables.py:184`, `tests/test_response_models_pin_wire_keys.py:41,273`, the `umap.py` line of `tests/integration/test_labeler_route_parity.py:55`; `frontend/src/lib/contract/endpointCatalog.test.ts:283-305` (the combine override names this path; it becomes `/clusters/runs`, the step the server serves) | `docs-site/docs/api-reference/curation.mdx:311`, `docs/design/curation_api_contract.md:1572`, `docs/research/cluster_types.md` | A1-1 (after F14) |
| D9 | the `max_workers` query parameter of `POST /ocr/batch` | delete the parameter (not the route): "Unused (the engine does the parallel work)", `del max_workers  # kept for the documented signature` (`src/routers/ocr.py:256`); this is the dead parameter plan 26 P18 meant (its `embed.py:230` reference is stale) | `src/routers/ocr.py` (the parameter and its docstring line) | none sends it [E: `rg max_workers tests` has no `/ocr/batch` case] | `docs-site/docs/api-reference/core.mdx` (the OCR section) | A1-1 |

**Not deleted, for the owner (built server features with no screen and no client).** Each of these is finished,
tested server work that no client reaches. The card's "no client" rule would delete them; A0 does not, because
each is a feature of the library or of a project that only lacks its screen, and deleting it loses the work.
Recommended: keep the routes in 0.8.0, file one GitHub issue per screen for after the release (scope freeze); the
owner may instead name any of them for deletion, and A1-2 then deletes it with the same columns as above.

| Route(s) | What it does | Evidence of no client |
|---|---|---|
| `POST {P}/library/calendar/accounts/caldav` | connects a CalDAV calendar (iCloud, Nextcloud, Fastmail) | `frontend/src/lib/api_libraryCalendar.ts` connects Google and ICS only |
| `PUT {P}/library/calendar/events/{calendar_event_id}/person` | links a birthday entry to a person | no caller |
| `GET`/`POST {P}/library/videos/{image_id}/clip`, `PUT`/`DELETE {P}/library/videos/{image_id}/trim` (and the served `.../clip/file`) | trim a video and save a copy of its trim or highlight | only `scripts/bench/_video_eval_names.py:88` reads `GET .../clip` |
| `DELETE {P}/library/prints/{print_id}` | deletes a print document and its files | the prints screens edit pages (`PageActs.svelte`) but never delete a document |
| `POST {P}/ingest_profiles/{name}/clone`, `DELETE {P}/ingest_profiles/{name}` | clone and delete an ingest profile | the other config kinds have `createCloneDeleteFlow`; ingest profiles do not |
| `PUT {P}/location_policy` (`GET` only bench) | changes what ingest keeps of a photo's location | no screen writes it |
| `culling_profiles`, `meaning_sets`, `memories_profiles`: list, `{name}` GET/PUT/DELETE, `schema` (15 operations) | the revisioned config documents of culling, things and memories | only bench clients (`scripts/bench/library_eval_memories.py:238`, `sqlaudit/load/project_operator.py:86-88`) |
| `POST {P}/region_text/vote` | re-runs the plate-text vote by hand (a periodic task also runs it) | no caller |
| `POST {P}/ingest/objects/presign` | a time-limited URL of an S3 original behind a stored reference | no caller at all; A0 recommends deleting this one (no screen planned) |

**A defect found (not an API deletion; for the coordinator).** The unsubscribe link of every notification email
is `{public}/curation/notifications/unsubscribe/{token}` (`src/services/periodic/share_notify.py:217`). A person who
clicks it gets the JSON of `GET` (`UnsubscribeView`) and is not unsubscribed: there is no confirmation page in
Cropwright, and `getUnsubscribe` (`frontend/src/lib/api_sharing.ts:368`) has no caller. Mail clients that use the
one-click `POST` work. A fix lane either adds the confirmation page (Cropwright route plus the link pointed at it) or
makes the link a page the API serves; it is a sharing fix, not part of A1.

**F19 and A1 do not overlap.** No route of the delete list is one F19 rewrites (part 1's table); D9 is in
`src/routers/ocr.py`, which F19 does not own. `GET /query/image/{image_id}` stays, so F19 keeps its
`include_embedding`.

### A1-1 and A1-2 API surface cleanup [`v8-api-cleanup-1`, `v8-api-cleanup-2`] (Sonnet, effort high; A1-1 wave 2 after A0, 4 to 5 h, no Rust build; A1-2 wave 3 after the lanes that owned its files, 3 h)

- **Starts after:** A1-1 after A0's list is confirmed and F14 has merged (both edit the cross-project route tables);
  A1-2 after the lanes A0's list names for its files.
- **Files it owns:** the routes, handlers, wire models and services A0's list names, and only those (A1-1: files no
  lane of waves 1 and 2 owns; A1-2: the rest); `src/routers/v1.py` and its mounting
  (`src/app/factory.py`, `src/routers/__init__.py`), deleted by A1-1 (the Rust front's two `/v1` ingest routes are
  F19b's, in the same wave: its card says so); a Rust route A0's list deletes outside `op_ingest`
  (`engine/crates/op_api/src/routes.rs`) goes to A1-2, which then takes one Rust build slot of wave 3;
  `src/routers/_access.py` entries of deleted routes; `contracts/` (`make contracts`); the frontend types and contract
  tests of deleted routes; the tests and docs that name them (`tests/test_endpoints.sh`, `tests/auth/test_route_access.py`,
  `tests/differential/families.toml` (the v0.7 install is asked on its unversioned paths, which 0.7.0 also serves),
  `docs-site/docs/api-reference/core.mdx`, `docs-site/docs/getting-started/introduction.mdx`).
- **Red first:** one test of the deleted routes (new `tests/routers/test_removed_routes.py`, the list in one tuple that
  A1-1 and A1-2 each add their lines to: each path answers 404 on the app and is in neither OpenAPI file), red while
  a deleted route is still mounted. The served route set itself is already pinned by `contracts/` and
  `make contracts-check`, so no second list of kept routes is written. `endpointCatalog.test.ts` stays green (no
  frontend call to a deleted route).
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, the Rust front's tests through
  `scripts/dev/native_cargo.sh`, vitest on touched frontend files, `scripts/docs/check_docs_vs_code.py` on touched pages.
- **CHANGELOG and upgrade notes (handed to Q9):** every deleted route and what to call instead.
- **Done when:** the removed-routes test is green on A0's list and the light checks pass.
- **Pending wave run:** `py-offline`, `fe-unit`, `py-live`, `py-differential`, `rust-stack`, `fe-e2e` (round R).

### DS1 Delete the DeepStream video services after the video gate [plan 07 L6, `v8-ds-delete`] (Sonnet, effort high; wave 3, only if the video gate C4 passed before wave 3 starts, after F4, F16b, F17b, F19c and plan 25's E4a merge (E4a is the last lane before it on the installer, the compose files and the `Makefile`); 5 to 6 h; Opus review before merge: it removes services)

- **Starts only when** the coordinator records C4 as passed (plan 21). If C4 failed, nothing is deleted and the owner
  decides. If C4 has no verdict when wave 3 starts, this lane does not run in the coding window: the owner decides
  whether it runs in the fix round C1 or after the tag (plan 21, owner items; recommended: after the tag).
- **What goes [E, the first step re-lists it]:** the C++ video engine and its image (`engine/video_engine/**`,
  `docker/video-engine/**`), the services `video-engine-0` and `video-engine-1` (`docker-compose.yml`,
  `docker-compose.dev.yml`, `docker/test/compose.yml`, `docker/test/compose.built.yml`), the DeepStream half of the
  installer's `video` tier (`setup-openprocessor.sh`: the tier stays and turns video analysis on, served by the frame
  engine; its two services, its licence prompt, the `video` key of `--gpu-plan` and the `VIDEO_ENGINE_*` settings
  go; their rows in `src/config/env_catalog.toml`, not `env.template`, which is generated after plan 25's E1b;
  `release-manifest.txt`), the scrape targets in `monitoring/prometheus.yml`,
  the tier `video-engine-ctest` (`scripts/test/tiers.toml`, its build in `scripts/test/lib/round_build.sh`, its row in
  `scripts/codegen/check_tier_matrix.py`), the DeepStream INT8 path `export/video_quantize.py` with its tests, the
  DeepStream arm of the bench bed where no row of step C8 still needs it (`docker/bench/three_stacks/`; the lane
  checks the C8 list of plan 21 first), the DeepStream entries of `ATTRIBUTION.md` and
  `docs-site/docs/reference/licenses.mdx`, and the retired settings added to `src/config/retired_env.py` and its
  four twins (plan 24, card Q3b lists the five files).
- **What stays:** the frame engine's video path and its gRPC contract (`engine/crates/frame_engine/src/video/**`,
  `scripts/codegen/video_engine_stubs.py`): `OP_VIDEO_ENGINE_URLS` now points at the frame engine. The tracker's
  NVIDIA reference fixtures (`engine/crates/gpu_track/tests/fixtures/nvidia/`), used by the tracker tests.
  **`nvidia-modelopt` stays**: the TensorRT engine builds use it (`export/trt/backend.py`
  `convert_to_mixed_precision`, `export/trt/streaming_reference.py`, `export/pe_quantize.py`), so `onnx` and its
  allowlist lines stay as LD2 left them.
- **First step, before any delete:** the inventory, in the lane's report:
  `rg -l "video-engine|video_engine|deepstream|DeepStream" --glob '!docs/design/**' --glob '!CHANGELOG.md'`, each hit
  marked goes, stays (with the reader that keeps it) or reworded. The coordinator confirms the list; then the deletes.
- **Files it does not own:** `README.md`, `INSTALLATION.md`, the services table of `CLAUDE.md` and the docs-site pages
  (Q8a and Q8b, which start after this lane merges when it runs in wave 3, and take its list of sentences to
  remove); `CHANGELOG.md` (Q9).
- **Read first and cite:** plan 07 card L6 ([07_deployment_layouts_plan.md](07_deployment_layouts_plan.md)); Docker
  Compose profiles (https://docs.docker.com/compose/how-tos/profiles/); the C4 result rows by id.
- **Red first:** a compose test under `tests/compose/` that no service, image key or setting of the DeepStream engine
  is left (red before the delete); the installer test that `--tiers video` no longer asks the licence question and
  the video settings point at the frame engine; the retired-settings test for each removed setting.
- **Light checks:** touched pytest files (`tests/compose/`, `tests/installer/`, `tests/config/`), `bash -n`, shellcheck
  and shfmt on touched scripts, the tier matrix check, `docker compose config` on each touched compose file (it
  parses, it starts nothing).
- **Standards:** no shim, no service left behind a profile "just in case"; fail closed (a video request with no
  frame engine answers the engine's refusal).
- **CHANGELOG and upgrade notes (handed to Q9):** the removed services and settings, and what an install that had
  the `video` tier sees after the upgrade.
- **Done when:** the compose and installer tests are green, the inventory has no unmarked hit, and the Opus review
  has no blocking finding.
- **Pending wave run:** `py-offline`, `py-image`, `acceptance` (its video phase with `OP_R3_VIDEO_DIR`),
  `acceptance-upgrade` (a 0.7.0 install upgrades cleanly with the services gone), `install-trt`, `rust-gpu-device`
  (round R; the tier `video-engine-ctest` is gone with the engine).

## 4. Files more than one lane touches, and the order

Section 2's shared registries (one line each, merged hunk by hunk) are not repeated. Everything else that two lanes
touch is here, the cards of plan 25 (E1a to E11) included; a lane never starts on a file while the lane before it in
this table is open. "Own lines" means disjoint hunks that may be open at the same time. The layout lane (plan 26)
merges before wave 1 and is before every row.

| File | Order (earlier lane merges first) |
|---|---|
| `engine/Cargo.lock` (generated) | F1, then F2; regenerated at each later Rust merge |
| `src/services/curation/ingest_gpu_decode.py` | F2 (wave 1), then F7a (wave 2) |
| `src/services/engine_inference.py` | F2 (wave 1), then F19a (wave 2) |
| `src/domain/processing_plan.py` | F7a and F19a in wave 2, disjoint parts (F7a: `FACE_BRANCHES` and the workspace branch set; F19a: the `analyze` and `analyze_batch` entries), merged hunk by hunk |
| `engine/crates/frame_engine/tests/host_need.rs` | F1 (wave 1), then F5 (wave 2) |
| `frontend/src/lib/settings/hubNav.ts`, `frontend/src/routes/admin/` | F12 (wave 1), then PD3 (wave 2), then E11 (wave 3) |
| `frontend/src/lib/settings/settingsNav.ts`, `frontend/src/lib/projects/projectPanels.ts` | PD3 (wave 2, only if it edits them), then E8b (wave 3) |
| `openprocessor`, `setup-openprocessor.sh` (**the installer chain**) | LD1 (wave 1), then F17b (wave 2), then E4b, then E4a (wave 3), then DS1 and E9b (one line) when they run, then Q8b (help texts and messages only) |
| `scripts/lib/cli_core.sh` | LD1 (wave 1), then E7 (wave 2), then Q8b (wave 3) |
| `scripts/lib/config.sh` | E3 (wave 2), with E5's `HF_TOKEN` lines (own lines), then E4a (wave 3) |
| `scripts/lib/env_generator.sh`, `footprint.sh`, `cli_footprint.sh`, `cli_gpu.sh`, `host_sizing.sh`, `compose_files.sh`, `scripts/setup.sh` | E4a (wave 3), then Q8b for the help texts of the `cli_*.sh` files |
| `scripts/lib/retired_env.sh` | E2 (wave 1: the two new lists and their handling in `migrate_retired_env`), then own entries: E3, E5, E6, E7, E8 (wave 2), E9a, E10, E9b, DS1 (wave 3) |
| `release-manifest.txt` | F17b (wave 2), then E4b and E4a (wave 3, one line each), then DS1 |
| the root compose files (`docker-compose.yml`, the home and GPU-arbiter overlays) | own lines in wave 2 (E5 the secret mounts, E6 its pass-through lines), then E4a (wave 3: every `env_file` list), with E10's pass-through lines (own lines), then DS1 |
| `docker/test/compose.yml` and the other harness overlays | own lines: E5, E6, E7 (the OIDC overlays), E8 (wave 2), E9a, E10, E9b (wave 3), then DS1 |
| `env.template` | E1b (wave 2) makes it generated; before that a lane adds its own line, after that no lane edits it (the catalog row instead) |
| `scripts/docs/check_docs_vs_code.py`, `tests/test_docs_vs_code.py` | E1a (wave 1) only |
| `src/config/curation.py` | own fields in wave 2 (E3, E6, E8), then E9a and E10 (wave 3, own fields) |
| `src/config/detection_profile.py`, `src/config/ingest_profiles.py`, `src/services/curation/ingest_detector.py` | E9a (wave 3), then E9b; PD2 and F7a only read them |
| `src/services/system_capabilities.py` | PD1 (wave 1: `_model_upload`), then E8 (wave 2: the semantic-search rule) |
| `src/services/phone/hints.py` | LD3 (wave 1), then E6 (wave 2) |
| `src/app/factory.py` | A1-1 (the `/v1` mount) and E6 (the mail start check) in wave 2, own lines |
| `src/routers/curation/scores.py`, `viz.py`, `probe.py`, `_search_params.py`, `library_videos.py`, `auth.py` | E6, E7, E8 (wave 2, each its own files); a route A0 deletes in one of them goes to A1-2 (wave 3), and E8 does not move the flag of a route A0 deletes |
| `scripts/release/acceptance_run.sh`, `scripts/release/acceptance_phases*.sh` | LD6 (wave 1), then own lines in wave 3: E4a (the upgrade seed and check), E9a and E9b (their variables), DS1 (the video phase) |
| `scripts/examples/wheel_example_live.py`, the bench clients | F16a (wave 1), F19c (wave 2), then E10 (wave 3: the prefix) |
| `docs-site/sidebars.ts` | own lines: E1a (wave 1), E1b (wave 2), PD4 (wave 3) |
| `docs-site/docs/configuration/*`, `docs-site/docs/operations/accounts-and-sign-in.mdx` | E1a, E1b; E11; Q8a leaves them alone |
| any other docs page, `README.md`, `INSTALLATION.md` | the plan 25 card that retires a variable rewrites the sentences that name it (plan 25 section 5), then Q8a and Q8b, which start after E6, E7, E8, E9a, E10 and E11 (and E4a for Q8b; DS1 and E9b when they run) |
| `Dockerfile` | F17a (wave 1, one `COPY` line), then DS1 (wave 3) |
| `scripts/test/lib/round_install.sh` | LD6 (wave 1), then F16b (wave 2) |
| `scripts/test/test_inputs.env.example`, `scripts/test/lib/round_preflight.sh` | LD3 (wave 1), then F16b (wave 2) |
| `scripts/test/tiers.toml` | F16b (wave 2), then DS1 (wave 3) |
| `Makefile` | F16a (wave 1, one target), then F19c (wave 2), then E4a (wave 3: the compose command), then DS1 |
| `docker/bench/three_stacks/up.sh`, `config.env` | F4 (wave 1), then DS1 (wave 3) |
| `tests/curation/cross_project_leak/_route_tables.py`, `_route_bodies.py` | F14 (wave 1), then A1-1 (wave 2), then A1-2 (wave 3); E8 adds its two routes (wave 2, own lines) |
| `src/routers/curation/assist_loop.py` and the loop's wire models | F14 (wave 1); F15 (wave 2) reads the merged contract |
| `src/routers/curation/config_vocabulary.py`, `src/services/curation/video_processing_facts.py`, `src/schemas/curation/processing.py` (the video detectors), `src/db/repos/model_uploads.py` | PD2 (wave 1); A1 leaves them alone |
| `src/domain/model_families.py`, `export/export_worker.py`, `export/export_tasks.py`, `export/weights/yolo.py`, `export/weights/yolo_onnx.py`, `src/services/models/native_export.py`, `src/services/models/model_export.py`, `engine/crates/yolors/src/arch/spec.rs` | PD1 (wave 1) only |
| `src/routers/models_export.py`, `src/schemas/models.py`, `src/services/models/model_export_jobs.py` | PD1 (wave 1), then A1-2 (wave 3) for a model route A0 deletes |
| `.pre-commit-config.yaml`, `scripts/codegen/generate_contracts.py` | PD1 and E1a (wave 1: one hook each, PD1 one generator line; own lines); a later lane adds only its own lines |
| `engine/crates/frame_engine/src/video/analysers.rs` and its video service tests | PD5 (wave 2) only |
| `frontend/src/lib/api_models.ts`, `frontend/src/lib/types_models.ts`, `frontend/src/lib/contract/modelsContract.test.ts` | PD3 (wave 2); a model route A0 deletes goes to A1-2 |
| `docs-site/docs/api-reference/core.mdx` | F19a, F19b and A1-1 in wave 2 (their own sections, hunk by hunk), then PD4 and A1-2 (wave 3, own sections) |
| `docs-site/docs/developer-guide/image-engine.mdx` | F6 (wave 2), then Q8a (wave 3) only for DS1's sentences |
| `docs-site/docs/guides/projects.mdx` | F7b (wave 3); Q8a leaves it alone |
| `docs-site/docs/guides/library-videos.mdx` | F9 (wave 3); Q8a leaves it alone |
| `docs/CURATION.md` | F6 (wave 2), then the sentences of plan 25's cards, then Q8b (wave 3) |
| `contracts/**` (generated) | every lane with a wire change; regenerated by the coordinator on a conflict |

