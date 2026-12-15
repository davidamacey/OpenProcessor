# Plan 26: code and repo-layout audit, and the fix lanes

Status: **15 Dec 2026: wave a (A1, A2, A4, A6, A8, A9) coding on `int/v080` at `1d805b7e6e`; wave b (A3, A5) and c (A7) wait on A1. Coordinator decisions on the section 6 questions: OQ-B rename in 0.8.0 as one lane after the feature waves; OQ-C delete the redirect (inside A8); OQ-A and OQ-D wait on the owner.** Written 15 Dec 2026 by lane `v8-fable-code-audit` against `int/v080` at `8ebd5cdbe5`. Every name, path and line below was read with `rg` at that commit; line numbers drift, so a lane finds code by symbol and stops on a mismatch. **[E]** read or counted at that commit, **[P]** this plan's design, **[U]** unknown until the lane reads it. Master plan and waves: [21_release_finish_plan.md](21_release_finish_plan.md). The cleanup round this audit follows: [24_repo_quality_plan.md](24_repo_quality_plan.md). Env work is [25_env_minimal_plan.md](25_env_minimal_plan.md) and is not repeated here. The rules every lane follows: [`docs/development/code_standards.md`](../../development/code_standards.md).

## 1. What was asked, and how it was checked

The owner wants a clean, release-ready repository before the feature waves start: no dead or duplicate code, folders named for what they hold, and setup steps a new person can run. The cleanup round of plan 24 (lanes Q1 to Q6, C2) pushed the ratchets toward zero. This audit looks for what the ratchets cannot see: code only tests use, crates nothing ships, rules written twice, guards that go silent when a file moves, docs that describe removed parts, and the layout decisions the owner has taken.

Method: `rg` over the tracked tree for every reader of a moved or suspect name; the dependency lines of every `Cargo.toml`; the dispatch tables of `openprocessor` and `scripts/setup.sh`; `release-manifest.txt` of 0.7.0 (`dist/release-v0.7.0-r4/`) against today's; read-only runs of `scripts/codegen/check_unreferenced_files.py` and `scripts/docs/check_docs_vs_code.py` (both clean). Three read-only sub-audits (Python, Rust and frontend, setup and docs) produced candidate lists; every finding kept below was re-checked against the tree by the auditor. Nothing was built, started or deleted.

Official pages relied on:

- Docker Compose, "Merge Compose files" (<https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/>): with several `-f` files "all paths must be defined relative to the base file", the first `-f`; "paths in override files are not resolved relative to the override file's own location". So an overlay moved to another folder keeps `./secrets`, `./.env` and `context: .` unchanged as long as `docker-compose.yml` stays first. `include` and `extends` resolve against the declaring file; no overlay uses either [E].
- pip, "Requirements File Format" (<https://pip.pypa.io/en/stable/reference/requirements-file-format/>): `requirements.txt` "is usually what these files are named (although, that is not a requirement)".
- Trivy, "Python" coverage (<https://trivy.dev/latest/docs/coverage/language/python/>) and "Skipping files", `--file-patterns` (<https://trivy.dev/latest/docs/configuration/skipping/>): the pip analyzer reads files named `requirements.txt`; another name needs `--file-patterns "pip:<regex>"`.
- Dependabot, "Supported ecosystems", pip (<https://docs.github.com/en/code-security/dependabot/ecosystems-supported-by-dependabot/supported-ecosystems-and-repositories>): "Dependabot supports updates to any `.txt` file" of a configured directory.

## 2. Findings

Severity: **blocking** = a new user or developer fails on a documented step, or a guard stops checking; **should** = wrong, misleading or against the standards, fix before the release; **nit** = tidy-up. "Lane" names the card of section 4, or the existing lane of plan 24 that owns the file.

### 2.1 Repo layout

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| L1 | 10 tracked overlays at the root: `docker-compose.{backup-nas,data-dir,dev,docs,gpu-arbiter,gpu-clustering,home-dev,home,pgbouncer,quarantine}.yml`; readers in appendix A (109 files) | Owner decision: only `docker-compose.yml` stays at the root | should | move to `deploy/compose/` (A1) |
| L2 | 11 tests and 2 checker sites read the compose files with a root glob: appendix A.2 (for example `tests/compose/test_no_container_name.py:15`, `tests/test_no_triton.py:109`, `scripts/docs/check_docs_vs_code.py:253,287`) | After L1 each of these would silently check the base file only: the guard stays green and checks nothing | blocking (for L1) | one helper that lists base plus overlays, and a test that it finds all ten (A1) |
| L3 | `Makefile:19,23,134` build their own `-f` list; `scripts/lib/compose_files.sh:302-361` `compose_file_args` is "the one list" (`docs-site/docs/developer-guide/deployment.mdx:21`) | The same rule written twice and diverged: `make up` adds no `home`, `home-dev`, `backup-nas`, `source-roots` or `quarantine` overlay, so it recreates `api` without the quarantine mount and `backup-worker` without the NAS mount; `layout-guard` (`Makefile:63`) covers the home layout only | should | the Makefile takes its list from `compose_file_args`, as it already takes `OP_MODEL_PRELOAD` (`Makefile:49`) (A1) |
| L4 | `docs-site/docs/developer-guide/deployment.mdx:31` says the PgBouncer overlay is "added when `OP_DB_POOLER=pgbouncer`"; `compose_file_args` has no such branch; `INSTALLATION.md:465` and `docker-compose.pgbouncer.yml:14` start it with a bare `docker compose -f ... up -d` | The next `./openprocessor start` (`openprocessor:249`, `dc up -d --remove-orphans`) removes `pgbouncer` as an orphan and recreates the services without the pooled settings; the docs table states a trigger that does not exist | should | add the branch to `compose_file_args` (scale layout, file present, `.env` has `OP_DB_POOLER=pgbouncer`), red first in `tests/installer/test_compose_file_list.py` (A1) |
| L5 | `setup-openprocessor.sh:866` `install_staged` copies the new release's files and removes none; 0.7.0 manifest against today's: `docker-compose.home-backup-nas.yml`, `docker-compose.home-data-dir.yml`, `export/build_pe_trt.sh`, `scripts/lib/{download,export,export_steps,model_stamps,triton_load}.sh`, `scripts/lib/trt_engine_batch.tsv`, `onnx_assets/**`, `native/video_engine/**` are dropped | An upgraded install keeps every file a release dropped; `src/services/backup/sources.py:130` then backs up stale overlays, and after L1 five more stale overlays sit beside the base file | should | prune "old manifest minus new manifest" after `backup_install` copied them, red first in `tests/installer/` (A1) |
| L6 | `requirements.txt`, `requirements-{test,ml,export,bench}.txt` at the root; path readers in appendix B | Owner decision: one `requirements/` folder | should | move, same file names (A2) |
| L7 | `scripts/codegen/baselines/test_skips.txt:24`: `tests/bench/test_sqlaudit_load_plan.py` "needs locust ... NO tier installs it, so this test never runs" | A test that never runs is not a test (standards section 3) | should | A2 step 7 |
| L8 | Default weights folder is `./pytorch_models` while the other model caches default to `./cache/...`: `scripts/lib/bind_dirs.sh:55`, `docker-compose.yml:264,435,2122,2165,2221`, `docker-compose.home.yml:194`, `docker-compose.dev.yml:242`, `docker/test/compose.yml:1045`, `env.template:1804` | Two weights locations on an install with no `OP_MODEL_CACHE_DIR`; a tracked root folder that only holds `.gitkeep` | should | default becomes `./cache/pytorch_models`, the installer moves an existing folder once (A3) |
| L9 | `models/yolov11_small_end2end/labels.txt` is the only file of that folder (no `config.pbtxt`); no code opens it; `src/domain/display_names.py:33` names the model; `scripts/research/bench3/models.py:40` reads an untracked `1/model.onnx` there | A model folder nothing can load, and a display name for it | nit | delete the file and the display-name row (A4) |
| L10 | The other 24 folders of `models/` all have readers (table in section 3.4) | none | - | keep |
| L11 | `deploy/helm/README.md:5` and `docs-site/docs/deployment/kubernetes.mdx:11` already say the chart is checked by rendering and "has not run on a cluster"; `deploy/helm/README.md:3,5` still say "Triton with the frame engine in one GPU pod" and "the fake Triton of `docker/test/`" | The owner's note exists; two sentences name a removed part | nit | wording, handed to LD1 which owns the file (section 5) |
| L12 | `benchmarks/` (2 Go programs, `scripts/benchmark.py`, `scripts/detect.lua`, empty `results/`) beside `scripts/bench/` (the real harnesses), `docker/bench/` and `docs/benchmarks/`; `benchmarks/ingest_benchmark.go:211,493,670` still clear OpenSearch on port 4607; none of its callers sends a credential (S4) | Four places named for benchmarks; this one is the oldest and partly dead | should | move the Go tool to `scripts/bench/ingest_go/`, delete the dead parts, remove the root folder (A5) |
| L13 | `tools/mac_build.sh` is the only file of `tools/`; readers `.pre-commit-config.yaml:792,812`, `scripts/test/lib/round_mac.sh:4,13,47`, `scripts/dev/compare_screens.py:6`, `docs/PHONE.md:206` | A top-level folder for one script | nit | move to `scripts/dev/mac_build.sh` (A5) |
| L14 | `.gitignore:158` `docker-compose.*.yml` is not anchored | It also matches `deploy/compose/docker-compose.*.yml`: a new overlay there would be ignored without a word | should (for L1) | anchor to the root, drop the nine negations (A1) |

### 2.2 New-user and developer setup

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| S1 | `INSTALLATION.md:938-939`, `scripts/README.md:41-42`, `docs-site/docs/getting-started/quick-start.mdx:112` document `scripts/setup.sh --skip-export` and `--skip-download`; the parser (`scripts/setup.sh:93-121`) has `--profile --gpu --footprint --skip-models --skip-start --force --curation` | The documented source install stops with "Unknown option" | blocking | docs name `--skip-models` (Q8b, Q8a, A7) |
| S2 | `./openprocessor export` appears in the help example (`scripts/lib/cli_core.sh:678`), in served error messages (`src/services/config_store/profile_dependency_checks.py:166`, `src/services/config_store/ingest_profile_validation.py:202`) and in docs; the dispatch (`openprocessor:436-566`) has no `export`. `src/services/models/model_readiness.py:128,146` tell the user to run `make export-mobileclip` and `make export-paddleocr`; the only export target is `export-video-models` (`Makefile:640`) | The product tells a person to run commands that do not exist | blocking | messages name `./openprocessor models install --only <group>` (A4 for `src/`, Q8b for the CLI help and docs) |
| S3 | `scripts/setup.sh:221-235`: when the pull fails it runs `dc build`; the root `Dockerfile:45` takes ffmpeg from the local image `op-local/ffmpeg-base:...`, which only `make ffmpeg-base` builds (`Makefile:192-194`); `make build` and `make dev-up` depend on it, `scripts/setup.sh` does not | The documented build fallback of the source install cannot work on a fresh host | blocking | `scripts/setup.sh` runs `scripts/release/build_ffmpeg_base.sh` before its build loop; INSTALLATION says so (A5, Q8b) |
| S4 | `README.md:213` and `docs-site/docs/getting-started/quick-start.mdx:76` show `curl -X POST .../detect -F image=@...` as the first result; `/detect` is access class `inference` (`src/routers/_access.py:398`). `Makefile` has 33 `curl` lines and one `Authorization` header (`Makefile:658`); `tests/test_endpoints.sh` and `benchmarks/` send none | The first command a new user runs answers 401, and so do `make test-detect`, `test-all`, `bench-*` | blocking | docs show the API key first (Q8b, Q8a); the make targets send `Authorization: Bearer $$OP_API_KEY` behind the guard of `Makefile:657` (A5) |
| S5 | Model groups in docs: `INSTALLATION.md:736`, `:783` (`plate_text`), `docs-site/docs/getting-started/model-export.mdx:21` (`base`); code: `scripts/lib/model_groups.sh:11` `MODEL_SETUP_ALL_GROUPS=(preflight yolo mobileclip faces ocr plate_detector plate_reader pose pe video engines)` | Two group names that do not exist, two that are missing | should | Q8b, PD4 (owner of `model-export.mdx`) |
| S6 | `scripts/README.md`: names `docker-build-push.sh`, `export_paddleocr.sh`, `lib/export.sh`, `lib/export_steps.sh`, `lib/model_stamps.sh`, `lib/paddleocr_export.sh`, `lib/paddleocr_ops.sh`, `curation/auto_label_worker.py`, `curation/assist_loop_worker.py` (none exists); says setup "pulls the API and Triton images"; omits `admin backup db deploy dev flower healthcheck library native_parity test tls` | The map of `scripts/` describes the 0.6 tree | should | rewrite from the tree (A7) |
| S7 | `Makefile:399-402` writes `/tmp/bench_detect.lua` and then runs `benchmarks/scripts/detect.lua`; `Makefile:25` `CURATION_SERVICES` lacks `curation-probe-worker` (`docker-compose.yml:2688`) | dead lines; an incomplete list | nit | A5 |
| S8 | `INSTALLATION.md:958` and `scripts/README.md:44` say `--force` "overwrites an existing `.env`"; `scripts/setup.sh --help`: "Re-apply profile and GPU to an existing .env, keeping its other values" | wrong and alarming | should | Q8b, A7 |
| S9 | `docker/` has a README in `test`, `segmenter`, `video-engine` only; `export/README.md:38-44` lists a third of `export/` | a developer cannot tell what each image folder builds | nit | A7 |

### 2.3 Docs accuracy (what `check_docs_vs_code.py` cannot see)

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| D1 | `CLAUDE.md:71`: `op_ingest` "(the upload receiver, not mounted in the front yet)"; `engine/crates/op_api/src/lib.rs:75` mounts it. Same row: `op_engine_client` "calls to the frame engine and the model server" and `op_jobs` as part of the backend (see R1, R2) | the guide for agents describes an older tree | should | A7 |
| D2 | Services of `docker-compose.yml` (`rg -n "^  [a-z0-9-]+:$"`) that the tables do not name: `docs/ARCHITECTURE.md:105-125` lacks `engine-build`, `media-remux-worker`, `media-transcode-worker`, `media-analyse-worker`, `curation-probe-worker`, `library-render`, `video-engine-1`, `flower`; the table of `CLAUDE.md` lacks `engine-build`, the three `media-*` workers, `curation-probe-worker`, `library-worker`, `library-scan-worker`, `volumes-init` | services a reader cannot find | should | Q8b, plus a test that every compose service is named in both tables |
| D3 | `README.md:466` links `docs/design/v070_rebuild/00_master_plan.md` as "what to do next"; `docs/README.md` has no link to `docs/design/v080_rust/` | the next-release pointer is the shipped release's plan | should | Q8b (README), A7 (`docs/README.md`) |
| D4 | `docs/PERFORMANCE.md:186-320` gives multi-Triton scaling advice and `perf_analyzer` commands as current guidance; no Triton service exists (`tests/test_no_triton.py`) | advice for a removed component (the measured numbers stay: owner rule) | should | A7: mark the measurement log as history, replace the scaling section with a pointer to `docs-site/docs/operations/frame-engine.mdx` |
| D5 | `docker/test/README.md:214-235` describes `tests/frame_engine_tests/` and CuPy and nvJPEG stand-ins (folder gone); `docs-site/docs/developer-guide/screenshots.mdx:160,163` name `docker/test/fake_trainer.sh` (it is `fake_trainer.py`) and `scripts/curation/seed_docs_embeddings.py` (absent) | paths that do not exist | should | A7 (`docker/test/README.md`), Q8a (`screenshots.mdx`) |
| D6 | `ATTRIBUTION.md:367` and `INSTALLATION.md:304` state `src/domain/common_passwords.txt` "is read ... a new password on that list is refused"; the file is not tracked and `src/services/accounts/passwords.py:12` calls it an optional blocklist | a security claim the shipped product does not keep | should | A7 (`ATTRIBUTION.md`), Q8b (`INSTALLATION.md`): "when the operator supplies the file" |
| D7 | `INSTALLATION.md:739` ("the face FAISS files"), `:746` ("the core text index (`visual_search_ocr`) ... their own indexes"); `scripts/lib/retired_env.sh:185` ("the API refuses to start without Triton") | wording from the search-service and Triton days | nit | Q8b |
| D8 | `CONTRIBUTING.md:292` and `docker/test/README.md:57` call the port band "4600-4610"; `env.template` runs to 4619; `docs-site/docs/getting-started/compose-profiles.mdx:74-84` lacks 4617 to 4619; `quick-start.mdx:27-35` lists six of the eight tiers | small drifts | nit | A7, Q8a |

### 2.4 Python (`src/`, `scripts/`, `export/`)

Why the ratchets missed these [E]: `scripts/codegen/check_vulture.py` runs vulture over `src scripts export docker` without the tests, which is right, but vulture (a) counts a name listed in any `__all__` as used, and 548 files there have one; (b) matches by bare name, so a dead `foo` survives while any other `foo` exists; (c) never reports a module constant that starts with `_`. The broad-except ratchet counts ruff `BLE001` and so does not see `contextlib.suppress(Exception)` (19 sites). The duplication ratchet cannot see a rule of under about 12 lines written twice. An auditor scan of all 9,847 top-level public definitions of `src/` found none with fewer than two production mentions once `__all__` lines count, which is exactly the blind spot.

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| P1 | Dead behind a package re-export or `__all__` (each: `rg -w <name> src scripts export docker tests` gives the definition and the `__init__`/`__all__` line only): `src/core/exceptions.py:11-47` `InferenceError`, `ModelNotFoundError`, `InvalidImageError`, `ClientConnectionError`; `src/core/dependencies.py:84-91` `get_pytorch_models`, `PyTorchModelsDep`, `AppState.pytorch_models`; `src/schemas/common.py` (whole module: `HealthResponse`, `ServiceInfoResponse`, `ConnectionPoolInfo`, `CacheStatsResponse`); `src/schemas/visual_search.py:20,52,112,119,129,150,160` (`PredictResponse`, `PredictFullResponse`, `ImageIngestRequest`, `ImageIngestResponse`, `VisualSearchRequest`, `VisualSearchResponse`, `IndexStatsResponse`); `src/services/embedding.py:28` `EmbeddingService` (one test: `tests/clients/test_text_tower_on_engine.py:77`); the re-export lists of `src/core/__init__.py`, `src/schemas/__init__.py`, `src/services/__init__.py` (no importer takes a name from a package root); `src/clients/__init__.py:21-41` (`_LAZY`, `__getattr__`: no consumer); `item_capture_to_wire` (`src/services/curation/capture_wire.py:46`), `upload_id_of` (`dataset_import/upload.py:322`), `with_dropped_regions`, `find_edit_undo` (`edit_history.py:101,172`), `effective_map` (`keymap.py:150`), `SemanticSearchDisabledError` (`semantic_search.py:75`), `item_display_name` (`wire.py:122`), `active_confusables` (`src/services/detection/region_text.py:69`) | about 35 classes and functions with no caller at all, in tests or production | should | delete (A4) |
| P2 | Dead behind a same-named other symbol or a leading underscore [U: the lane re-checks each]: `vlm_stamp` (`src/services/labeling/run_labeler.py:58`), `original_key` (`src/services/phone/upload_admission.py:80`), `live_spaces` (`src/services/embedding_spaces/resolve.py:121`), `get_profile` (`src/services/detection/profile_registry.py:245`), `block_names` (`export/weights/scrfd_numpy.py:46`); constants `_MIN_STAGES` (`export/weights/mci_forward.py:21`), `_RUST_NEW` (`scripts/bench/sqlaudit/inventory_static.py:534`), `_CHAR` (`scripts/codegen/check_device_tests.py:82`), `_ACTIVE_JOB_STATUSES` (`src/services/curation/dataset_import/rows.py:48`), `_NO_STATUS` (`src/services/curation/stats_dataset.py:49`), `_ANCHORS` (`export/weights/scrfd.py:63`), `_DTYPES` (`export/weights/common.py:36`) | dead code the tool cannot report | should | delete (A4; `_DTYPES` in A9, which owns that file) |
| P3 | Production functions only tests call (each: no hit in `src scripts export docker` beyond the definition, `__all__` and docstrings; 1 to 5 test files): `list_holdout_freezes`, `load_holdout_freezes`, `load_project_state` (`src/db/repos/records.py:198,231,650`), `set_content_sha256` (`src/db/repos/photos.py:348`), `load_config_document` (`src/db/repos/config.py:560`), `load_activation_events` (`src/db/repos/config_activations.py:277`), `forget_prototypes` (`src/services/clustering/assign.py:82`), `active_runs` (`src/services/curation/config_test_limits.py:61`), `record_edit`, `restore_edit_state` (`edit_history.py:148,188`), `entry_for`, `merge_box_embeddings`, `join_box_vectors` (`region_box_embeddings.py:50,89,112`), `read_export_id` (`src/services/training/lineage.py:70`), `pin_legacy_vlm` (`src/services/projects/vlm_default.py:53`), `delete_rules_of_person` (`src/services/library/exclusions.py:733`), `registered_backends` (`scripts/curation/bakeoff/backends/registry.py:48`), `candidate_detector` (`scripts/curation/worker/region_text_stage.py:80`) | 18 functions that exist for their tests; a test that only pins an unused function proves nothing | should | delete the function and that test, with a parity-ledger row (A4) |
| P4 | `scripts/codegen/vulture_whitelist.py`: `_.__getattr__` ("PEP 562 hook": true, but nothing uses the hook, P1); `_.end_all` ("the revoke and password-change paths do not call it yet": they end sessions through `share_directory.delete_link_sessions`, `src/services/sharing/links.py:498,533,570`; `end_all` and `credentials.end_sessions` (`credentials.py:188`) are called by `tests/sharing/test_guard.py` only); `SESSION_REVOKED_LABELS`, `CLIP_SOURCE_WORDS`, `MEDIA_KIND_WORDS`, `import_item` (already on the open list of `docs/design/code_cleanup_plan.md` step 3) | whitelist reasons that are no longer true | should | delete the code and the lines (A4) |
| P5 | The checker's three blind spots above | new dead code of the same kinds will pass the hook | should | `check_vulture.py` gains a second pass: a top-level name whose only mentions are its definition, `__all__` entries and package re-exports is reported; `_`-prefixed module constants with one mention are reported (A4, red first) |
| P6 | `iou` written six times: `src/domain/box_overlap.py:15`, `src/services/detection/geometry.py:71`, `src/services/curation/region_eval_geometry.py:31`, `src/services/curation/dataset_import/regions.py:42`, `src/domain/video_track_join.py:38`, `src/domain/face_draw.py:29` | same rule; they differ on degenerate boxes | should | one function in `src/domain/box_overlap.py` (A9) |
| P7 | Box clamp with the 1e-3 tolerance written three times: `src/services/curation/dataset_import/yolo.py:295`, `coco.py:52`, `box_norm.py:22-58`; only `box_norm.normalize_box` refuses NaN and infinity | a NaN coordinate in an imported YOLO or COCO label passes as in range | should (data integrity at import) | both importers call `normalize_box`; red first with a NaN label (A9) |
| P8 | `label_path_for` byte-identical in `scripts/curation/yolo_dataset.py:16-45` and `src/services/curation/dataset_import/yolo.py:285-293`; the two differ in the image extensions they accept | one rule, two homes | should | the script imports the `src` module (A9) |
| P9 | a file SHA-256 five times (`sha256_of` in `export/source_fetch.py:65`, `sha256_file` in `export/weights/common.py:170`, `export/hub_pins.py:51`, `export/trt/engine_key.py:306`, `src/utils/http_download.py:42`, the last one with `hashlib.file_digest`); `sha256_hex` twice (`src/services/labeling/contact_sheet.py:86`, `src/domain/content_ref.py:23`); `utc_now` twice (`src/services/accounts/sessions.py:46`, `api_keys.py:60`); six hand slicers where `itertools.batched` is already used elsewhere (`src/services/erasure/copies.py:95`, `src/services/library/stack_pass.py:113`, `src/db/repos/backup_accounts.py:103`, `scripts/bench/suite_probes.py:222`, `_phone_rows_upload.py:95`, `ingest_transport_bench.py:177`) | small duplicates of what the standard library or the repo has | nit | one helper each (`export/` already imports from `src`) (A9) |
| P10 | `scripts/library/import_takeout.py:62` `VIDEO_EXTENSIONS` lists `.avi .mkv .webm .mpg`; the product accepts `.3gp .m4v .mov .mp4` (`src/domain/accepted_formats.py`, `extensions_of_kind('video')`) | the importer sends files the server refuses | should | use the product's list (A9) |
| P11 | `with contextlib.suppress(Exception): await refresh_vlm_state()` at `src/routers/curation/config_vocabulary.py:324` and `src/routers/curation/regions.py:219`; 17 more `suppress(Exception)` under `src`, `scripts/curation/worker` and `docker/trainer`, none in `baselines/broad_except.txt` | an outage is swallowed without a log and stale state is served as current; the ratchet cannot see the pattern | should | narrow and log the two routes; the ratchet counts `suppress(Exception)` and each remaining site gets its reason or is narrowed (A9) |
| P12 | `src/services/projects/stats.py:63-68` `_dir_bytes`: `except OSError: return 0` feeds `exports_bytes` and `uploads_bytes`; `src/services/projects/busy.py:92`: an unreadable liveness file is skipped, so the delete and archive check reads the project as idle | a count that cannot be read is shown as zero; a busy check that fails open | should | `None` for unknown bytes (wire model and screen follow); an unreadable file counts as busy (A9, red first) |
| P13 | `src/main.py:13` and `src/app/factory.py:87`: "All inference runs through NVIDIA Triton Inference Server" (the OpenAPI description); `src/routers/health.py:451-480` `GET /connection_pool_info` tells the caller to use `?shared_client=true` and `curl http://localhost:9600/predict/small` (no such parameter, port or route) | served text that is false | should | rewrite the description and `make contracts` (A4); the route goes on A0's delete list (plan 23 line 901 already names it a candidate) |
| P14 | `Makefile:504`: `resize-images` sources `.venv/bin/activate` and passes `--source --output --size`; `scripts/resize_images.py:84` takes a positional `input_dir` | a documented target that fails | should | fix or delete both (A5) |
| P15 | `scripts/clone_reference_repos.sh:11-24` and `Makefile:830-865` (`clone-refs-*`): clone `levipereira/ultralytics` ("End2End NMS export patch"), `DeepStream-Yolo`, `open_clip` for the retired TensorRT export route; `reference_repos` in `pyproject.toml:209,667` | tooling for a removed path | nit | delete the script, the targets and the two excludes after checking `ATTRIBUTION.md` needs none of the clones [U] (A5) |
| P16 | `src/services/training/promote_run.py:149-185`, `promote_gate.py:212-232`, `class_remap.py:75-80` ("Legacy flat {orig: new} shape"), `docker/trainer/dataset_prep.py:236-246,308-314`: an identity map by registry index for runs "from before the trainer always wrote `class_remap.json`", with a `force=true` bypass | a compatibility path that maps classes by index, against "class identity is the name" | should, [U] | the lane finds the release in which the trainer began to always write the file (`git log -S class_remap.json -- docker/trainer`); if 0.7.0 or earlier, refuse a run without the map and drop the flat shape and the bypass; else report (A9) |
| P17 | `src/schemas/curation/research_config.py:45,59,74-75` `ServingImagePrep`, `ServingPriorities` | profile fields no code reads [U] | nit | drop them and regenerate contracts if the lane confirms no reader (A4) |
| P18 | `src/routers/health.py:419-427` (`/health`, "Backward-compat alias" of `/ready`), `src/routers/embed.py:230` (`use_cache` kept "for the documented signature"), `src/routers/curation/label_undo.py:93` ("legacy Undo route"), `src/routers/health.py:348` (`'deprecated': []`) | aliases and a dead parameter | nit | input to A0's list (plan 23); not a lane here |
| P19 | `scripts/curation/backfill_scores.py:56` and `scripts/curation/worker/runner.py:100` parse a boolean setting by hand (a mistyped value is silently off); the route uses `env_bool` (`src/config/env.py:102`), which refuses it | one setting, two parsers | nit | input to E8 of plan 25, which moves both settings into the app |
| P20 | `scripts/codegen/check_duplication.py:5-6` docstring says it scans `native` (it scans `engine`); `src/db/repos/accounts.py` (996 lines: users, sessions, API keys, setup flows), `src/routers/health.py` (probes, root info, metrics, pool info, transcript entry) mix concerns | a stale word; two files to split by concern | nit | docstring in A4; the splits after the feature waves (E7 and A0 change both files first) |

### 2.5 Rust (`engine/`)

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| R1 | `rg -n "^(op_jobs\|op_db)\s*=" engine --glob Cargo.toml` finds one line: `engine/crates/op_jobs/Cargo.toml:17` (`op_db`). No crate depends on `op_jobs`; no Dockerfile builds either; `engine/crates/op_jobs/src/lib.rs:6`: "The roles that run this are wired into `op-server` by a later slice." Their only run is the CI database step (`.github/workflows/ci.yml:533`). `engine/crates/op_db/schema/head.sql` (736 KB) is regenerated for them; plan 25 lists `OP_JOB_DRAIN_S`, `OP_JOB_MAX_RUNNING`, `OP_JOB_POLL_INTERVAL_S` as settings although nothing a user runs reads them | Two crates (a job runner and its database client) that no shipped binary contains, while Celery runs every job. By the standards this is unshipped code kept "for later" | should, owner decision OQ-A | section 6; no lane until answered |
| R2 | `op_engine_client`: the only dependent is `frame_engine_loadgen` (`engine/crates/frame_engine_loadgen/Cargo.toml:19`). Its `ModelServer` readiness client (`src/model_server.rs`, re-exported at `src/lib.rs:39`; `settings.rs:79` `ModelServerSettings`; `channel.rs:76` `model_server_channel`; `client.rs:339` `ready_for`) is used by its own tests only (`tests/engine/model_server.rs`) | A client for "the model server" when the engine is the model server; test-only code in a library | should | delete the module and its test; describe the crate as the load generator's client (A6) |
| R3 | `pub` items whose only users are tests (each: `rg -l -w <name> engine --glob '*.rs'` gives the defining file and a test file): `parse_capture_with_sidecar` (`op_media/src/capture/mod.rs`), `list_originals` (`op_storage/src/reconcile.rs`), `workers_in_use` (`frame_engine/src/photo/budget.rs`), `held_by_others_bytes` (`gpu_runtime/src/governor.rs`), `memset_2d` (`gpu_frame/src/cuda.rs`), `topk_radix` (`gpu_nn/src/reference/select.rs`); candidates the lane re-checks the same way [U]: `is_file_problem`, `is_transient`, `first_unfinished_branch` (`op_engine_client/src/answer/`), `instance_count` (`frame_engine/src/repository/config.rs`), `defer_release`, `mark_completed` (`gpu_sched/src/admission.rs`), `from_wire` (`gpu_sched/src/class.rs`), `layer_keys_of`, `attn_oracle`, `first_u8_fused` (`gpu_nn`) | `scripts/codegen/check_rust_unused_pub.py` counts a test file as a user, so its empty baseline hides test-only production code | should | the checker ignores uses under `tests/`, `*tests.rs` and `#[cfg(test)]`; each hit becomes `#[cfg(test)]`, moves to the test, or is deleted (A6) |
| R4 | `engine/crates/op_ingest/src/settings.rs:22` `EXTENSIONS_KEY` and `engine/crates/frame_engine/src/settings.rs:47` `UPLOAD_EXTENSIONS_KEY` both spell `"OP_UPLOAD_ACCEPTED_EXTENSIONS"`; the parser is shared (`op_config/src/formats.rs:194`) | one setting name as two private constants | nit | one `pub const` in `op_config::formats` (A6) |
| R5 | `engine/crates/op_media/src/exiftool/mod.rs:448` `QUICKTIME_EXTENSIONS = ["mov","mp4","m4v","3gp"]`; the format table is `examples/formats/accepted.tsv`, read by `op_config/src/formats.rs` | a hand list beside the table [U: the lane checks whether `contracts/json/quicktime_time_rules.json` already pins it] | nit | derive it or pin it with a golden test (A6) |
| R6 | `engine/crates/frame_engine/src/metrics.rs:135,255` (`triton_errors`, metric `op_frame_engine_triton_call_errors`); Python wire and code: `triton_name` in `contracts/openapi/core.json` (40 mentions of the word), the health key `triton` (`src/routers/health.py:144,292`), `TritonModelConfig`, `TritonUnloadError` (`src/services/training/promote_errors.py:106`), `tritonclient` as the gRPC client (`src/clients/model_client_manager.py:26`) | Triton is gone from the product (`scripts/lib/retired_env.sh:23`: "there is no model server to reach"); its name is still in the wire contract, a metric and class names | should, owner decision OQ-B | section 6 |
| R7 | `engine/crates/frame_engine/src/video/mod.rs:56` `pub mod test_support` (`test_support.rs:330-531`: `model_width`, `slow_embeds`, `slow_first_embed`, `shipped_profile_with`) | test helpers compiled into the shipped library | nit | behind `#[cfg(any(test, feature = "gpu-tests"))]` or into `tests/common` [U: which the integration tests can reach] (A6) |

### 2.6 Frontend (`frontend/`)

| Id | Evidence [E] | What is wrong | Sev. | Fix (lane) |
|---|---|---|---|---|
| F1 | `['exact','fragment','fuzzy']` written four times: `frontend/src/lib/types_itemFilter.ts:41` (the copy a contract test checks), `lib/library/libraryUrl.ts:58`, `lib/components/library/plates/PlateFilter.svelte:24`, `lib/components/library/vehicles/VehiclesScreen.svelte:48`, beside the type `VehicleMatch` (`lib/api_libraryVehicles.ts:21`) | the standards forbid the frontend's own copies of served option lists | should | import the one constant (A8) |
| F2 | Option lists equal to a served enum with no test tying them [U: the lane re-runs the comparison]: `ASSIST_ACTIONS`, `ASSIST_STATUSES`, `AUDIT_OUTCOMES`, `AUTO_LABEL_STATUSES`, `COMBINE_MAPPING_ACTIONS`, `NEAR_DUP_FILTERS`, `PROMOTE_PHASES`, `REGION_VERIFY_MODES`, `TABLE_ROWS`, `ZOOMS`, `PLACE_LEVELS`, `WEEK_STARTS` | a served enum can change and the screen keeps the old list | should | one contract test over all of them, in the style of the existing ones for `JOB_STATUSES` (A8) |
| F3 | `frontend/src/lib/curationSettings.ts:11,45` cites `curation_opensearch.py:486` (no such file) and says "there is no user-account system"; 11 non-test files under `frontend/src` still say OpenSearch | comments that are false now | should | rewrite or delete (A8) |
| F4 | `frontend/src/routes/p/[project]/models/+page.svelte:355`: "Unload from Triton and delete its model repo directory" | user-visible text names a removed part | should | "Unload the model and delete its folder" (A8) |
| F5 | `PUBLIC_TRITON_API_URL`: `frontend/Dockerfile:17`, `frontend/docker-entrypoint.sh:3,19,237`, `frontend/nginx.conf:346`, `frontend/vite.config.ts:24`, `frontend/README.md:164` ("Legacy name"), `env.template:1610`, `docker-compose.yml:2287`; plan 25 section 3.5 leaves the rename "for the frontend" | a setting named for a removed part | should | rename to `PUBLIC_API_URL` in one change, the old name refused in `src/config/retired_env.py` (A8) |
| F6 | `frontend/src/lib/projectPaths.ts:292` `legacyRedirectTarget`, `frontend/src/routes/[...legacy]/+page.ts`, `frontend/src/routes/+page.ts:34` | a redirect for URLs older than `/p/<slug>/`: a compatibility path | nit, owner decision OQ-C | section 6 |
| F7 | `frontend/docs/releases/v0.1.0.md`, `v0.1.1.md`, `frontend/docs/branding/concept-{a,b,c}-*.{png,svg}`, `frontend/docs/annotation-slots-contract-draft.md` | leftovers of the archived frontend repo; `v0.1.1.md` talks about "promoting a model to Triton" | nit | keep the two release notes (published record); delete the six concept images and the draft if nothing links them [U] (A8) |

### 2.7 Counts

| Area | Blocking | Should | Nit | Total |
|---|---|---|---|---|
| Repo layout | 1 | 9 | 3 | 13 |
| Setup | 4 | 3 | 2 | 9 |
| Docs | 0 | 6 | 2 | 8 |
| Python | 0 | 14 | 6 | 20 |
| Rust | 0 | 4 | 3 | 7 |
| Frontend | 0 | 5 | 2 | 7 |
| **All** | **5** | **41** | **18** | **64** |

The five blocking findings: L2 (guards that would go silent with the overlay move, fixed inside the move), S1 (a documented setup flag that does not exist), S2 (served messages and help that name commands that do not exist), S3 (the source install's build fallback cannot build), S4 (the first documented command answers 401). L10 is a check with no finding and is not counted. Three findings wait for an owner answer (R1, R6, F6).

## 3. The layout decisions, with their facts

### 3.1 Compose overlays to `deploy/compose/` (A1)

- **Moves:** the ten overlays of L1, same file names. **Stays at the root:** `docker-compose.yml`; the generated `docker-compose.source-roots.yml` (`scripts/lib/source_roots.sh:26`) and the user's `docker-compose.local.yml` (both untracked, both in the install folder's root, both keep their place because a person or the installer writes them next to `.env`).
- **Why it is safe:** paths inside an overlay resolve against the first `-f` file or `--project-directory` (Docker page above); `openprocessor:166` always passes `--project-directory`. No overlay has `include` or `extends`. `env_file: ./.env` in `docker-compose.gpu-arbiter.yml:56` and `docker-compose.home.yml:99` therefore still means the install's `.env`.
- **The install folder mirrors the repository:** `release-manifest.txt` lists repo paths and `install_staged` copies them as they are, so an installed folder gets `deploy/compose/` too. Upgrades need L5's prune, or the old root overlays stay.
- **What would go wrong without care:** L2 (globs), L14 (`.gitignore`), `.pre-commit-config.yaml:467` (`^docker-compose.*\.yml$`), `scripts/docs/check_docs_vs_code.py:102-105`.

### 3.2 `requirements/` (A2)

- **Names stay:** `requirements/requirements.txt`, `requirements/requirements-test.txt`, `-ml`, `-export`, `-bench`. Reasons: Trivy's filesystem scan finds the runtime set by the file name `requirements.txt` (the repo's own note: `scripts/dev/audit_advisories.sh:14`); about 300 comments and docs name the files by base name and stay true; the hook regexes only gain a folder prefix. Shorter names (`requirements/test.txt`) would need `--file-patterns` in every Trivy call and a rewrite of those mentions for no gain.
- **Not moved:** `docker/trainer/requirements.txt`, `docker/library-render/requirements.txt`, `scripts/curation/bakeoff/requirements.txt`, `frontend/e2e/requirements.txt`, `scripts/research/**/requirements.txt` (each belongs to its image or tool).
- **No file includes another** (`rg -n "^-[rc] " requirements*.txt` is empty), so no nested path changes.

### 3.3 One weights location (A3)

- **Scope:** the host folder only. With `OP_MODEL_CACHE_DIR` unset the source weights move from `./pytorch_models` to `./cache/pytorch_models`, beside `./cache/huggingface`, `./cache/vllm`, `./cache/sam3`, `./cache/tensorrt_timing`. With it set nothing changes (`<dir>/pytorch_models`).
- **Keep:** the path inside the containers (`/app/pytorch_models`, `src/config/storage.py:29`), the storage key `models/pytorch_models/<file>` (`src/config/storage.py:7-8`, `src/clients/storage/roots.py:36`, 7 mentions in `contracts/openapi/core.json`) and the folder name `pytorch_models` under the cache. Renaming those is a wire change and not part of this plan.
- **Upgrade:** an install with no `OP_MODEL_CACHE_DIR` has its weights in `./pytorch_models`; the installer moves the folder once (a rename on the same disk), before the services start, and `--dry-run` prints it.

### 3.4 `models/`: what is read

| Folders | Reader [E] | Verdict |
|---|---|---|
| `yolov11_small_trt_end2end`, `yolo26_small_trt`, `scrfd_10g_bnkps`, `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50`, `arcface_w600k_r50_uint8`, `facemesh_v2`, `blendshape_v2`, `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder`, `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`, `pe_image_encoder`, `pe_crop_encoder`, `pe_text_encoder`, `plate_detector`, `plate_reader` | the preload default (`docker-compose.yml:154`), `export/model_sources.py`, `contracts/json/frame_engine_v1.json`, `engine/crates/frame_engine/tests/repository_configs.rs` | keep |
| `yolo26_small_pose` | group `pose` (`scripts/lib/model_groups.sh`), `src/config/settings.py`, `src/services/training/builtin_engines.py` | keep |
| `pe_crop_encoder_112`, `pe_crop_encoder_168`, `pe_b16_crop_encoder`, `pe_b16_text_encoder`, `pe_s16_crop_encoder`, `pe_t16_crop_encoder` | opt-in variants: `export/model_sources.py:243-263`, `contracts/json/frame_engine_v1.json:1309-1475`, `tests/installer/test_pe_variants_opt_in.py`, `docs-site/docs/getting-started/model-export.mdx:143-146`; no reader in `src/` | keep (documented opt-in; plan 14 uses `pe_b16` for re-identification) |
| `yolov11_small_end2end` (`labels.txt` only) | none for the file | delete (L9) |

`config.pbtxt` is still the model config format the Rust engine reads (`engine/crates/frame_engine/src/repository/config.rs`), so the files are not Triton leftovers.

### 3.5 Helm chart: recommendation

**Keep "validated by rendering, not installed" for 0.8.0; no `kind` test now.** The note is already in both pages (L11). Reasons: the frame-engine pod needs `nvidia.com/gpu`, which a `kind` cluster on a CI runner does not have, so a `kind` run would prove only the control plane (PostgreSQL, Valkey, migrate job, API, workers); it needs the images of the commit under test loaded into the cluster (about 10 GB) plus KEDA, a new CI job of 20 to 30 minutes; and the scope of 0.8.0 is frozen with no new service or tier (plan 24 section 4). What rendering cannot prove (hook order of `db-migrate`, secret wiring, the KEDA scalers) is listed under "Not proven yet" in `deploy/helm/README.md`. The control-plane `kind` smoke goes on the list after the release as one issue, with that list as its acceptance.

### 3.6 `dist/` and `artifacts_local/` (untracked, main checkout only; nothing is deleted by this plan)

`dist/` (git-ignored, `.gitignore:209`): `release-v0.6.0/` (0.3 MB) and `release-v0.7.0-r4/` (10 MB), the deploy bundles `scripts/release/build_deploy_bundle.sh` wrote. Both are attached to their GitHub releases and reproducible from the tags, so both folders are stale; the information is in the releases. `images.lock.sha256` at the root is a stray output of the same step.

`artifacts_local/` (git-ignored, `.gitignore:408`; about 178 GB) is in appendix C: what to keep, what is stale, and where each stale item's information already lives. The owner deletes; the plan only lists.

### 3.7 Folder names

| Folder | Holds | Verdict |
|---|---|---|
| `engine/` | the Rust workspace (`crates/`, `xtask/`), the kernel crates in their own workspace (`kernels/`, excluded at `engine/Cargo.toml:44`), the C++ video engine (`video_engine/`, deleted by DS1 of plan 21 when its gate passes) | fits |
| `engine/kernels/` and `engine/crates/frame_engine/kernels/` | the Rust kernel crate and manifests; the seven CUDA C sources | two folders with one name, on purpose (two toolchains); `engine/kernels/README.md` says so; keep |
| `engine/crates/op_segment`, `op_segmenter` | the library; the service binary over it | confusing pair, real split; keep |
| `tests/native/`, `scripts/native_parity/`, `scripts/dev/native_cargo*.sh`, pytest marker and CI job `native` | tests and tools of the Rust code | "native" names the kind of code, not the old `native/` path; a rename would touch the tier names of `scripts/test/tiers.toml` and about 60 files; keep |
| `export/` | model export and conversion scripts (Python) | fits |
| `deploy/` | `helm/`, `cloud/`, and after A1 `compose/` | fits |
| `benchmarks/`, `tools/` | L12, L13 | removed by A5 |
| `data/` | two tracked examples plus `.gitkeep` of the default data paths | the examples would sit better in `examples/`; `env.template:497` names one and plan 25 owns that file, so not now |
| `config_templates/` | the six sizing profiles the installer and the image read (`Dockerfile:298,759`, `scripts/lib/gpu.sh:149`) | fits |
| `cache/` | `huggingface/.gitkeep`; after A3 also the weights default | fits |
| `pytorch_models/` | `.gitkeep` | removed by A3 |
| `.test_durations` (1.1 MB, root) | read by `tests/fixtures/db_xdist_grouping.py` and `scripts/dev/prune_test_durations.py`; the root is where `pytest-split` looks by default | keep |

## 4. Fix-lane cards

Every lane: one agent, its own worktree under `.claude/worktrees/`, branch `lane/<name>` from the current `int/v080`, one commit per concern, hooks on, never `--no-verify`, never push, merge or stash, the main checkout's `.venv` and `node_modules` (no installs in a worktree). Read [`docs/development/code_standards.md`](../../development/code_standards.md) first. Light checks only: unit and contract tests of the touched files, `ruff`, `mypy`, `shellcheck`, `shfmt`, and `scripts/dev/lane_check.sh` green. No database, compose, live, GPU or full-suite run in a lane: those are listed as "pending wave run". Lanes do not edit `CHANGELOG.md`; the hand-back carries the changelog and upgrade-note sentences for Q9. Hand-back answers the corner-cut checklist of plan 23 section 1.

### A1 `v8-a-compose-move`: overlays to `deploy/compose/`, one file list, stale files pruned (Sonnet, effort high; 6 to 7 h)

- **Findings:** L1, L2, L3, L4, L5, L14.
- **Owns:** the ten overlays; new `deploy/compose/`; `scripts/lib/compose_files.sh`; `scripts/lib/cli_quarantine.sh`; `Makefile` (lines 14 to 23 and 134 only); `setup-openprocessor.sh`; `release-manifest.txt`; `.gitignore` (lines 154 to 182); `.dockerignore:45`; `.pre-commit-config.yaml:467`; `scripts/docs/check_docs_vs_code.py`; `docker/bench/three_stacks/up.sh`; `tests/compose/**`; the files of `tests/installer/**` and `tests/*.py` named in appendix A; a path-only replacement in every other file of appendix A.
- **Read first and cite:** the Docker page of section 1; "docker compose" reference for `--project-directory` (<https://docs.docker.com/reference/cli/docker/compose/>); GNU make `$(shell ...)`.
- **Steps:**
  1. `git mv docker-compose.<name>.yml deploy/compose/docker-compose.<name>.yml` for the ten names of L1. File names do not change.
  2. `scripts/lib/compose_files.sh`: add `COMPOSE_OVERLAY_DIR=deploy/compose` and `compose_overlay DIR NAME` (prints `DIR/deploy/compose/docker-compose.NAME.yml`); use it at every overlay test and `-f` (today's lines 154, 307, 323 to 325, 334 to 335, 339 to 340, 351 to 352). `docker-compose.source-roots.yml` (344 to 345) and `docker-compose.local.yml` (358 to 359) stay `"$dir/..."`.
  3. L4: in `compose_file_args`, after the backup-nas branch: when `compose_overlay "$dir" pgbouncer` exists, the layout is not home and `compose_env_value "$env_file" OP_DB_POOLER` is `pgbouncer`, add the overlay. Red first in `tests/installer/test_compose_file_list.py`. Fix the usage lines in the overlay's header and `INSTALLATION.md:465` to "set `OP_DB_POOLER=pgbouncer` in `.env`, then `./openprocessor start`".
  4. L3: `Makefile`: `COMPOSE` becomes `docker compose $(shell bash -c 'source scripts/lib/compose_files.sh && compose_file_args . && printf "%s " "$${COMPOSE_FILE_ARGS[@]}"')`; `DEV_COMPOSE` becomes `$(COMPOSE) -f deploy/compose/docker-compose.gpu-arbiter.yml` plus its four `--profile` flags; line 134 uses the new path. `tests/test_makefile_dev_targets.py` and `tests/test_makefile_curation_targets.py` follow (red first: `make -n up` with `OP_QUARANTINE_OVERLAY=true` in a temp `.env` lists the quarantine overlay).
  5. `scripts/lib/cli_quarantine.sh:45-46`, `setup-openprocessor.sh:1911` (docs overlay), `:2123` (message), `docker/bench/three_stacks/up.sh:179`: new paths. `setup-openprocessor.sh:2177` matches the base name inside `COMPOSE_FILE` and needs no change.
  6. `release-manifest.txt:4,45-48`: the five shipped overlays under `deploy/compose/`. The set that ships does not change (`pgbouncer`, `gpu-clustering`, `docs`, `dev`, `home-dev` stay checkout-only).
  7. L5: in `setup-openprocessor.sh`, after `backup_install` and before `install_staged`: for each path of the installed `release-manifest.txt` that the staged manifest does not list (and no `**` entry covers), remove the file from the install folder; never `.env`, never anything outside the two manifests; `--dry-run` prints the list. Red first in `tests/installer/` with the 0.7.0 manifest lines of L5 as the fixture. `--rollback` restores them from `backups/<ts>/` as today.
  8. L2: `tests/compose/_helpers.py` gains `OVERLAY_DIR`, `overlay(name) -> Path` and `compose_files() -> list[Path]` (the base, then `sorted(OVERLAY_DIR.glob('docker-compose.*.yml'))`). Every site of appendix A.2 and every literal overlay path in appendix A.1 class T uses them. `scripts/docs/check_docs_vs_code.py:102-105,253,287` read `deploy/compose/` too. New `tests/compose/test_overlay_location.py`: `compose_files()` has 11 entries; `git ls-files 'docker-compose*.yml'` is exactly `docker-compose.yml`; plant a root overlay in a temp tree and watch it fail.
  9. L14: `.gitignore`: `/docker-compose.*.yml` (anchored) replaces line 158 and the nine `!docker-compose.<name>.yml` negations go; `docker-compose.local.yml` stays ignored. `.dockerignore:45`: add `deploy/compose/` unless `deploy/` is already excluded. `.pre-commit-config.yaml:467`: `^docker-compose.*\.yml$` becomes `^(docker-compose\.yml|deploy/compose/.*\.yml)$`.
  10. Every other occurrence in appendix A.1 (classes C and D): replace `docker-compose.<name>.yml` with `deploy/compose/docker-compose.<name>.yml`. This is a path replacement and nothing else; Q8a and Q8b keep the ownership of the prose.
- **Keep-list:** `docker-compose.yml` at the root; `docker-compose.source-roots.yml` and `docker-compose.local.yml` in the install root; `src/services/backup/sources.py:130` (its root glob backs up the base file and the two files a person owns; shipped overlays come back with the release); `refuse_control_plane_only_install` and `docker-compose.cpu.yml` (`scripts/lib/retired_env.sh:182`, the refusal of a retired 0.7.0 mode); `layout-guard`; the profiles of `DEV_COMPOSE`; the order of `compose_file_args` (base, dev, home, home-dev, data-dir, backup-nas, pgbouncer, source-roots, quarantine, local).
- **Light checks:** `bash -n`, `shellcheck`, `shfmt` on the touched scripts; `.venv/bin/python -m pytest tests/compose tests/installer tests/test_makefile_dev_targets.py tests/test_makefile_curation_targets.py tests/test_no_triton.py tests/test_version_consistency.py tests/test_no_search_service_shell.py -q --no-cov`; `.venv/bin/python scripts/docs/check_docs_vs_code.py`; `docker compose -f docker-compose.yml -f deploy/compose/docker-compose.<name>.yml config -q` for each overlay if a lane may run `config` (it starts nothing); `scripts/dev/lane_check.sh`.
- **Pending wave run:** tiers `compose`, `acceptance-upgrade` (0.7.0 to this tree: the prune and the moved overlays), `install-trt`, the live harness start.
- **Hand-back sentences for Q9:** "Compose overlays moved to `deploy/compose/`; a hand-written `COMPOSE_FILE` or script that names an overlay needs the new path"; "An upgrade removes the files a release no longer ships"; "`OP_DB_POOLER=pgbouncer` in `.env` now adds the PgBouncer overlay".

### A2 `v8-a-requirements-move`: `requirements/` (Sonnet, effort medium; 3 to 4 h)

- **Findings:** L6, L7.
- **Owns:** the five root requirements files; `Dockerfile` (lines 18, 160, 186, 211); `.github/workflows/ci.yml`; `.github/workflows/security-scan.yml`; `.github/dependabot.yml`; `.pre-commit-config.yaml` (lines 361, 579, 656, 738); `scripts/dev/audit_advisories.sh`; the tests of appendix B; `CONTRIBUTING.md` (lines 35, 248 to 254), `CLAUDE.md` (lines 34 to 36, 182), `docs-site/docs/developer-guide/setup.mdx:35,40`, `restart-after-update.md:18`, `deployment.mdx:175`; the install hints in the headers of `scripts/research/**/requirements.txt`.
- **Read first and cite:** the pip, Trivy and Dependabot pages of section 1; Dockerfile `COPY` reference.
- **Steps:**
  1. `git mv requirements.txt requirements/requirements.txt`, and the same for `-test`, `-ml`, `-export`, `-bench`.
  2. `Dockerfile`: `COPY requirements/requirements.txt .` (line 160), `COPY requirements/requirements-ml.txt ./` (186), `COPY requirements/requirements-export.txt ./` (211). The destinations do not change, so the `-r` lines (163, 195, 222) stay. Check `.dockerignore` does not exclude `requirements/`.
  3. `ci.yml`: every `cache-dependency-path`, `pip install -r`, `hashFiles(...)` and `grep` of a root requirements file (lines 67, 73, 110, 133, 196, 202, 278, 314, 320, 329, 345, 418, 487, 608, 677, 687, 689). `security-scan.yml:154-156,165-166,171-172`: the path filters. `dependabot.yml`: add `"/requirements"` to the pip `directories` (keep `"/"` for `pyproject.toml`).
  4. `.pre-commit-config.yaml`: line 361 `requirements-test\.txt` becomes `requirements/requirements-test\.txt`; line 579 `requirements[^/]*\.txt` becomes `requirements/requirements[^/]*\.txt`; lines 656 and 738 the same way. `scripts/dev/audit_advisories.sh:41-45`.
  5. Tests of appendix B: each `ROOT / 'requirements*.txt'` becomes `ROOT / 'requirements' / ...` through one helper where a file has several (for example `_file_specs` in `tests/test_requirements_contract.py`, `_manifest` in `tests/test_control_plane_pins.py`). `tests/test_readme_sample_walker_and_docker_test_path.py:86-94` and the `CONTRIBUTING.md` text it asserts change together.
  6. Docs and headers listed under "Owns": the commands become `pip install -r requirements/requirements-test.txt` and so on. A sentence that only names a file by its base name stays.
  7. L7: `tests/bench/test_sqlaudit_load_plan.py`. [U] The lane reads why it needs `locust`. If the tested logic can be imported without it, drop the skip; else add `locust` at the pin of `requirements-bench.txt` to `requirements-test.txt` and delete the baseline line `scripts/codegen/baselines/test_skips.txt:24`. The lane does not install; "pending wave run: the coordinator installs and runs it; on a resolver conflict the test and its line are deleted with a parity-ledger row".
- **Keep-list:** the base names; `docker/trainer/requirements.txt`, `docker/library-render/requirements.txt`, `scripts/curation/bakeoff/requirements.txt`, `frontend/e2e/requirements.txt`, `scripts/research/**`; the pins themselves (no version changes in this lane); `pyproject.toml` (its comments at 118 and 136 name base names).
- **Light checks:** `.venv/bin/python -m pytest` on the test files of appendix B; `actionlint` and `yamllint` through the hooks; `hadolint` hook on `Dockerfile`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** the image builds (tier `build`), `advisories-pip` (pre-push, network), CI on the pushed branch.
- **Shared with A1 (merge A1 first):** `.pre-commit-config.yaml` and `CLAUDE.md` (other lines), `tests/test_dependency_manifest.py` (A1 touches line 74 only).

### A3 `v8-a-weights-dir`: the weights default under `./cache` (Sonnet, effort high; 4 to 5 h; starts after A1 merges)

- **Finding:** L8.
- **Owns:** `scripts/lib/bind_dirs.sh`; `scripts/lib/setup_prereq.sh`; `scripts/lib/cli_dev.sh`; `docker-compose.yml` (lines 264, 435, 2122, 2165, 2221), `deploy/compose/docker-compose.home.yml` and `deploy/compose/docker-compose.dev.yml` (one line each), `docker/test/compose.yml:1045`; `setup-openprocessor.sh` (`installed_gb`, `purge_data_paths`, the ownership step, the two `tar --exclude` lines, a new move step); `pytorch_models/.gitkeep`; `.gitignore:34-39`; `.dockerignore:85`; `pyproject.toml:210,668`; `scripts/codegen/check_unreferenced_files.py:11,41` and `unreferenced_allowlist.txt:2`; `.pre-commit-config.yaml:350`; `env.template:1801-1804`; `Makefile:631-640` (help words); `tests/compose/test_model_cache_mounts.py`, `tests/installer/test_model_cache_option.py`, `tests/release/test_acceptance_upgrade.py`, `scripts/release/acceptance_phases_upgrade.sh`, `scripts/release/install_steps_check.sh`; the host-path sentences of `export/README.md`, `CONTRIBUTING.md:455`, `INSTALLATION.md:984,1139`.
- **Read first and cite:** Compose interpolation (`${VAR:-default}`, <https://docs.docker.com/reference/compose-file/interpolation/>); `mv` within one file system (rename) in the coreutils manual.
- **Steps:**
  1. Compose: every `${OP_MODEL_CACHE_DIR:-.}/pytorch_models` becomes `${OP_MODEL_CACHE_DIR:-./cache}/pytorch_models` (9 lines; in `docker/test/compose.yml` the default is `../../cache`). Red first: `tests/compose/test_model_cache_mounts.py` asserts one default prefix for every model-cache mount.
  2. `scripts/lib/bind_dirs.sh:55`: `"${set:-cache}/pytorch_models"`; fix the comment at lines 16 to 21. `scripts/lib/setup_prereq.sh:165-167` and `scripts/lib/cli_dev.sh:130-131` use `model_cache_weights_dir`.
  3. Installer: on upgrade, when `OP_MODEL_CACHE_DIR` is unset and `<install>/pytorch_models` is a real folder: refuse if `<install>/cache/pytorch_models` exists and is not empty; else `mkdir -p cache` and `mv pytorch_models cache/pytorch_models`; `--dry-run` prints it; run before the services start and before `legacy_models_hold`. `installed_gb` (`:2867`), `purge_data_paths` (`:3163`), the ownership step (`:4963`) and the `tar --exclude` lines (`:4149`, `:5214`) drop the root name. Red first in `tests/installer/`.
  4. Delete `pytorch_models/.gitkeep`; `.gitignore:34-39` and `.dockerignore:85` lose the root entries (`/cache/**` at `.gitignore:131` already covers the new place); `pyproject.toml:210,668`, the two codegen files and `.pre-commit-config.yaml:350` lose the name.
  5. Words: "into `pytorch_models/`" becomes "into the model cache (`cache/pytorch_models`, or `OP_MODEL_CACHE_DIR`)" in the owned docs and help texts.
- **Keep-list:** `/app/pytorch_models` inside every container; `PYTORCH_MODELS_DIR` and `PYTORCH_MODELS_PART` in `src/`; the key `models/pytorch_models/<file>`; `contracts/`; the name `pytorch_models` under the cache folder and under `OP_MODEL_CACHE_DIR`; `scripts/lib/model_renames.sh` and `legacy_models.sh`; messages that say `<model cache>/pytorch_models/...` (already right).
- **Light checks:** `bash -n`, `shellcheck`, `shfmt`; `.venv/bin/python -m pytest tests/compose/test_model_cache_mounts.py tests/installer -q --no-cov`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `acceptance-upgrade`, `install-trt`, the live harness. **Coordinator note:** the main checkout and the dev stacks that run without `OP_MODEL_CACHE_DIR` need the same one-time `mv`.
- **Hand-back sentence for Q9:** "Without `OP_MODEL_CACHE_DIR` the source weights now live in `./cache/pytorch_models`; the upgrade moves the folder".

### A4 `v8-a-py-dead`: Python dead and test-only code, false messages (Sonnet, effort high; 5 to 6 h)

- **Findings:** P1, P2, P3, P4, P5, P13 (the description), P17, P20 (the docstring), S2 (the messages in `src/`), L9.
- **Owns:** `scripts/codegen/check_vulture.py`, `scripts/codegen/vulture_whitelist.py`, `tests/codegen/test_check_vulture.py`, `scripts/codegen/check_duplication.py` (docstring); every file named in P1 to P4 except `export/weights/common.py`; the tests that only pin a deleted symbol; `src/main.py`, `src/app/factory.py`, `contracts/` (generated); `src/services/models/model_readiness.py`, `src/services/config_store/profile_dependency_checks.py`, `src/services/config_store/ingest_profile_validation.py` and the two tests that assert their text (`tests/test_model_readiness.py`, `tests/integration/test_health_endpoints.py`); `src/domain/display_names.py`, `models/yolov11_small_end2end/labels.txt`; `src/schemas/curation/research_config.py`; `tests/parity/ledger/` (one new file).
- **Read first and cite:** vulture README ("Handling false positives", `__all__`, <https://github.com/jendrikseipp/vulture>); Python reference on `__all__` (<https://docs.python.org/3/reference/simple_stmts.html#the-import-statement>).
- **Steps:**
  1. P5 first, as the red: the second pass in `check_vulture.py` and a planted case in its test (a function named only in its module's `__all__`; a `_CONST` with one mention). Run it: its list replaces the lists of P1 and P2 and is the work list. The baseline `vulture.txt` stays empty at the end.
  2. P1, P2: delete each symbol, its `__all__` entry and its re-export. The three package `__init__.py` files end with no re-exports; `src/clients/__init__.py` loses `_LAZY` and `__getattr__`. For each name, `rg -w` over `src scripts export docker engine frontend/src examples tests docs/design/v080_rust` before the delete; a name a v080 plan card still needs is reported, not deleted.
  3. P3: for each function, delete it and the tests that only call it; a test that also checks live behavior keeps that part. One row per deleted test in a new `tests/parity/ledger/v8-a-py-dead.tsv` (the `check-parity-ledger` hook asks for it).
  4. P4: delete the code and the whitelist lines; every remaining whitelist line is re-read and its reader named in the hand-back.
  5. S2: the four messages name `./openprocessor models install --only <group>` with the group of `scripts/lib/model_groups.sh:11` (`mobileclip`, `ocr`) or "upload the model again"; the two tests follow (red first).
  6. P13: the API description says "the frame engine"; `make contracts`; commit `contracts/` in the same commit.
  7. L9: delete `models/yolov11_small_end2end/labels.txt` and the row `'yolov11_small_end2end'` of `MODEL_NAMES`; `scripts/research/bench3/models.py` keeps its own path.
  8. P17: only if `rg` finds no reader of `image_prep` and `priorities` of the serving profile in `src/`, `docker/` and `frontend/src`; then drop the two models and the fields and regenerate contracts; else report the reader.
- **Keep-list:** `loop_metrics` (`src/domain/assist_loop_metrics.py`: plan 23 line 463 wires it); `nearest_tracks`, `read_vector` (`src/db/repos/video_track_vectors.py`: plan 15); the contract tables a guard test enumerates (`CHOICE_SOURCES`, `ALL_STEPS`, `QUEUE_PROFILE`, `TABLE_USE`, `ROUTE_CLASSES`, `CLIENT_CALLS` and the others whose whitelist reason names the test); the test reset hooks (`clear_cache`, `reset_labeler_cache`, `reset_policy_caches`, `reset_global_config_store`, `reset_config_stores`, `clear_class_name_cache`, `_reset_registry_for_tests`, `set_project_registry`: they reset module state only the module can reach); `preset_*` in `docker/trainer/augment.py` (read through `globals()`); `SystemActorTask` (named by dotted path); SQLAlchemy models; `RequestRejectedError`; `export/convert_legacy.py`; every route, wire field and Triton-named identifier (OQ-B); `/connection_pool_info` and the alias routes (A0); `scripts/research/**`.
- **Light checks:** `.venv/bin/python -m pytest tests/codegen/test_check_vulture.py` and the touched test files `-q --no-cov`; `ruff`, `mypy`, the vulture and layering hooks, `make contracts-check`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-offline`, `py-db` (the deleted repository functions), `fe-unit` (contract types).

### A9 `v8-a-py-rules`: one copy of each rule, fail closed (Sonnet, effort high; 5 to 6 h)

- **Findings:** P2 (`_DTYPES`), P6, P7, P8, P9, P10, P11, P12, P16.
- **Owns:** the files named in P6 to P12 and P16; `scripts/curation/eval_regions_vs_gt.py`; `scripts/codegen/check_ruff_ratchet.py`, `tests/codegen/test_check_ruff_ratchet.py`, `scripts/codegen/baselines/broad_except.txt`; the wire model and the frontend type of the project stats bytes (`make contracts`); their tests.
- **Read first and cite:** `hashlib.file_digest` and `itertools.batched` (Python 3.12 library reference); `contextlib.suppress` (<https://docs.python.org/3/library/contextlib.html#contextlib.suppress>); the exception pages of SQLAlchemy and httpx for the two routes of P11.
- **Steps:**
  1. P7 first (data integrity): red test, a YOLO label and a COCO box with a NaN coordinate are refused; both importers call `box_norm.normalize_box`; their local clamps go.
  2. P6: `src/domain/box_overlap.iou` is the one function; before repointing, a table test fixes its answer for degenerate, inverted and touching boxes and each of the five other call sites is checked against it (a caller that relied on a different answer is reported with its case).
  3. P8, P9, P10 as their rows say; `scripts/curation/yolo_dataset.py` is deleted when `eval_regions_vs_gt.py` imports the `src` module.
  4. P11: the two routes catch the store's documented errors, log, and say in the answer that the VLM state could not be refreshed [U: the field the wire model already has for it; if none, report instead of inventing one]. `check_ruff_ratchet.py` counts `contextlib.suppress(Exception)` and `suppress(BaseException)` beside `BLE001` (planted case in its test); each of the 17 other sites is narrowed or gets a baseline line with its reason.
  5. P12: `_dir_bytes` returns `None` on `OSError` and the stats answer carries "unknown" (wire model, contract, the screen shows a dash); `busy.py`: an unreadable or unparsable liveness file counts as busy. Red first for both.
  6. P16 as its row says; the `git log` result is quoted in the hand-back.
- **Keep-list:** the meaning of every rule (only the number of copies changes); `box_norm`'s tolerance; `scripts/bench/vectordb/**`; the logged, display-only handlers the audit reviewed and found right (`src/services/embedding_spaces/views.py:70`, `src/routers/curation/vlm_endpoints.py:113`, `src/services/events/stream_guard.py:70,85`).
- **Light checks:** the touched pytest files `-q --no-cov`, `ruff`, `mypy`, the ratchet hooks, `make contracts-check`, `npm run check` for the one frontend type; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-offline`, `py-db`, `py-live` (import and promote), the trainer image tests for P16.
- **Disjoint from A4** by file: `export/weights/common.py` and `scripts/codegen/check_ruff_ratchet.py` are A9's; `check_vulture.py` is A4's.

### A5 `v8-a-setup-scripts`: source-install fixes, the make test targets, `benchmarks/` and `tools/` (Sonnet, effort medium; 4 to 5 h; starts after A1 merges)

- **Findings:** S3, S4 (make and script side), S7, L12, L13, P14, P15.
- **Owns:** `scripts/setup.sh`; `Makefile` (the `test-*`, `test-all`, `bench-*`, `bench-python` targets, `BENCHMARK_DIR`, `CURATION_SERVICES`); `tests/test_endpoints.sh`; `benchmarks/**`; new `scripts/bench/ingest_go/`; `tools/mac_build.sh`; `.pre-commit-config.yaml` (lines 179 to 187, 792, 812, 842, and the names `tools` and `benchmarks` at 350); `.github/workflows/ci.yml:612-619`; `.github/dependabot.yml` (the `gomod` directory); `scripts/test/lib/round_mac.sh`; `scripts/dev/compare_screens.py:6`; `docs/PHONE.md:206`; `deploy/compose/docker-compose.dev.yml` and `docker-compose.home-dev.yml` (the `./benchmarks` mount lines); `pyproject.toml:209,212,667`; `scripts/codegen/check_unreferenced_files.py` and its allowlist line for `benchmarks/.golangci.yml`; `scripts/resize_images.py`; `scripts/clone_reference_repos.sh` and the `clone-refs-*` and `resize-images` targets.
- **Steps:**
  1. S3: `scripts/setup.sh`, before the build loop at line 235: run `scripts/release/build_ffmpeg_base.sh` (it skips when the image exists) and say it takes about two hours once. Red first: a test in `tests/installer/` that the build path of `scripts/setup.sh` calls it (the pattern of the existing setup tests).
  2. S4: each `curl` of the `test-*` and `bench-*` targets and of `tests/test_endpoints.sh` sends `-H "Authorization: Bearer $$OP_API_KEY"`; the targets start with the guard of `Makefile:657` (one shared `require-api-key` prerequisite). Red first: `tests/test_makefile_*.py` style test that no `curl` to a non-public route lacks the header.
  3. S7: delete `Makefile:399-402`; add `curation-probe-worker` to `CURATION_SERVICES` [U: or write why it is left out, if `curation-up` must not start it].
  4. L12: `git mv benchmarks/ingest_benchmark*.go benchmarks/go.mod benchmarks/.golangci.yml scripts/bench/ingest_go/`; delete `clearIndexes` and the `-clear` flag (OpenSearch, port 4607) and add an `-api-key` flag (header as in step 2); `benchmarks/scripts/detect.lua` moves to `scripts/bench/wrk/detect.lua` with the header read from the environment; `benchmarks/scripts/benchmark.py`: [U] the lane checks whether `scripts/bench/` already covers what it measures; if yes delete it and `bench-python`, else move it beside the others. `benchmarks/README.md` content merges into `scripts/bench/README.md`; `benchmarks/results/.gitkeep` goes (results belong in `.claude/tmp/` or `artifacts_local/`). Repoint the hooks, CI lines, Dependabot directory, the two overlay mounts and `pyproject.toml:212`.
  5. L13: `git mv tools/mac_build.sh scripts/dev/mac_build.sh`; repoint its six readers and the two regexes.
  6. P14: `resize-images` calls `$(V)/python scripts/resize_images.py <input_dir>` with the options the script's parser has (no `activate`), or the target and the script both go if `rg` finds no other user; say which in the hand-back.
  7. P15: read the `ATTRIBUTION.md` entries for the End2End export and DeepStream-Yolo; if none tells a person to clone them, delete `scripts/clone_reference_repos.sh`, the five `clone-refs-*` targets and `reference_repos` from `pyproject.toml:209,667` and `.gitignore`; else report.
- **Keep-list:** `scripts/bench/**` as it is; `docs/benchmarks/**` (measured results, owner rule: never pruned); `docker/bench/**`; the wrk and Go measurements' meaning (only the credential and the dead clear change).
- **Light checks:** `bash -n`, `shellcheck`, `shfmt`; `go vet` and the golangci hook on the moved files; the touched pytest files; `make -n test-all bench-detect`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** the make targets against a running stack with a real key.
- **Shared with A1 (A1 first):** `Makefile`, `.pre-commit-config.yaml`, the two dev overlays. **Shared with A3 (either order):** `.pre-commit-config.yaml:350`, `pyproject.toml`, `check_unreferenced_files.py` (different names on the same lines: the second merge resolves by hand, both names removed).

### A6 `v8-a-rust`: test-only code out of the libraries, one key constant (Sonnet, effort medium; 4 h)

- **Findings:** R2, R3, R4, R5, R7.
- **Owns:** `engine/crates/op_engine_client/**`; the files named in R3, R4, R5, R7; `scripts/codegen/check_rust_unused_pub.py` and `tests/codegen/` test of it; `scripts/codegen/baselines/rust_unused_pub.txt`.
- **Read first and cite:** the Rust Reference on conditional compilation (`#[cfg(test)]`, <https://doc.rust-lang.org/reference/conditional-compilation.html>); Cargo book, "Features" (<https://doc.rust-lang.org/cargo/reference/features.html>).
- **Steps:**
  1. R3 first, as the red: `check_rust_unused_pub.py` stops counting a use inside `tests/`, a `*tests.rs` file or a `#[cfg(test)]` module; its test plants one test-only `pub fn`. Run it: the list it prints is the work list (it replaces the candidates of R3). Each item: delete it, or make it `#[cfg(test)]`, or move it into the test that uses it. The baseline stays empty.
  2. R2: delete `src/model_server.rs`, `ModelServerSettings`, `model_server_channel`, `ready_for` and `tests/engine/model_server.rs` after `rg -w` shows no other user; fix the crate's doc comment to "the frame engine's client, used by the load generator".
  3. R4: `pub const UPLOAD_ACCEPTED_EXTENSIONS_KEY` in `op_config::formats`; both crates use it.
  4. R5, R7 as their rows say.
- **Keep-list:** `libraw_sys` (no user yet: plan 23 line 139 wires it in a feature lane); `op_jobs`, `op_db` (OQ-A); `frame_engine_loadgen`, `op_upload_loadgen` (bench and test tools); `gpu_parity`; the three `gpu_kernels_ptx_sm*` crates and `frame_engine_cubins` (generated, tracked on purpose); the vendored protos of `gpu_frame/proto/` and their Triton provenance notes; every metric and setting name (OQ-B); `engine/video_engine/` (DS1).
- **Light checks:** `scripts/dev/native_cargo_scoped.sh` clippy and tests of the touched crates (CPU only), `cargo fmt`, `cargo shear`, the checker's pytest file; `cargo clean` of the lane's `CARGO_TARGET_DIR` before hand-back.
- **Pending wave run:** tiers `native`, `gpu-device`.

### A7 `v8-a-docs-rest`: the docs no other lane owns (Sonnet, effort low; 3 h; starts after A1, A2 and A5 merge)

- **Findings:** S6, S9, D1, D3 (`docs/README.md`), D4, D5 (`docker/test/README.md`), D6 (`ATTRIBUTION.md`), D8 (`CONTRIBUTING.md`, `docker/test/README.md`).
- **Owns:** `scripts/README.md`; `docker/test/README.md`; `docs/PERFORMANCE.md`; `docs/README.md`; `ATTRIBUTION.md:367`; `export/README.md` (file table); `CONTRIBUTING.md:292`; `CLAUDE.md:71` (the crates row; the services table is Q8b's); new `docker/{frame-engine,op-server,postgres,kernel-builder,app,library-render,trainer,bench}/README.md` of five lines each (what the image is, which Dockerfile target builds it, which compose service runs it).
- **Steps:** each row of the findings as written; `scripts/README.md` is rewritten from `ls scripts` (one row per folder, the root scripts, no file that does not exist); in `docs/PERFORMANCE.md` nothing measured is removed (owner rule), the Triton scaling section gets the heading "History: the 0.6 and 0.7 model server" and a first line pointing at the frame-engine page.
- **Keep-list:** every number in `docs/PERFORMANCE.md` and `docs/benchmarks/`; `docs/WHITEPAPER.md` (it says it measures the 0.6 architecture); `docs/FACE_RECOGNITION_IMPLEMENTATION.md`, `docs/OCR.md` (current).
- **Light checks:** `.venv/bin/python scripts/docs/check_docs_vs_code.py`; markdownlint and the unreferenced-files hook through `scripts/dev/lane_check.sh`.

### A8 `v8-a-frontend`: one copy of each list, true comments, the dev-origin name (Sonnet, effort medium; 4 to 5 h)

- **Findings:** F1, F2, F3, F4, F5, F7.
- **Owns:** the files named in F1 to F5 and F7; one new contract test under `frontend/src/lib/contract/`; for F5 also `env.template:1610`, `docker-compose.yml:2287`, `src/config/retired_env.py`, `engine/crates/op_config/src/retired.rs`, `scripts/lib/retired_env.sh`, `contracts/json/retired_env.json` (generated), `tests/config/test_retired_env.py`, and the frontend tests that set the variable.
- **Read first and cite:** Vite "Env Variables and Modes" (<https://vite.dev/guide/env-and-mode>); SvelteKit `$env/static/public` (<https://svelte.dev/docs/kit/$env-static-public>).
- **Steps:** F1: `TEXT_MATCHES` exported once from `types_itemFilter.ts`, the three other copies import it, `VehicleMatch` becomes `(typeof TEXT_MATCHES)[number]`. F2: one test that loads `contracts/openapi/*.json` and asserts each listed constant equals (or, for `PROMOTE_PHASES` and `PLACE_LEVELS`, is a named subset of) its served enum; red first by changing one value. F3, F4 as written. F5: rename in the nine places, add `PUBLIC_TRITON_API_URL` to the retired list with the message "renamed to `PUBLIC_API_URL`", regenerate the contract (`scripts/codegen/retired_env_contract.py`). F7: `rg` each file name over the tree; delete what nothing links.
- **Keep-list:** the three sharing screens and their `knip.production.jsonc` entry (plan 23 card F12 links them); `/connect/phone` (opened by the iOS app); the wire names `triton_name`, `triton_unloaded`, `kind: 'triton'` in `frontend/src/lib/types_*.ts` (OQ-B); `legacyRedirectTarget` (OQ-C); `frontend/docs/releases/*.md`; `frontend/CHANGELOG.md` (Q9).
- **Light checks:** `npm run check`, `npm run lint`, `vitest` on the touched files, the knip hooks, `.venv/bin/python -m pytest tests/config/test_retired_env.py -q --no-cov`; `scripts/dev/lane_check.sh`. F4 is seen in a browser on the models page: pending wave run (a lane starts no stack).
- **Pending wave run:** `frontend` tier (e2e), the docs-site build.
- **Shared with A3 and plan 25's lanes:** `env.template`, `docker-compose.yml` (one line each; merge after A3).

### Inputs for lanes that already own the files (no new lane)

| To | Findings | Exact change |
|---|---|---|
| Q8b (`README.md`, `INSTALLATION.md`, `docs/ARCHITECTURE.md`, the services table of `CLAUDE.md`, CLI help) | S1, S2, S4, S5, S8, D2, D3, D6, D7 | `INSTALLATION.md:938-939` to `--skip-models`; delete the `export` subcommand from `INSTALLATION.md:748`, `CLAUDE.md` and the help example `scripts/lib/cli_core.sh:678`; `README.md:213` gains `export OP_API_KEY=...` and the header; the eleven group names of `scripts/lib/model_groups.sh:11`; the missing services of D2 and a test in `tests/` that every service of `docker-compose.yml` is named in both tables; `README.md:466` to `docs/design/v080_rust/00_plan.md`; the password-list and FAISS and index wording |
| Q8a (`docs-site/docs/**`) | S1, S4, D5, D8 | `getting-started/quick-start.mdx:76,112`, `:27-35`; `developer-guide/screenshots.mdx:160,163`; `getting-started/compose-profiles.mdx:17,74-84`; `developer-guide/deployment.mdx:31` after A1 |
| PD4 (`getting-started/model-export.mdx`) | S5 | line 21: the real group names |
| LD1 (`deploy/helm/README.md`) | L11 | lines 3 and 5: "the frame engine in one GPU pod", "the fake engine of `docker/test/`" |
| A0 of plan 23 (the API surface list) | P13, P18 | candidates: `GET /connection_pool_info`, the `/health` alias of `/ready`, the `use_cache` parameter of `src/routers/embed.py:230`, `DELETE /crops/{id}/label` (`src/routers/curation/label_undo.py:93`), the empty `deprecated` list of `src/routers/health.py:348` |
| E8 of plan 25 | P19 | `scripts/curation/backfill_scores.py:56` and `scripts/curation/worker/runner.py:100` read their switch through the project feature, not a hand parser |
| Q9 (`docs/VISION_AND_GOALS.md`, `VERSION`, `engine/Cargo.toml` version) | - | `docs/VISION_AND_GOALS.md:162-165` ("nothing in it is built yet") and the 0.7.0 version strings are already Q9's close-out work |

## 5. Order, shared files and hours

| Wave | Lanes (parallel) | Starts when |
|---|---|---|
| a | A1, A2, A4, A6, A8, A9 | now, before the feature waves of plan 21 |
| b | A3, A5 | A1 merged (A8's two shared lines merge after A3) |
| c | A7 | A1, A2, A5 merged |

Merge order where files are shared: A1, then A2 (`.pre-commit-config.yaml`, `CLAUDE.md`, `tests/test_dependency_manifest.py`); A1, then A3 and A5 (`Makefile`, `.pre-commit-config.yaml`, `setup-openprocessor.sh`, the moved overlays, `.gitignore`); A3, then A8 (`env.template`, `docker-compose.yml`); A4, then A9 (`contracts/` is generated: the second merge runs `make contracts` again); A7 last (`CLAUDE.md`, `CONTRIBUTING.md`). `tests/test_endpoints.sh` is A5's here and A1-1's later (plan 23). The cards of plans 21 to 25 that name a root overlay or a root requirements file (`rg -n 'docker-compose\.[a-z-]+\.yml|requirements[a-z-]*\.txt' docs/design/v080_rust/2[1-5]*.md`) mean the moved file after A1 and A2; the coordinator says so in each brief (for example DS1 and LD2). Plan 25's lanes E1b, E3 and E4a rewrite `env.template` and `setup-openprocessor.sh`: A1 and A3 merge before they start, or the coordinator hands them this plan's line lists. After each merge batch the coordinator runs both hook stages with `--all-files`; the one test wave covers all nine lanes.

| Lane | Model, effort | Hours |
|---|---|---|
| A1 `v8-a-compose-move` | Sonnet, high | 6 to 7 |
| A2 `v8-a-requirements-move` | Sonnet, medium | 3 to 4 |
| A3 `v8-a-weights-dir` | Sonnet, high | 4 to 5 |
| A4 `v8-a-py-dead` | Sonnet, high | 5 to 6 |
| A5 `v8-a-setup-scripts` | Sonnet, medium | 4 to 5 |
| A6 `v8-a-rust` | Sonnet, medium | 4 |
| A7 `v8-a-docs-rest` | Sonnet, low | 3 |
| A8 `v8-a-frontend` | Sonnet, medium | 4 to 5 |
| A9 `v8-a-py-rules` | Sonnet, high | 5 to 6 |
| **Nine lanes** | | **38 to 45 lane hours; about 15 hours wall clock in the three waves, plus the one test wave** |

A1 and A3 touch the installer's upgrade path and A9 touches import and promote: each gets an independent review (Sonnet) before its merge. No lane needs Opus or Haiku: the mechanical parts sit inside lanes that also need judgment. After the owner's answers: OQ-A about 3 h, OQ-B about 6 h, OQ-C about 1 h, each as one more lane.

## 6. Decisions for the owner (each with a recommendation)

- **OQ-A: the Rust job runner (`op_jobs`) and its database client (`op_db`). DECIDED 15 Dec 2026: option (1), done by lane `v8-rm-rust-jobs-db`; the crates are parked on the branch `parked/rust-jobs-db` at `1bb01326aa`.** No shipped binary contains them; Celery runs every job; the standing decision of 16 Nov 2026 keeps jobs in Python. Options: (1) delete both crates, `engine/crates/op_db/schema/head.sql`, the `dump_schema.py --check` step, the CI step `ci.yml:533`, their layering rows and their three settings from plan 25's inventory, with a git bundle of the two folders saved first; (2) keep them as tested, unshipped code and say so in `CLAUDE.md` and in each crate's first line. **Recommendation: (1)** if no 0.8.0 lane wires a role into `op-server`; the tag `baseline-python-before-rust` and the bundle keep the work. A lane of about 3 h (Sonnet) follows a yes. [U] `head.sql` is also read by plan 23's cards as the schema reference (lines 98, 298, 491); if the owner wants that file kept, it moves to `src/db/` with its check.
- **OQ-B: Triton names in the contract.** `triton_name`, `triton_unloaded`, `triton_loaded`, the health key `triton`, `kind: 'triton'`, the metric `op_frame_engine_triton_call_errors`, the classes `TritonModelConfig` and `TritonUnloadError`. Renaming the wire names is a breaking API change across `contracts/` and the frontend types (`phone/` does not use them). **Recommendation:** rename in 0.8.0 together with the other breaking changes Q9 already lists (one old and one new name per field in the upgrade notes), as one lane after the feature waves (about 6 h, Sonnet, effort high), because 0.8.0 is the release that removes Triton and a later rename breaks clients twice. `tritonclient` as a dependency stays: it is the gRPC client of the KServe protocol the engine speaks.
- **OQ-C: the redirect for pre-`/p/<slug>/` URLs** (F6). **Recommendation:** delete `legacyRedirectTarget` and `routes/[...legacy]/`; the root redirect keeps a three-line form. The standards allow no compatibility path and the old URLs predate 0.5.0.
- **OQ-D: `dist/` and the stale part of `artifacts_local/`** (appendix C). **Recommendation:** the owner deletes `dist/` and the "stale" rows after a look; about 0.6 GB of small folders, and nothing in them is the only copy of a result.

## 7. Checked and not a problem

- **Unreferenced files and docs links:** `scripts/codegen/check_unreferenced_files.py` and `scripts/docs/check_docs_vs_code.py` are clean at `8ebd5cdbe5`.
- **`release-manifest.txt`:** every path exists; `scripts/lib/setup_prereq.sh` and `setup_services.sh` are checkout-only on purpose.
- **`native/` paths:** none left outside history (`CHANGELOG.md`, old plans); `tests/native/` and the marker are names, not paths.
- **`scripts/lib/legacy_models.sh`, `model_renames.sh`:** the 0.7.0 to 0.8.0 upgrade steps, not shims; deleted with the upgrade code after 0.8.0.
- **`refuse_control_plane_only_install` and `docker-compose.cpu.yml`:** the refusal of a mode retired in 0.7.0; stays by the retired-settings cut line of plan 24.
- **`libraw_sys`:** no user yet; plan 23 line 139 says so and its lane wires it.
- **The three unmounted sharing screens:** linked by plan 23 card F12.
- **`engine/video_engine/` and `docker/video-engine/`:** live (the `video` tier); deletion is DS1 of plan 21.
- **Cargo features:** every declared feature is enabled by a Dockerfile, CI, `scripts/test/tiers.toml` or a phone build script; every `cfg(feature)` names a declared feature.
- **Rust leftovers:** no `TODO`, `FIXME`, `todo!` or `unimplemented!` outside vendored and bindgen code.
- **Rules written in both Rust and Python that are tied by a generated contract:** CORS, CSRF, derived keys, retired settings, capture cases, upload validation, front routes, job kinds, segmenter wire, QuickTime time rules, the duplicate hash (`imohash`), the footprint table (`tests/test_footprint_tables.py`).
- **Frontend routes:** all 107 pages are linked; `/connect/phone` is the phone app's deep link. API call sites are checked against the OpenAPI by `frontend/src/lib/contract/endpointCatalog.test.ts`.
- **OpenSearch in `scripts/bench/vectordb/`:** the vector-store comparison benchmark (kept for the paper), not product code.
- **`config.pbtxt` files:** the engine's model config format, not a Triton leftover.
- **`config_templates/`, `data/`, `monitoring/`, `images.lock`, `.test_durations`, `cache/huggingface/.gitkeep`:** each has a reader (section 3.7).
- **`docs/WHITEPAPER.md`, `docs/FACE_RECOGNITION_IMPLEMENTATION.md`, `docs/OCR.md`:** linked and honest about what they describe.
- **Helm status note:** present in both pages.
- **Versions (`VERSION`, `engine/Cargo.toml` 0.7.0) and the vision page:** Q9's close-out.
- **Vulture parity:** run as `check_vulture.py` runs it, every unused function, class or method outside the whitelist is zero; the whitelist's other reasons are true (the `preset_*` functions read through `globals()`, `SystemActorTask` named by dotted path, the wire and manifest fields, the contract tables a guard test enumerates).
- **Test reset hooks in production modules** (`clear_cache`, `reset_config_stores`, `_reset_registry_for_tests`, `set_project_registry` and the like): called by tests only, on purpose; they reset module state that only the module can reach.
- **Broad `except Exception` with an empty body:** every one in `src/` sits in a file `baselines/broad_except.txt` lists with a reason; the narrow handlers that return an empty answer were read and are logged, display-only or fail closed, except P11 and P12.
- **`TODO`, `FIXME`, `HACK`:** none in `src`, `scripts`, `export` (Python) or `engine/crates` (Rust).
- **`export/convert_legacy.py`, `scripts/purge_*.py`, `scripts/security-scan.sh`, `scripts/setup_face_test_data.sh`:** each has a caller (the upgrade, the Dockerfile, a make target).
- **Hand-run tools with only a test and a doc as readers** (`scripts/codegen/check_kernel_writer.py`, `scripts/codegen/test_ledger.py`, `scripts/bench/detector_profiles.py`, `scripts/datasets/coco_val_pin.py` and the like): documented as run by hand; not dead.
- **Env variables:** plan 25. **Unused tables and columns:** migration 0098 and the lane holding 0099. Neither was re-audited.

Not covered: methods inside classes and class-body fields (Python); `scripts/research/` (kept for the paper); `src/db/models` for a table consumer per model; `phone/` code; `docs/CURATION.md`; the body of `setup-openprocessor.sh` beyond the functions named here; `faces_rs`, `vit_rs`, `ppocr_rs`, `gpu_trt`, `op_phone_*` for test-only items (A6's checker change covers them); a run of the installer or of any stack.

## Appendix A: every reader of a compose overlay [E]

Made with `rg -n --hidden 'docker-compose\.(backup-nas|data-dir|dev|docs|gpu-arbiter|gpu-clustering|home-dev|home|pgbouncer|quarantine)\.yml'` at `8ebd5cdbe5`. Left out on purpose: `CHANGELOG.md`, `docs/design/`, `docs/releases/`, `docs/reviews/`, `docs/benchmarks/` (history; they keep the old names). Format: file, then line numbers.

### A.1 By name (29 code and config files, 49 test files, 31 doc files)

Code, config, scripts, CI:

- `docker/bench/three_stacks/up.sh`: 179
- `docker-compose.data-dir.yml`: 8
- `docker-compose.dev.yml`: 21, 26
- `docker-compose.gpu-arbiter.yml`: 28
- `docker-compose.gpu-clustering.yml`: 27
- `docker-compose.home-dev.yml`: 1, 5
- `docker-compose.home.yml`: 45
- `docker-compose.pgbouncer.yml`: 14
- `docker-compose.quarantine.yml`: 25
- `docker-compose.yml`: 229, 460, 1376, 2291, 2383
- `Dockerfile`: 762
- `env.template`: 340, 357, 473, 476, 721, 1239, 1298, 1342, 1615, 1672, 1743, 1766
- `frontend/nginx.conf`: 393
- `.gitignore`: 162, 164, 166, 168, 170, 172, 175, 176, 180
- `Makefile`: 14, 19, 23, 134
- `monitoring/prometheus.yml`: 114
- `release-manifest.txt`: 4, 45, 46, 47, 48
- `scripts/backup/cli.py`: 49
- `scripts/docs/check_docs_vs_code.py`: 102, 103, 104, 105
- `scripts/lib/backup_nas.sh`: 5
- `scripts/lib/cli_quarantine.sh`: 45, 46
- `scripts/lib/compose_files.sh`: 152, 154, 195, 307, 323, 324, 325, 334, 335, 339, 340, 351, 352
- `scripts/lib/data_dir.sh`: 6, 15
- `scripts/lib/footprint.sh`: 22
- `scripts/release/acceptance_phases_layout.sh`: 17
- `scripts/setup.sh`: 49
- `setup-openprocessor.sh`: 700, 1911, 2123, 2173, 2177
- `src/config/gpu_arbiter.py`: 138
- `src/services/library/quarantine.py`: 4

Tests:

- `tests/backup/test_sources.py`: 157
- `tests/compose/test_api_front.py`: 100
- `tests/compose/test_app_member_env.py`: 30
- `tests/compose/test_app_run_script_inputs.py`: 4, 27
- `tests/compose/test_arbiter_overlay.py`: 19
- `tests/compose/test_backup_services.py`: 191
- `tests/compose/test_control_plane_services.py`: 284, 293, 324
- `tests/compose/test_data_dir_first_start.py`: 26
- `tests/compose/test_db_secret_mounts.py`: 203, 206, 208
- `tests/compose/test_frame_engine_service.py`: 58
- `tests/compose/test_graceful_shutdown_grace.py`: 109
- `tests/compose/test_home_overlay.py`: 1, 39
- `tests/compose/test_image_keys_cover_compose.py`: 41, 45
- `tests/compose/test_images_build_and_overlays.py`: 43, 46, 50, 81, 121, 143, 146, 148, 149, 154, 198, 199, 211, 271, 272
- `tests/compose/test_init_process.py`: 31, 32, 33, 34, 35, 36, 37, 84, 122
- `tests/compose/test_media_workers.py`: 27
- `tests/compose/test_ml_image_wiring.py`: 89
- `tests/compose/test_model_preload_consumers.py`: 29
- `tests/compose/test_monitoring_targets.py`: 72
- `tests/compose/test_mounts_and_env_wiring.py`: 143, 153, 164
- `tests/compose/test_new_service_hardening.py`: 76
- `tests/compose/test_ops_wiring_1108.py`: 15, 21, 27, 68
- `tests/compose/test_overlay_render.py`: 18, 26, 27, 29
- `tests/compose/test_pgbouncer_overlay.py`: 14, 69
- `tests/compose/test_photo_path_consumers.py`: 38, 41
- `tests/compose/test_ports_names_and_project_name.py`: 204, 209
- `tests/compose/test_quarantine_overlay.py`: 3, 17, 125
- `tests/compose/test_video_engine_service.py`: 70
- `tests/compose/test_worker_healthchecks.py`: 26
- `tests/curation/test_vlm_url_policy.py`: 133
- `tests/installer/test_backup_app_services.py`: 28
- `tests/installer/test_backup_nas.py`: 1, 28
- `tests/installer/test_cli_compose_files.py`: 24
- `tests/installer/test_cli_config_set.py`: 133
- `tests/installer/test_cli_layout.py`: 40
- `tests/installer/test_cli_ops.py`: 36, 56, 75, 108, 112
- `tests/installer/test_compose_file_list.py`: 161, 165, 166, 216, 217, 218
- `tests/installer/test_data_dir.py`: 1, 21
- `tests/installer/test_image_names.py`: 56
- `tests/installer/test_install_from_release_dir.py`: 117, 121
- `tests/installer/test_layout_option.py`: 180
- `tests/installer/test_no_literal_layout_services.py`: 121
- `tests/installer/test_upgrade_dump.py`: 157
- `tests/test_dependency_manifest.py`: 74
- `tests/test_env_surface.py`: 122, 137, 177, 179, 221, 239
- `tests/test_makefile_dev_targets.py`: 57, 64
- `tests/test_no_search_service_shell.py`: 47
- `tests/test_runtime_import_closure.py`: 85
- `tests/test_version_consistency.py`: 74, 75

Docs:

- `ATTRIBUTION.md`: 1014
- `CLAUDE.md`: 87, 90, 92, 129
- `docs/ARCHITECTURE.md`: 90, 94, 140, 144, 682
- `docs/CURATION.md`: 338
- `docs/research/cluster_types.md`: 142
- `docs/research/gpu_clustering.md`: 5, 65
- `docs-site/architecture-diagrams/specs/backup-and-restore.workflow.json`: 156
- `docs-site/docs/configuration/advanced.mdx`: 222, 322
- `docs-site/docs/configuration/basic.mdx`: 103
- `docs-site/docs/cropwright/configuration/environment-variables.md`: 40
- `docs-site/docs/cropwright/developer-guide/development-setup.md`: 26
- `docs-site/docs/cropwright/getting-started/quick-start.md`: 38, 41, 48
- `docs-site/docs/cropwright/operations/deployment.md`: 15, 76
- `docs-site/docs/cropwright/operations/upgrading.md`: 13
- `docs-site/docs/deployment/security.mdx`: 103
- `docs-site/docs/deployment/sizing-and-storage.mdx`: 56
- `docs-site/docs/developer-guide/curation-internals.mdx`: 86
- `docs-site/docs/developer-guide/deployment.mdx`: 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 49
- `docs-site/docs/developer-guide/jobs-and-leases.mdx`: 71, 75
- `docs-site/docs/developer-guide/library-backup-dev.mdx`: 31
- `docs-site/docs/developer-guide/library-browse-dev.mdx`: 49
- `docs-site/docs/getting-started/compose-profiles.mdx`: 65
- `docs-site/docs/getting-started/installer.mdx`: 161
- `docs-site/docs/guides/library-browse-and-tidy.mdx`: 62
- `docs-site/docs/operations/control-plane.mdx`: 93
- `docs-site/docs/operations/storage.mdx`: 99, 100
- `docs-site/docs/operations/workers.mdx`: 46, 109, 153
- `docs-site/static/architecture/backup-and-restore.html`: 5201
- `frontend/CLAUDE.md`: 373
- `frontend/README.md`: 34, 198
- `INSTALLATION.md`: 465, 504, 760

### A.2 By glob or pattern (these go silent after the move unless changed: finding L2)

- `.dockerignore`: 45
- `.gitignore`: 158
- `.pre-commit-config.yaml`: 350, 467
- `scripts/docs/check_docs_vs_code.py`: 253, 287
- `src/services/backup/sources.py`: 130
- `tests/compose/test_api_front.py`: 190
- `tests/compose/test_frame_engine_service.py`: 25
- `tests/compose/test_graceful_shutdown_grace.py`: 42
- `tests/compose/test_image_keys_cover_compose.py`: 62
- `tests/compose/test_model_cache_mounts.py`: 19
- `tests/compose/test_no_container_name.py`: 15
- `tests/compose/test_published_port_plan.py`: 28
- `tests/compose/test_store_volume.py`: 233
- `tests/test_no_search_service_shell.py`: 21
- `tests/test_no_triton.py`: 109
- `tests/test_version_consistency.py`: 69

`src/services/backup/sources.py:130` keeps its root glob (A1 keep-list). `.gitignore:158`, `.dockerignore:45` and `.pre-commit-config.yaml:350,467` are steps 9 of A1 (line 350 needs no change: `deploy/` is already in its folder list).

## Appendix B: readers of the root requirements files [E]

Made with `rg -n -P '(^|[^/A-Za-z0-9_-])requirements(-(test|ml|export|bench))?\.txt'`, without the five files themselves, `scripts/research/`, `docs/research/`, `ATTRIBUTION.md` and the history folders of appendix A. A line that opens, copies, installs, hashes or matches the path changes in A2; a line that only names the file in a sentence stays, because the base names stay.

Code, config, scripts, CI:

- `.github/dependabot.yml`: 32, 33
- `.github/workflows/ci.yml`: 67, 69, 73, 110, 129, 133, 196, 198, 202, 277, 278, 293, 314, 316, 320, 321, 329, 418, 487, 608, 677, 687, 689
- `.github/workflows/security-scan.yml`: 46, 154, 155, 156, 165, 166, 171, 172
- `.pre-commit-config.yaml`: 567
- `.pre-commit-config.yaml (escaped names)`: 361, 579, 656, 738
- `Dockerfile`: 18, 160, 163, 186, 195, 211, 222, 512
- `docker/frame-engine/cuda-pins.txt`: 8
- `engine/crates/op_local_file/src/imohash.rs`: 1
- `examples/bakeoff/license_plate/__init__.py`: 13
- `pyproject.toml`: 118, 136
- `scripts/bench/_print_rules.py`: 8
- `scripts/bench/final/report.py`: 53
- `scripts/bench/vectordb/export_embeddings.py`: 3
- `scripts/codegen/baselines/test_skips.txt`: 24
- `scripts/codegen/imohash_goldens.py`: 4
- `scripts/codegen/video_engine_stubs.py`: 13
- `scripts/dev/audit_advisories.sh`: 14, 15, 41, 42, 43, 44, 45, 65
- `scripts/release/image_budgets.tsv`: 34
- `src/services/accounts/oidc_provider.py`: 7
- `src/services/library/calendar/caldav.py`: 4

Tests:

- `tests/bench/test_sqlaudit_load_plan.py`: 415
- `tests/compose/test_ml_image_wiring.py`: 149
- `tests/compose/test_worker_recycle_jitter.py`: 46
- `tests/curation/test_trainer_smoke.py`: 10
- `tests/differential/test_runner.py`: 23, 451
- `tests/docker/test_render_image_licence.py`: 24, 25
- `tests/export/test_trt_mobileclip_export.py`: 26
- `tests/installer/test_api_probe.py`: 4
- `tests/installer/test_dockerfile_seed.py`: 72, 75
- `tests/integration/test_health_endpoints.py`: 165
- `tests/library/test_caldav_environment.py`: 53
- `tests/parity/ledger/export-native.tsv`: 94, 229
- `tests/parity/ledger/s-b1.tsv`: 2
- `tests/release/test_attribution_covers_pins.py`: 3, 31, 49
- `tests/research_scripts/test_plates.py`: 4
- `tests/test_control_plane_pins.py`: 55, 56, 71, 76, 77, 82, 84, 89, 96, 98
- `tests/test_dependency_manifest.py`: 5, 14, 23, 55, 105, 126, 137, 148, 178, 181, 247
- `tests/test_dockerfile_hygiene.py`: 331, 341, 803, 1018, 1021
- `tests/test_no_search_service.py`: 40, 41
- `tests/test_readme_sample_walker_and_docker_test_path.py`: 16, 17, 19, 86, 91, 92
- `tests/test_requirements_contract.py`: 6, 21, 43, 50, 67, 76, 100, 101, 104, 106, 115, 126, 156, 169, 220, 222, 230, 232, 253, 262, 273, 274
- `tests/test_runtime_import_closure.py`: 3
- `tests/test_segmenter_dockerfile.py`: 95
- `tests/test_tensorrt_pins.py`: 33, 52
- `tests/test_trainer_requirements_runtime.py`: 1, 2, 41, 48
- `tests/trainer/test_trainer_import_minimal.py`: 62, 66

Docs:

- `CLAUDE.md`: 34, 36, 182
- `CONTRIBUTING.md`: 35, 89, 90, 248, 253
- `docs-site/docs/developer-guide/deployment.mdx`: 175
- `docs-site/docs/developer-guide/restart-after-update.md`: 18
- `docs-site/docs/developer-guide/setup.mdx`: 35, 40

Also: the usage lines in the files' own headers (`requirements-test.txt:17,19`, `requirements-bench.txt:2`) and the install hints at the top of the twelve `scripts/research/**/requirements.txt` files.

## Appendix C: `artifacts_local/` in the main checkout (untracked; listed, not deleted) [E]

Sizes from `du -sm` on 15 Dec 2026; the folder holds about 178 GB in 94 entries. "Stale" means: superseded, dated, and nothing in the tracked tree or the live notes reads it. Whoever deletes opens the folder first; a result that exists nowhere else is copied to the place named in the last column before the delete.

### Keep

| Entry | Size | Why |
|---|---|---|
| `datasets/`, `dataset_archive/` | 53 GB | benchmark and test sets (public sets, the video set, manifests, `INDEX.md`); read by `scripts/bench/`, `scripts/research/` and the round |
| `deploy/` | 42 GB | the install folders of the dev and test stacks |
| `models/` | 31 GB | the shared model cache (`OP_MODEL_CACHE_DIR` of the stacks) and model files that are not published |
| `test_inputs/` | 18 GB | inputs of the GPU device tests, with a README that says how each was made |
| `bench/`, `baselines/`, `scale/`, `sweeps/`, `speed_1113/`, `retrieval_baseline/`, `cluster_search/` | 21 GB | measured results and corpora (owner rule: benchmark and bake-off data is kept for the paper) |
| `research/`, `research_runs/`, `near_dup/`, `sharpcal_aggregates/`, `raw_decoder_survey_20261210/`, `storage_layout/`, `pins/` | 6.6 GB | evidence the pages under `docs/research/` cite |
| `native_runtime/`, `native_engine/` | 4.4 GB | tracker captures, detector-speed and kernel evidence cited by the v080 plans |
| `reports/`, `gates/`, `ui_acceptance/`, `screens/`, `live_checks/`, `checkpoints/`, `LEDGER.md` | 3.1 GB | gate reports, the comparison with Immich, lane checkpoints; kept until 0.8.0 is tagged, then reviewed |
| `v080_models/`, `onnx_assets/`, `onnx_assets_0.7.0/` | 0.3 GB | model files the upgrade and parity tests read |
| `plan_hub/` | 28 MB | the private plans and its tools |
| `PARKED_WORK/` | 0.3 GB | the one place for unmerged work (bundles, with a README) |
| `licensing/`, `private/`, `model_versions/`, `briefs/` | small | notes the owner keeps |
| `pe_text_export` | link | a link to the NAS |

### Stale candidates

| Entry | Size | What it is | Where the information lives |
|---|---|---|---|
| `base_families_a/`, `base_families_b/`, `base_families_c/`, `base_gpu_export/`, `base_gpu_train/` | 0.57 GB | five full copies of the repository of 6 Nov 2026 (gate bases) | git history |
| `venvs/` | 0.64 GB | one research venv | `scripts/research/photo_quality/requirements.txt` rebuilds it |
| `runs/` | 0.31 GB | run logs of 10 to 13 Nov 2026 | the gates are tagged; open first for a result not in `docs/benchmarks/` |
| `r1/`, `r2/`, `r2round/`, `gate/`, `b0gate/`, `b1gate/`, `acc-v050/`, `bench045-archive/`, `upgrade_1110/`, `b7_results/`, `b8_results/`, `fixa/` to `fixd/`, `logs/` | 0.13 GB | logs and outputs of the 0.5.0 to 0.7.0 gates and acceptance runs | the releases, `CHANGELOG.md`, `docs/benchmarks/` |
| `b4_plans/`, `b6_plans/`, `b7_plans/`, `b9_plans/`, `qw2_plans/`, `qw3_plans/`, `planfix/`, `plan_review_1117/`, `plan_review_1119/`, `master_plan_review.md`, `plan-gists-held/`, `drafts/`, `gh-drafts-2026-11-05/` | 0.1 GB | plan drafts and reviews of October and November | `docs/design/` (the merged plans), `plan_hub/`, the GitHub issues |
| `b4_screens/`, `qw2_screens/`, `browser_checks_1110/`, `images_1110/`, `ux_audit_1112/`, `ux_review_1112/`, `uxr_b/`, `walk_1112/`, `wf2e/` | 0.06 GB | screenshots and walk scripts of UI checks before the 0.7.0 screens | the UX rules and audit in `plan_hub/chapters/`; current screens are in `screens/` |
| `audit/`, `hub_audit/`, `issue_review/`, `imgfix/`, `review/`, `sam3trt/` | 0.02 GB | one-off audit scripts and outputs | the issues they closed; `docs/research/` for the segmenter note |
| `archive/`, `stale_untracked_2026-11-04/`, `scratch_kept_1118/`, `cleanup/`, `cleanup_1118/`, `cleanup_1116.sh`, `cleanup_tmp_2026-12-07.sh`, the nested `artifacts_local/` | 0.02 GB | earlier cleanups' "kept just in case" piles and their scripts | the cleanup script in use is `plan_hub/tools/op_cleanup.sh`; open `scratch_kept_1118/README.md` and the two notes of `stale_untracked_2026-11-04/` first and move anything still wanted to `PARKED_WORK/older_items/` |
| `COMPUTE_WINDOW_1108.md`, `GPU_QUICK_TIER.md`, `OWNER_DECISIONS_PENDING.md`, `STATUS_STOP_POINT_1110.md`, `docs_issue_numbers.json`, `docs_placeholder_map.txt`, `compose.trial-source.yml`, `ladder10k.py`, `ladder10k_b.py` | small | loose status notes and one-off scripts of October and November | superseded by plan 21 and the live hand-off note; the two scripts by `scripts/bench/` |
| `minio-test.env`, `minio-live.env` | small | env files of old object-store trials (not read by this audit) | the owner checks whether a stack still uses the credentials, then deletes |

`dist/` (section 3.6): `release-v0.6.0/`, `release-v0.7.0-r4/`; the bundles are on the GitHub releases.

Inside `plan_hub/tools/`: three `.bak-20261205` copies are stale (git-less backups of scripts that sit beside them); the lane and cleanup tools there (`lane_worktree.sh`, `op_cleanup.sh`, `wave_check.sh`, `cargo_cache_gc.sh`) are reusable tooling in an untracked folder, which the owner's file rules send to the repository (`scripts/dev/`) or the shared tools repository. Not a lane of this plan: the coordinator owns those tools.
