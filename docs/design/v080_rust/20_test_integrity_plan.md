# Plan 20: test integrity (v0.8 finish)

Status: **built. Built: the test-integrity lanes and the plan 24 test cleanup (Q2a to Q2d), merged. Open: none of its own; the full round runs as step R of plan 21.** Built: the test-integrity lanes, merged. Open: the full round (plan 21 C8), and 121 `tests/db` files still on local plan helpers (plan 24, lanes Q2a to Q2d).

Owner, 13 Dec 2026: this repository does GPU processing, so the GPU tests are critical, and the CPU and every
other test too. No failed, missing, skipped or not-properly-run test anywhere. Fix properly, no shortcuts, and
the gates must stop it coming back.

Planning only. Nothing here was run or changed by the planner. A fresh coordinator executes it top to bottom.
Tree: `int/v080` at `b779e504bf` (integration worktree `.claude/worktrees/int-v080`; the Rust workspace there is
`engine/`), plus the uncommitted state of the running lanes read on 13 Dec. This file belongs on `int/v080` beside
plans 11 to 19 (it was written in the main checkout because the brief named that path; copy it into the
integration branch with the first lane merge). Revision 2: the independent review
(`.claude/work/test_integrity_audit/plan_review.md`, 12 BLOCKING, 14 SHOULD-FIX) is applied; section 7 maps each
review item to its resolution.

App premise (for every lane brief): an existing detector finds the objects; the person labels them in their own
classes, cluster by cluster, and trains a model; the photo library is the personal side. 0.8.0 scope is frozen:
this plan adds no feature; it repairs tests, runners and gates.

Inputs (private work folder, untracked): the four audits `.claude/work/test_integrity_audit/{python,rust,clients,gates}.md`,
the review `plan_review.md` beside them, the round evidence `.claude/work/round_2026-12-13b/` (`RESULTS.md`, `REDS.md`,
`G1/`, `partB_early/REDS.md`), the runbook `.claude/work/v080_test_round_runbook_2026-12-12.md` (replaced by section 5),
the tracker `.claude/work/v080_finish_plan_2026-12-10.md`. Related plan: `docs/design/v080_rust/11_build_test_once_plan.md`
(build once, test once; this plan keeps its rules).

## 0. What went wrong, in one paragraph

Three test rounds reported green while large parts of the suite never ran or passed without running: about 167
GPU device tests returned at once because the switch `CUDAKIT_REQUIRE_GPU` was never set; 22 device-named Rust
tests pass in every plain `cargo test`; the real-weights parity writers of every native model are skipped by name
and their judge (`scripts/native_parity/real_compare.py`) has no runner; whole tiers (Python `gpu` 92,
`differential` 23, `live` 233, `native` 117, Rust `--features db` 20, the C++ video engine's 127 ctest cases, e2e
audit 262, e2e live 157, stubbed e2e 2,250, Android `:core` 8, Android screenshots about 70) had no runner or were
left out of every round; 248 Python skips per round were never judged against the written skip list, though
`scripts/dev/gate_verdict.py` exists to do exactly that; three iOS UI test groups return early unless an
environment variable is set; CI never runs on `int/*`. The cure is structural: one list of tiers that every
runner reads, one skip policy enforced at run time, static guards against tests that cannot fail, and one round
script that runs every tier once and fails on anything not run.

## 1. Decisions taken in this plan (so no lane decides them alone)

1. **Skips.** The only legitimate skip is one whose test passes in another tier of the same round
   (`covered-by:<tier>` in `scripts/dev/gate_skips.txt`). Everything else is fixed, or deselected by a tier marker
   and run by that tier. Strict mode `OP_GATE_STRICT=1` (renamed from `OP_E2E_GATE`, no alias) turns an unlisted
   skip into a failure in every pytest tier.
2. **Rust ignores.** `#[ignore]` exists only in card device files (the GPU lane's rule 3) and on real-weights
   writers; every other ignored test becomes a plain test or moves behind a tier feature (`db`, `host-data`,
   `s3-tests`, `stack-tests`).
3. **Inputs.** One input helper: `gpu_parity::inputs` (CUDA-free: `half`, `serde`, `thiserror`, `toml`). Server
   crates (`op_*`) may take `gpu_parity` as a **dev-dependency for inputs only**; this reverses the GPU lane's
   "server crates may not depend on `gpu_parity`" on purpose (a second helper would duplicate it). The dev edges
   go into `CRATE_DEPENDENCIES` (`scripts/codegen/check_layering.py`) in the commit that first uses them; the G3
   widening removes the `op_*` exclusion from `scripts/codegen/check_device_tests.py` and rewrites its docstring rule.
4. **One inputs file.** `scripts/test/test_inputs.env.example` (committed) and `scripts/test/test_inputs.env`
   (git-ignored, the host's real paths). The GPU lane names it so now (addendum), nothing is renamed later.
5. **One orchestrator.** `scripts/test/round.sh` replaces `scripts/dev/gate.sh`; `make gate` becomes
   `round.sh --only <quick tiers>`; `gate.sh` and `tests/dev/test_gate_script.py` are deleted with it.
6. **One tiers loader.** `scripts/test/tiers.py` (stdlib `tomllib`) is the only reader of `scripts/test/tiers.toml`;
   `gate_verdict.py`, `check_tier_matrix.py` and `round.sh` (through `python3 scripts/test/tiers.py ...`) use it.
   It also resolves `select = "pyproject"` to the addopts `-m` expression (what `gate.sh` `marker_expr` did).
7. **Rust runner.** Every Rust tier runs through `cargo-nextest` (installed on the host, 0.9.152) with a profile in
   `engine/.config/nextest.toml` (the GPU lane creates the file with profile `gpu-device`). Every profile sets
   `report-skipped = "all"` in its `[profile.<name>.junit]` table (nexte.st "JUnit support": the default `"none"`
   leaves ignored tests out) and, for card and database profiles, `test-threads = 1`. Doctests run once as
   `cargo test --doc` (nextest does not run doctests). The verdict compares `cargo nextest list` ids with junit ids.
8. **Builds once.** GPU tier: `cargo nextest archive --release --workspace --features <every feature the device
   runner uses>` once in phase 0, then each package runs from the archive (`cargo nextest run --archive-file ...
   -E 'package(<p>)'`) with its own input block. Host tiers: one archive per feature set (default, `db`,
   `host-data`, `s3-tests`, `stack-tests`). Rounds call cargo directly with `CARGO_TARGET_DIR`; the GPU runner
   honours an exported `CARGO_TARGET_DIR` before asking `scripts/dev/native_cargo.sh` (addendum).
9. **Video engine.** Its ctest tier is round-only: `ci = "none: DeepStream base licence; tests/compose/test_image_policy.py
   forbids any workflow naming the video engine"`. No CI job is added.
10. **Chapter-gate modes.** `GUARD_FINAL` is dropped (the test always runs; chapter 1 is long closed).
    `OP_CH2_SEED_PROJECT` (set by `scripts/validation/ch2_gate.sh`, read by `tests/fixtures/postgres.py:676`) stays:
    the scale gate becomes tier `db-scale` in pass 3; the two tests that do not apply at scale carry marker
    `not_at_scale` instead of a `skipif`.
11. **Trainer smoke.** `tests/curation/test_trainer_smoke.py` is CPU only (its docstring: synthetic four-image
    set, one epoch, no GPU, no download, tens of seconds): the opt-in goes and it runs in the offline tier.
12. **Timing prints are benches.** A `#[test]` that only prints times moves to `benches/` (`harness = false`).
    A real-weights writer stays a `#[test]`, `#[ignore = "writer: judged by scripts/native_parity/real_compare.py
    (tier native-parity-real)"]`, and is run by that tier with its judge.

## 2. Finding table

Columns: **id** (source audit/review ids in brackets), **class** (A passes without exercising, B never run, C skip,
D dead/stale, E flaky/order/waste, O owed row, R round red, X gate gap), **where**, **lane** (existing lane or a new
`v8-ti-*` lane of section 4), **fix**, **proof** (command and pass bar; "red then green" means the lane records the
failing run before the fix). Pass 3 is section 5. "Strict" means a run with `OP_GATE_STRICT=1`.

### 2.1 Python suite (`tests/`)

| id | class | where | lane | fix | proof |
|---|---|---|---|---|---|
| P-A1 [py A1] | A | `tests/curation/test_item_geometry.py:190` `test_a_failed_erase_leaves_the_edit_standing` | v8-ti-py | assert the stored edit and the derived state after the failed erase | red then green: a scratch `_forget_old_crop` that drops the edit fails the test |
| P-A2 [py A2] | A | `tests/test_scale_run.py:106` | v8-ti-py | `assert '\| lbl \|' in md` | red then green with planted markdown without the table |
| P-A3 [py A3] | A | `tests/schemas/test_wire_examples.py:99-101` | v8-ti-py | split: `test_example_validates` over 733 cases; `test_example_is_complete` parametrized only over the 485 models with `json_schema_serialization_defaults_required`; no early return | `--collect-only` counts 733 + 485; planted missing field: completeness test red |
| P-A4 [py A4] | A | `tests/test_processing_choice.py:139-141`, `:427-429` | v8-ti-py | build the parameters with the `None` combinations left out at collection | collected ids drop by 2; G2 finds no return-before-assert |
| P-A5 [py A5, rev 13] | C | `tests/backup/test_restore_swap.py:277-335` (12 skipped crash points; the ceiling is already asserted by `test_the_whole_run_count_covers_every_crash_point`, line 334) | v8-ti-py | derive `CRASH_POINTS` from a dry run of `swap.run` at collection (count its statements once), so no crash point exceeds the run and none is skipped; keep the existing ceiling test as `assert whole_run_count == len(CRASH_POINTS)` | 12 skips -> 0; adding a statement to `swap.run` in scratch adds one crash point (collect count +1) |
| P-A6 [py A6] | A | 6 "does not raise" tests (`tests/core/test_startup_requires_dependencies.py:128`, `tests/config/test_retired_env.py:39`, `tests/periodic/test_dead_process_metrics.py:43`, `tests/test_app_plan_helpers.py:29`, `tests/domain/test_suppression.py:38`, `tests/tasks/test_job_task_wrapper.py:139`) | v8-ti-py | pragma `# smoke: <the claim>` on the `def` line (G2 accepts it) | G2 green with the pragma, red on a planted copy without |
| P-B1 [py B1, gates B1] | B | `tests/gpu/` (92, marker `gpu`) | v8-ti-round | tier `py-gpu`: `pytest tests/gpu -m gpu` against the real-engine harness on GPU 1 (`OP_TEST_FRAME_ENGINE_GRPC`, `OP_TEST_MODEL_GRPC`); `ci = "none: needs a card"` | pass 3 junit 92 passed |
| P-B2 [py B2, gates B2] | B | `tests/differential/test_stacks.py` (23) | v8-ti-py (split), v8-ti-round (tier) | `test_every_operation_has_cases` and the read-only stackless test move to a new unmarked `tests/differential/test_operation_cases.py`; the sweep runs in pass 3 with the v0.7.0 install as reference and the fresh 0.8.0 install as candidate (`OP_DIFF_REFERENCE_URL`, `OP_DIFF_CANDIDATE_URL`); a family of `families.toml` that names only retired routes is deleted with a ledger row | offline collects the 2 moved tests; pass 3 `py-differential` 21 passed |
| P-B3 [py B3, gates B3, rev 5a/5b] | B | `tests/backup/test_backup_cli_live.py` (3), `tests/backup/test_restore_live.py` (3) | v8-ti-skipgate (owns the live tier files) | `git mv` to flat `tests/live/test_live_backup_cli.py` and `tests/live/test_live_restore.py` (the conftest adds `live_serial` only to files directly in `tests/live/`, `conftest.py:417`, and `tests/test_live_classification.py:19` globs only there); both into `STACK_ACTING` of `tests/live/_classes.py` (the restore swaps the stack's database); `OP_BACKUP_LIVE_PROJECT` replaced by the live seed's project. `./openprocessor backup now` with `COMPOSE_PROJECT_NAME` drives the product compose files, never run against the harness: the lane reads how the CLI finds its compose files and points it at `docker/test/compose.yml` (which has a `backup-worker`, line 698) if the CLI accepts a file list; otherwise the row is **known-unproven**, first run in pass 3, a red goes to the pass-3 fix lane | `pytest tests/live --collect-only -m 'live and live_serial'` lists the 6; `tests/test_live_classification.py` green |
| P-B3b [ledger c11-cli:16, rev 14] | B | the restore owner assertion "owed to the wave fix lane" (`tests/parity/ledger/c11-cli.tsv:16`) | v8-ti-skipgate (test), v8-ti-ledger (row) | `test_live_restore.py` gains the assertion that every vector and text table is owned by its owner after a restore; after skipgate merges, v8-ti-ledger rewrites row 16 to `python: tests/live/test_live_restore.py::<name>` (one row, no duplicate) | pass 3 `py-live`; `check_parity_ledger.py --ledger-only` rc 0 |
| P-B4 [py B4] | B | `tests/codegen/test_cargo_affected.py::test_the_real_workspace_graph_has_no_unknown_member_edges` (marker `native`) | v8-ti-ci (CI), v8-ti-round | every native runner becomes `pytest -m native tests/` (path-wide) | `pytest -m native tests/ --collect-only` = 117 |
| P-B5 [py B5, gates B8, rev 11] | B, C | about 60 export skips: whole modules `tests/export/test_{pe_converter,pe_variants,mobileclip_converter,trt_mobileclip_export}.py`; single real rows `test_faces_converter.py:465,478`, `test_ppocr_converter.py:299,312`, `test_plate_reader_converter.py:243`, `test_face_landmarker.py:280` | v8-ti-export | marker `export`: module `pytestmark` only for the four modules that need the external packages throughout; **per test** (or per real parametrized row) for the single real rows, so the offline unit tests of those modules stay offline; tier `py-export` runs `pytest -m export tests/export -rs` inside the built `export` image (pins `perception_models` and `mobileclip`, `Dockerfile:213-225`; installs `requirements-export.txt` incl. `onnxscript`), repo mounted read-only, real weights from the inputs file | offline test count of `tests/export` unchanged; the real rows move from skipped to deselected; pass 3 `py-export` about 60 passed incl. the "planted wrong tensor fails the numeric check" tests |
| P-B6 [py B6] | B | `tests/docker/test_render_image_licence.py` (4), `tests/trainer/test_trainer_import_minimal.py` (2), `tests/test_dockerfile_hygiene.py::test_psycopg_c_is_the_loaded_implementation_where_it_is_installed` (1); stale reasons naming a missing `ch4_gate.md` | v8-ti-export (markers), v8-ti-skipgate (list lines) | marker `image` per test; tier `py-image` after pass 3 phase 0 with `OP_LIBRARY_RENDER_IMAGE`, `OP_API_IMAGE`, `OP_TRAINER_IMAGE` set to the round tags; the 5 list lines go | pass 3 `py-image` 7 passed; `rg ch4_gate scripts tests` empty |
| P-B7 [py B7] | B | `-m families` (3) | v8-ti-round | tier `py-families` (network) beside the CI `families` job | pass 3 3 passed |
| P-B8 [py B8, gates B3/B4] | B | native and live not run in round 2 | v8-ti-round | tiers `py-native`, `py-live*` | pass 3 junit |
| P-B9 [py note, gates B10] | B | `tests/test_full_system.py`, `tests/validate_visual_results.py` (`collect_ignore`d scripts) | v8-ti-py (files), v8-ti-skipgate (the two `collect_ignore` lines of `tests/conftest.py`), v8-ti-ci (CLAUDE.md) | a check already proved by `tests/gpu`/`tests/live` is deleted with a ledger row; one that is not is ported into `tests/gpu`; the renderer moves to `scripts/validation/` as a tool | `collect_ignore` names neither; ledger rc 0 |
| P-B10 [rev 10] | C | `tests/curation/test_trainer_smoke.py:34` (`OP_TRAINER_SMOKE` opt-in; CPU only) | v8-ti-py | remove the module `skipif`; runs in the offline tier (ultralytics and torch are in `requirements-test.txt`); `OP_TRAINER_SMOKE_ARCH` stays as a knob with its default | strict offline: passed; its gate_skips line goes |
| P-B11 [rev 10] | C | `tests/test_ingest_byte_readers.py:164` `GUARD_FINAL` | v8-ti-py | remove the `skipif`; any `temporary:` entry still in `BYTE_READER_MODULES`/`PICTURE_LIBRARY_MODULES` is closed (`deleted_by:<lane>` or a closed reason) in the same commit | test passes in the offline tier; gate_skips line goes |
| P-C1 [py C fold] | C | `tests/domain/test_fold_properties.py` (4 in-body skips, 126 ids) | v8-ti-py | draw the seeded histories at collection and keep only those that meet the precondition; assert at collection the stated run counts (350/345/98) | 0 skips; a planted generator that never pins fails collection |
| P-C2 [py C yolo] | C | `tests/export/test_yolo_converter.py` (7 sites, 30 ids) | v8-ti-py | filter the cross product to the tensors each architecture/head has | 0 skips; ids drop by 30 |
| P-C3 [py C research] | C | `tests/research_scripts/` importorskip of `leidenalg`, `igraph`, `finch`, `chinese_whispers`, `faiss.contrib.e_means` (11 ids) | v8-ti-export (pins), v8-ti-py (tests) | pin the four libraries in `requirements-test.txt` (test-only; licences into `ATTRIBUTION.md` if its check asks); `faiss.contrib.e_means` checked against the pinned `faiss-cpu`: absent -> the arm cannot run, arm and test deleted with a ledger row; a parked research script is deleted with its test instead of pinning | 0 skips; `.venv/bin/python -c 'import leidenalg, igraph'` |
| P-C4 [py C packer] | C | `tests/deploy/test_listings.py:39` | owner (host), v8-ti-ci (CI) | host: packer from HashiCorp's apt repository (section 6); CI: `hashicorp/setup-packer` in the `pytest` job | strict offline on the host: passed |
| P-C5 [py C set V, rev 5c] | C | `tests/library/test_video_captions.py:460` (needs the video set) | v8-ti-export | marker `host_data` (data only the round host has, deselected elsewhere), tier `py-host-data`; input `artifacts_local/datasets/video_set_v` in the inputs file | pass 3 passed |
| P-C6 [py C tool skips] | C | about 90 skip sites on ffmpeg, ffprobe, exiftool, docker, compose plugin, helm, setpriv, cargo, locust, onnx, lingua, dateparser, torch, ultralytics | v8-ti-ci | CI `pytest` job installs ffmpeg (apt), `azure/setup-helm`, packer; strict makes any such skip red | first CI run on `int/v080`: 0 skipped in every shard |
| P-C7 [py C seed project, rev 23] | C | `tests/db/test_training_set_export_plans.py:201`, `tests/db/test_state_plans.py:212` (`skipif(bool(SEED_PROJECT))`) | v8-ti-export (marker + `scripts/validation/ch2_gate.sh` plans selection) | marker `not_at_scale` on the two tests; `ch2_gate.sh --only plans` selects `-m 'db and not not_at_scale'`; tier `db-scale` runs the ch2 gate (seed 1,000,000 photos, rebuild, load, plans, schema) in pass 3 | pass 3 `db-scale` all five parts exit 0; the T5 tier still runs both tests |
| P-C8 [py C live, rev 12] | C | `tests/live/test_live_direct_upload.py:90,118` (`OP_UPLOAD_DIRECT` off), `tests/live/conftest.py:413-420` (skip mark on `NEEDS_S3_OVERLAY` modules), 6 `skip_unless_seeded` | v8-ti-skipgate | the conftest adds markers `live_s3` (the `NEEDS_S3_OVERLAY` modules) and `live_direct` (direct upload) instead of a skip, registered by `config.addinivalue_line('markers', ...)` in `tests/live/conftest.py`; the direct test's in-body skip becomes an assertion (its tier guarantees the setting); tiers `py-live` (`live and not live_s3 and not live_direct`, parallel part then `live_serial` part), `py-live-s3` (`live_s3 or live_direct` on one stack with `compose.s3.yml` + `compose.store-s3.yml` and `OP_UPLOAD_DIRECT=true`); 2 stack-ups, or 3 if the lane shows an S3 module behaves differently with direct upload on (then `live_direct` gets its own stack) | strict pass 3: 0 skipped; G6 `--ids`: no live id in two tiers |
| P-C9 [py golden regen] | C | `REGENERATE`, `OP_REGEN_*` switches | v8-ti-skipgate | strict mode errors the session when a regeneration switch is set | planted `REGENERATE=1`: session error |
| P-D1 [py D1] | D | `tests/test_scale_run.py:92` copy of `tests/bench/test_footprint_sample.py:108` | v8-ti-py | delete the copy; ledger row `python:` to the original | ledger rc 0 |
| P-D2 [py D2, rust B6] | D | `tests/parity/ledger/c1-d9.tsv:3,4,5,23,24,25,32` name an ignored Rust test | v8-ti-rust (un-ignore), v8-ti-guards (G11) | `exiftool_real::the_real_exiftool_returns_the_recorded_rows_of_the_committed_images` loses `#[ignore]`; G11 rejects such targets | planted ledger row to an ignored test: G11 red |
| P-D3 [py D3] | D | 21 AST-identical groups | none | copy-paste families over different constants, not duplicate claims | none |
| P-E1 [py E1] | E | `tests/test_atomic_write_concurrent.py` (`queue.get(timeout=120)`) | v8-ti-py | wait on each child's exit (`join` with a deadline tied to the process, `exitcode == 0`), results read after join | red then green with a child patched to sleep 130 s |
| P-E2 = R3 | E | installer tests hang | v8-test-speed | owned | owned |
| P-E3 [py E3] | E | `tests/db/test_pool_timeout_maps_503.py:50`, `tests/events/test_listener_fanout.py:72`, `tests/events/test_sse_resume.py:109`, `tests/library/test_source_scan.py:685`, `tests/jobs/test_progress_throttle.py:94` | v8-ti-py | wait for the named state, bounded (`pg_locks` poll, `listener.pubsub_connected`, the committed cursor) | each red then green with a planted 2 s delay; DB files on the seed server `-n 2` |
| P-ZS [py zero-match] | A | about 60 repo-tree scan tests never checked for scanning zero files | v8-ti-py (run + fix), v8-ti-guards (G2c) | run the audit's plugin (`.claude/tmp/ti_py/plug/zeroscan.py`, with its path filter fixed so `.claude/` is not excluded) over the scan tests; fix every zero-match scan; `tests/_scan.py::scanned(root, pattern)` raises on an empty result | plugin output: 0 zero-match scans |
| P-X1 [py tiers] | X | `ci.yml:81,124`, `Makefile:306` carry their own `-m` expression | v8-ti-ci | every runner takes the expression from `scripts/test/tiers.py` (`select = "pyproject"`) | G6 `--ids` partition |

### 2.2 Rust workspace (`engine/`) and the C++ video engine

| id | class | where | lane | fix | proof |
|---|---|---|---|---|---|
| R-A1 [rust A1, rev 1] | A | `engine/crates/yolors/tests/real_model_host.rs:37-45` (a real-weights writer) | v8-r2-fix-gpu (helper, ignore), v8-ti-parity (run + judge) | fails on a missing input (fix-gpu diff); run by tier `native-parity-real` with its judge | pass 3 `native-parity-real` row for yolors host |
| R-A2 [rust A2] | A | 22 device-named tests in the default `cargo test` | v8-r2-fix-gpu | owned (rule 3 of `check_device_tests.py`) | `cargo nextest list` default shows none of them |
| R-A3 [rust A3] | A | G1 without `CUDAKIT_REQUIRE_GPU=1`; `G1/RESULTS.md` PASS rows G1.1/G1.3/G1.5/G1.6 not evidence | v8-r2-fix-gpu | owned (`gpu_device_tests.sh` sets the switch; `require_gpu_switch` panics without it) | pass 3 `rust-gpu-device`: every device test duration > 0, 0 "skipping" lines |
| R-A4 [rust A4, rev 1] | A | `frame_engine/tests/ocr_accuracy_device.rs:309-313` (writer `the_ocr_network_runs_a_prepared_set`), `rust_rows_fp16_device.rs:189-193` | v8-r2-fix-gpu (helper), v8-ti-parity (writer run + judge) | the FP16 row asserts in `rust-gpu-device`; the OCR set writer is judged in `native-parity-real` | pass 3 both tiers |
| R-A5a [rust A5, D1] | A, D | `gpu_video/tests/set_v_demux.rs:50` asserts only non-empty | v8-r2-fix-gpu | owned (its diff): the `other` bucket must be empty, each refusal a known reason | planted unknown refusal: red |
| R-A5b [rust A5] | A | `op_phone_core/tests/browse.rs:567` timing, `frame_engine/src/models/rows.rs:838` timing | v8-ti-rust | timing to `benches/` (`harness = false`); the same-face-count correctness part stays a test | `cargo nextest list --run-ignored all` no longer names them; `cargo bench --no-run` builds |
| R-D2 [rust D2] | D | `set_v_demux.rs:97-121` `clock_dump` prints only | v8-r2-fix-gpu if in its diff, else v8-ti-parity | becomes an example feeding `scripts/research/video/clock_parity.py` | in no test list |
| R-P1 [rev 1] | B | 9 real-weights writers skipped by name in `gpu_device_tests.sh` `HARNESSES` (`a_real_model_on_the_card_writes_its_rows`, `a_real_model_on_the_host_writes_its_rows`, `a_real_pe_model_on_the_card_writes_its_embeddings`, `a_real_plate_reader_on_the_card_writes_its_logits`, `a_real_clip_tower_on_the_card_writes_its_embeddings`, `a_real_ocr_model_on_the_card_writes_its_outputs`, `a_real_face_model_on_the_card_writes_its_outputs`, `the_fp16_networks_answer_the_check_set_beside_the_fp32_ones`, `the_ocr_network_runs_a_prepared_set`); judges `scripts/native_parity/real_oracle.py` + `real_compare.py` (rung 3) in no tier | v8-ti-parity | tier `native-parity-real`: `scripts/native_parity/run_real.py` reads a committed table `scripts/native_parity/real_models.toml` (per model: writer test id and package, input block, `real_oracle.py` arguments, `real_compare.py` arguments), runs the writers from the GPU archive (the runner's `--harnesses-only` selection: the list is a second selection, not an exclusion), then oracle and compare per model, and writes one junit testcase per model from the compare exit code (1 = bar failed, 2 = unusable input, both red) | planted wrong weight (one tensor scaled in a scratch copy of the model folder): `real_compare.py` exits 1, the junit case fails; pass 3 one passing case per model (YOLO detect/segment/pose, faces, OCR det/rec, PE, MobileCLIP, plate reader) |
| R-P2 [rev 1] | A | 7 timing prints in `HARNESSES` (`timing_table`, `what_a_new_shape_costs`, `the_device_time_of_the_ocr_networks_at_fp32_and_fp16`, `a_real_face_model_is_timed_per_session_variant`, `the_dense_conv_time_on_the_layers_of_the_networks`, `the_track_kernels_time_on_the_shipped_shapes`, `the_device_backend_call_time`) | v8-ti-parity | move to `benches/` of their crates (decision 12); they run in the benchmark step after pass 3, not as tests | `cargo nextest list --run-ignored all` does not name them; G3 rule 4 green |
| R-B1 [rust B1, gates B6] | B | `--features db`: `op_jobs/src/db_tier.rs` (9), `db_proofs.rs` (7), `op_db/tests/tls_handshake/database.rs` (1), `op_db/src/testing.rs` (3) | v8-ti-ci (CI job `rust-db`), v8-ti-round (tier, profile `db`) | `cargo nextest run -p op_db -p op_jobs --features db --profile db` (Docker; `test-threads = 1`) | pass 3 20 passed; CI `rust-db` green |
| R-B2 [rust B2, gates B7, rev 7] | B | `engine/video_engine/tests/*_test.cpp` (127 `TEST`, 16 files) | v8-ti-round (Dockerfile `test` stage, README) | `ctest --test-dir /build --output-on-failure --output-junit /results/ctest.xml` in the `test` stage plus a `FROM scratch AS test-results` stage copying `/results`; pass 3 builds it with `docker build --target test-results --output type=local,dest=<out>/video-engine-ctest` (its own build: `build_and_publish.sh` has no video engine); `ci = "none: ..."` (decision 9); `docker/video-engine/README.md` documents the command | pass 3 junit 127 passed; `tests/compose/test_image_policy.py` stays green (no workflow or publishing script names the engine) |
| R-B3 [rust B3, gates B5] | B | 21 CPU `#[ignore]` tests in `op_media/tests/{export,location,motion_clip,sidecar,tracks,exiftool}_real.rs` | v8-ti-rust (part 1: tests that need only committed files + exiftool + setpriv; part 2: tests that need an outside file) | part 1 drops `#[ignore]`; part 2 reads inputs through `gpu_parity::inputs` behind feature `host-data` | default `cargo nextest list` includes the part-1 tests; CI `native` green |
| R-B4a [rust B4] | B | `frame_engine` `golden_colour` (`OP_TEST_ICC_CORPUS`), `linear_host`/`golden_linear_renditions` (`OP_LINEAR_PHOTO_REFS`), `host_jpeg_extraneous` (`OP_TEST_SAMSUNG_PREVIEW`), `gpu_video` set V (`OP_VIDEO_SET_V`, `OP_VIDEO_CLOCK_LIST`) | v8-r2-fix-gpu (tests), inputs agent (data) | owned; data under `.claude/tmp/g1-inputs/` (8.7 GB) moves to `artifacts_local/test_inputs/` (step 0 of section 4.4) | pass 3, 0 "missing input" |
| R-B4b [rust B4, gates O4, rev 6] | B | `op_api` `photo_raw_preview` (`OP_RAW_PREVIEW_SAMPLE`), `op_media` `exiftool_real` x2 (`OP_MEDIA_LIST`, `OP_MEDIA_RAW_SAMPLE`), `op_storage/tests/store/s3_tests.rs` x5 (`OP_TEST_S3_BUCKET`), `op_engine_client` `native_engine_answers_equal_the_python_clients` (`OP_R1E_URL`) | v8-ti-rust part 2 (after fix-gpu merges: the helper is untracked there today) | decision 3 (dev-dependency + layering edges in the same commit); RAW/list -> feature `host-data`; S3 -> feature `s3-tests` against the `py-live-s3` stack and a CI job with the same S3 image as a service; `native_engine`: read what "R1E" compares; if it is a retired research arm, delete with a ledger row, else feature `stack-tests` against the pass-3 real-engine harness | pass 3 `rust-host-data`, `rust-s3`, `rust-stack` junit |
| R-B5 [rust B5, gates B9] | B | 9 GPU `#[ignore]` outside features + 35 behind `gpu-tests`; 24 `[[test]]` with `required-features = ["kernels"]` | v8-r2-fix-gpu | owned (the runner builds every feature-gated target and runs all ignored device tests) | pass 3 `rust-gpu-device` |
| R-C1 [rust C1] | C | 82 `#[ignore]` | v8-r2-fix-gpu (card files), v8-ti-rust (rest), v8-ti-parity (writers) | decision 2 | G7 counts 0 ignores outside card device files and writers |
| R-C2 [rust C2] | C | 65 `eprintln!("skipping")` early returns in 39 files | v8-r2-fix-gpu (card crates), v8-ti-rust (`op_*`, `analyser`, `op_phone_core`) | none returns early; inputs through the helper | G3 (all crates) green; planted early return red |
| R-C3 [rust C3] | C | `should_panic` 1; `cfg(not(feature = "kernels-sm75"))` 2 in `gpu_nn/tests/net_cuda_lower.rs:303,321` | none | the default tier runs the two cfg tests; G6 records it | none |
| R-E1 [rust E1] | E | `op_engine_client/tests/engine/stub_engine.rs:372-383` (100 ms sleep) | v8-ti-rust part 1 | the stub signals when the held call owns its permit (awaited, bounded) | red then green with a planted 300 ms delay before the hold |
| R-X1 [gates history] | C | 15 bare `#[ignore]` | v8-r2-fix-gpu (card files), v8-ti-rust (rest) | every remaining one carries `= "<reason>"`; G3 rule 5 refuses a bare one | G3 planted bare ignore red |
| R-X2 [rust wiring] | B | `required-features` targets silently unbuilt by `cargo test --workspace` | v8-ti-guards | G6 maps each such target and each `#[cfg(feature)]` test to a tier that enables the feature | planted `[[test]] required-features = ["new"]`: G6 red |
| R-X3 [rust C1 large_photo] | C | `frame_engine/tests/large_photo.rs` ignored for memory (1.5 GB, 7 s) | v8-ti-rust part 2 | plain test (host 503 GB, CI runners 16 GB) | default list includes it; CI `native` green |
| R-X4 [rev 9, 18] | X | Rust results need per-test junit with ignored tests visible; GPU builds once | v8-r2-fix-gpu (addendum), v8-ti-round (other profiles) | decisions 7 and 8; proof run of one card crate both ways (`cargo test -- --test-threads=1` and nextest `gpu-device`) shows the same pass set before the switch is trusted (nextest runs each test in its own process, so `OnceLock` rigs in `frame_engine/tests/device_rig` and `gpu_nn` capture tests start fresh per test) | the GPU lane report holds the two-way run; `load.tsv` of pass 3 shows one GPU archive build |

### 2.3 Clients: frontend, e2e, iOS, Android

| id | class | where | lane | fix | proof |
|---|---|---|---|---|---|
| C-A1 [cl A1] | A | `phone/ios/CropwrightUITests/Browse/OfflineReopenTests.swift:10` | v8-ti-phone | remove the guard; runs in every ordinary UI run (stub scenarios `full` then `offline`); `phone/ios/scripts/gate_offline.sh` then duplicates it and is deleted | `test.sh` summary names the test with a duration > 0; planted broken offline cache read: red |
| C-A2 [cl A2] | A | `Browse/BrowseScreenshotTests.swift:74` (`OP_SHOT_DIR`) | v8-ti-phone | `test.sh --screens-only` exports `TEST_RUNNER_OP_SHOT_DIR` as `screens.sh` does; the test `XCTFail`s when unset | screens run writes the PNGs; unset: red |
| C-A3 [cl A3] | A | `HDR/HdrScreenshotTests.swift:15` | v8-ti-phone | as C-A2 | as C-A2 |
| C-A4 [cl A4] | A | 5 `*ScreenshotTests` classes with 0 asserts | v8-ti-phone | `XCTAssertTrue(anchor.waitForExistence(...), "<state>")` per state; images compared (C-V2) | planted wrong state: red |
| C-A5 [cl A5] | A | `frontend/src/lib/table/tableController.test.ts:196` | v8-ti-web | `expect(existsSync(f)).toBe(true)` | renamed listed file in scratch: red |
| C-A6 [cl A6] | A | 9 tree-scan vitest files without a "scanned > 0" guard | v8-ti-web | one walker `frontend/src/lib/test/sourceFiles.ts` that throws on 0 files, used by the 9 and the 2 guarded scans | walker unit test on an empty dir throws |
| C-B1 [cl B1, rev 25] | B | `frontend/e2e/audit/` (262; the audit ran 126) | v8-ti-web (runner), v8-ti-ci (CI) | first run all 262 once in stubbed mode (one Playwright run allowed) and list any that need a live URL; those move as new files under `frontend/e2e/live/` (no existing live file changes, so this does not touch skipgate's files); then `run-e2e.mjs` takes several targets (`const targets = argv.length ? argv : ['e2e/stubbed', 'e2e/audit']`) | the 262-run log in the lane report; pass 3 junit for both dirs |
| C-B2 [cl B2] | B | `frontend/e2e/live/` (157) | v8-ti-round | tiers `fe-live` (default), `fe-live-writes` (`-m writes`), `fe-passkeys` (`scripts/bench/accounts_eval.py --row passkeys`), `fe-ui-acceptance` (section 5) against the pass-3 install; strict | pass 3 157 passed, 0 skipped |
| C-B3 [cl B3] | B | stubbed e2e (2,250) in no round | v8-ti-round | tier `fe-e2e` | pass 3 junit |
| C-B4 [cl B4, C8] | B, C | Android `:core` tests (`CoreHostTest.kt` 4, `CoreOnDeviceTest.kt` 4); `assumeTrue` at `CoreHostTest.kt:24` | v8-ti-phone | `phone/android/scripts/test.sh` builds the host core, runs `:core:testDebugUnitTest`, and `:core` instrumented in `--device`; `assumeTrue` becomes a failing `check(...)` with the build hint | summary counts include 8 core tests; host `.so` removed: red, not skipped |
| C-B5 [cl B5, D3, rev 8] | B, D | Android screenshot suite (about 70 `@PreviewTest`, 0 references); AGP 9.5.3 with `screenshotTests.create("screenshotTest")` (`app/build.gradle.kts:81`), engine `0.0.1-alpha16` | v8-ti-phone | test-suite tasks per developer.android.com "Compose Preview Screenshot Testing with test suites": `update{Suite}{Target}{Variant}TestSuite` writes references, `test{Suite}{Target}{Variant}TestSuite` compares; the repo already calls `:app:updateDebugScreenshotTestDefaultTestSuite` (`screens.sh:35`); the lane takes the exact names and the reference folder from `gradle :app:tasks --all` and the first update run (both recorded in the lane report), commits the references (`oxipng`, size budget), and `test.sh` runs the test task; the verdict reads `app/build/test-results/<taskName>/*.xml` | planted colour change in one preview: the test task fails |
| C-B6 [cl B6] | B | iOS unit, Android unit/instrumented: no result for the round commit | v8-ti-round | Mac track of pass 3 | pass 3 summaries |
| C-B7 [cl B7, gates B10] | B | `frontend/e2e/stubbed/library/perf_tile_size.py` | v8-ti-web | move to `scripts/bench/` | not under `frontend/e2e` |
| C-B8 [cl B8] | B | `npm run test:mutation` weekly on main | none | tiers.toml row `round = "none: a mutation score is a trend, not a pass/fail tier"`, `ci = "frontend-mutation.yml#mutation (weekly)"` | G6 accepts the row |
| C-C2 [cl C2] | C | `frontend/e2e/stubbed/library/test_video_on_map.py:478` codec check | none | true on the pinned Chromium; strict makes a future skip red | none |
| C-C4 [cl C4] | C | `frontend/e2e/live/test_passkeys_live.py:59` `_need()` | v8-ti-round | tier `fe-passkeys` | pass 3 4 passed |
| C-C5 [cl C5] | C | `frontend/e2e/live/test_ui_label_train.py:123` (`OP_UI_ACCEPTANCE_STAGE`) | v8-ti-round, coordinator | tier `fe-ui-acceptance`: prepare, a Haiku agent writes the verdicts (the agreed stand-in for the person), apply | 2 passed |
| C-C6 [cl C6] | C | 4 iOS simulator `XCTSkip`s (HDR 3, Live Text 1) | v8-ti-skipgate (list), v8-ti-phone (`lib.sh`) | the 4 names move from `lib.sh` `DEVICE_ONLY_SKIPS` into `gate_skips.txt` with `covered-by:ios-device`; `lib.sh` reads them through `python3 scripts/dev/gate_skips.py --names covered-by:ios-device` | verdict red when the device tier did not pass them |
| C-C7 [cl C7] | C | `phone/ios/CropwrightUITests/UITestSupport.swift:99` lax `XCTExpectFailure` | v8-ti-phone | root-cause the first-launch screenshot timeout (wait for idle after the first launch, or dismiss the system alert); delete the expected failure | 3 consecutive simulator runs, no timeout; G4 refuses a non-strict one |
| C-D1 [cl D1] | D | `frontend/e2e/audit/test_audit_checkpoint.py:85` (report gained `build`) | v8-ti-web | expectation includes `build` | red (seen by the audit) then green |
| C-D2 [cl D2] | D | `frontend/e2e/audit/test_live_mode.py:108`: `/s/[slug]` has no address in `frontend/e2e/fixtures/live_routes.py`; also `/projects/combine/[job_id]` (gate_skips line 1) | v8-ti-web | resolvers in `live_routes.py`: create a share in the live seed and address `/s/<slug>`; list a combine job (pass 3 runs `fe-live` after the acceptance run, whose combine phase makes one) | red then green; both gate_skips lines go |
| C-E1 [cl E1] | E | `frontend/e2e/audit/test_live_mode.py:563` (`372 >= 400` under load) | v8-ti-skipgate (owns the file) | compare with the quiet period measured in the same run | 3 runs beside a CPU load generator: green |
| C-E2 = R2 | E | `SpaceUITests.testEmptyAfterEverythingWasFreed` | v8-r2-fix-py | owned | owned |
| C-E3 [cl E3, rev 22] | E | `frontend/e2e/stubbed/library/test_zoom.py:89`, `frontend/e2e/stubbed/test_processing.py:187` | v8-ti-web | wait with `expect_handled`; absence checks stay | 20 runs in a bounded shell loop under load: green |
| C-E4 [cl E4] | E | 11 iOS UI sleeps, 8 unit `Task.sleep` | none | info; G4 flags a sleep followed directly by an assertion | none |
| C-E5 [cl E5] | E | vitest timers | none | no flake evidence | none |
| C-X1 [cl note] | X | CI `py_compile` misses `e2e/audit/`, `e2e/stubbed/library/` | v8-ti-ci | the step is dropped: ruff (pre-commit) already parses every `frontend/e2e/**/*.py`; one check, not two | CI green without it; ruff hook covers the paths |
| C-V1 [owner ask] | X | no web screenshot compared with a reference | v8-ti-web | visual tests in `frontend/e2e/stubbed/visual/` for the browser-look screens (Processing photo + video sections, SkipStages dialogs, Analyse-with, video send/labeling, accuracy badge 3 states, plate text, PeopleSettings/FacesOffState, ClusterScope, video detail refusal states, models page) at 1440x900 and 430 px, references committed; library chosen after reading its docs (`pytest-playwright-visual-snapshot`: masks, thresholds; or `pixelmatch` with Pillow); Playwright's `toHaveScreenshot` exists only in the Node runner (playwright.dev, "Visual comparisons") | planted CSS change: red |
| C-V2 [owner ask, rev 21] | X | no iOS screenshot compared with a reference | v8-ti-phone | `screens.sh` output compared with committed references for one pinned simulator model and runtime; comparer `scripts/dev/compare_screens.py` (same diff library as C-V1) runs on the Linux host on the PNGs `mac_build.sh` copies back from `OP_RESULTS_DIR` | planted colour change: red |
| C-V3 [rev 21] | X | iOS results reach the verdict only as a summary; `lib.sh:228` writes `<label>.tests.json` only on a simulator run with skips | v8-ti-phone (`test.sh`), v8-ti-skipgate (converter) | `test.sh` always writes `xcrun xcresulttool get test-results tests` JSON for every group into `OP_RESULTS_DIR` (simulator and device); `scripts/dev/junit_from_xcresult.py` converts the shape `lib.sh:skipped_tests` already parses (`testNodes`, `nodeType`, `result`) | converter test on a recorded JSON fixture; pass 3 junit for every iOS group |

### 2.4 Gates, pipeline and history

| id | class | where | lane | fix | proof |
|---|---|---|---|---|---|
| G-B11 [gates B11, rev 26] | X | workflows run only on PR and push to `main` | v8-ti-ci | add `'int/**'` to `push.branches` of `ci.yml`, `frontend.yml`, `phone-ios.yml`, `phone-android.yml`; `ci.yml` `pytest` and `native` already run on any push event; the path filters of the three client workflows stay (pass 3 runs every tier anyway) | after the owner allows the push (section 6): `gh run list --branch int/v080` shows each workflow whose paths changed |
| G-B12 [gates B12] | X | `docs-tests` selects tests by grepping doc words | none | low; the full `pytest` job runs on every code change | none |
| G-B13 [gates B13] | B | `acceptance_run.sh` optional phases; no `--strict` | v8-ti-ci (checklist), v8-ti-round | `--strict` in `docs/releases/RELEASE_CHECKLIST.md` and pass 3 | `tests/release/` test: an optional phase that fails makes `--strict` exit non-zero, zero without |
| G-B14 [gates B14] | B | rounds never ran `gate_verdict.py` | v8-ti-skipgate, v8-ti-round | gate G1; `round.sh` ends with the verdict | pass 3 verdict exit 0 |
| G-E1 [gates E1] | E | cargo hooks run in T2 and T4 | v8-ti-round | the round's pre-commit step skips hooks whose work a tier does (`SKIP` from `covers_hooks`) | `round.sh --dry-run` prints each command once |
| G-E2 [gates E2] | E | guard tests in T1, pre-push and CI | v8-ti-round | pre-push `standards-guard-tests` skipped in the round (the offline tier has them) | as G-E1 |
| G-E3 [gates E3] | E | T6 scripts are also hooks | v8-ti-round | T6 dropped; a script that is not a hook (check `check_release_ancestry.py`, `released_revisions.py --check`) becomes tier `release-checks` | as G-E1 |
| G-E4 [gates E4, rev 26] | E | `events_server` (58) run under xdist in `-m db` and again alone; CI `db` runs them under xdist | v8-ti-ci (Makefile, CI), v8-ti-round | `-m 'db and not events_server'` under xdist, then `-m events_server -p no:xdist` once (Makefile `test-db`, `ci.yml` `db` as a final step of shard 1 with `--cov` and artifact `coverage-shard-db-events`, pass 3); the `coverage` job's `pattern: coverage-shard*` picks it up, so coverage sees the same tests as before; `-m native tests/` has no coverage step (unchanged) | G6 `--ids`: no id in two tiers; coverage total unchanged within 0.1 |
| G-E5 [gates E5] | E | lint, svelte-check, knip in T3 and hooks | v8-ti-round | the fe tier runs vitest, build and e2e only | as G-E1 |
| G-H1 [gates history] | D | `check_parity_ledger.py --between` reports 68 renames as deletions | none | over-reports, never under-reports; all 68 resolved by the audit | none |
| G-H2 [gates history] | D | 20 `gone:` reasons name tests that no longer exist | v8-ti-ledger | reword to the final replacement | ledger rc 0 |
| G-H3 [gates history] | C | 9 `python:` rows point at docker-CLI `skipif` tests (`tests/compose/test_home_overlay.py` x8, `tests/test_compose_gateway.py` x1) | v8-ti-skipgate | strict makes them run (docker on the host and CI) | strict offline: 9 passed |
| G-H4 [gates history] | D | 1,121 `gone:` rows since 25 Nov not re-proved | v8-ti-ledger | scripted: take the deleted test body from git, extract the symbols/routes it called, `rg` them at HEAD; a row whose subject still exists is read by hand and fixed | lane report lists every flagged row and its outcome |
| G-H5 [gates history] | D | 120 of 135 assert-removing (commit, file) pairs unread | v8-ti-ledger | regenerate the list (`git log --since=2026-11-25 --no-merges -p -U0 -- tests engine frontend/src frontend/e2e phone`), read each, restore any silent weakening | lane report: 120 rows with outcome |
| G-H6 [gates history] | C | `engine/kernels/tolerances.toml` `attn_sdpa_f16 2.5e-3 -> 1.2e-2` (5e4bb77d36) | none | accepted: measurements and planted-defect margin are in the commit message | none |
| G-H7 [gates history] | C | 83 Python skip sites and 86 Rust ignores added since 25 Nov | v8-ti-guards | G7 counts them; the fixes shrink it | G7 baseline |
| G-O1 [gates O1] | O | GPU inputs owed since 11 Dec | inputs agent, v8-r2-fix-gpu, v8-ti-rust | data moved to `artifacts_local/test_inputs/`, named in the inputs file | pass 3, 0 missing inputs |
| G-O2 [gates O2] | O | `OP_TRT_TEST_MODELS` rows | inputs agent, v8-r2-fix-gpu | engines built per card in phase 0 (reused when unchanged, plan 11) | pass 3 `rust-gpu-device` |
| G-O3 [gates O3] | O | video device rows | inputs agent, v8-r2-fix-gpu | inputs file | pass 3 |
| G-O4 [gates O4] | O | `OP_TEST_S3_BUCKET`, `OP_R1E_URL` | v8-ti-rust | R-B4b | pass 3 |
| G-O5 [gates O5] | O | real-model rows ok in 0.00 s; runner absent | v8-r2-fix-gpu, v8-ti-parity | runner in fix-gpu; writers + judges R-P1 | pass 3 |
| G-O6 [gates O6] | O | device rows from merged lanes (BI-1, ArcFace 32 vs 128, MobileCLIP real-weights bar, conv_speed, embed fence, ring VRAM, GPU 1 trims) | v8-r2-fix-gpu (asserting tests), v8-ti-parity (MobileCLIP bar), benchmark step (timings) | each correctness claim an asserting device test; timings in benches | pass 3 junit names each; benchmark log names each timing |
| G-O7 [gates O7] | O | live rows L1.1-L1.10 | v8-ti-round | `py-live*` tiers; a row with no test gets one in the pass-3 fix lane | pass 3 |
| G-O8 [gates O8] | O | installer rows never completed | v8-ti-round | phase 3 (`install`, `upgrade`, `install-trt`, `acceptance --strict`) | `acceptance.json` all phases pass |
| G-O9 [gates O9] | O | browser looks never captured | v8-ti-web (refs), coordinator | C-V1 plus live screenshots of phase 3, viewed and recorded | `shots/` + one line per screen |
| G-O10 [gates O10] | O | SQ1, S1 budget, W18 measurements | benchmark step after pass 3 | not tests; listed so they are not lost | benchmark log |
| G-O11 [gates O11] | O | DB-tier pending rows | v8-r2-fix-db | owned | pass 3 `py-db` |
| G-O12 [gates O12] | O | clients rows | v8-ti-phone, v8-ti-web | section 2.3 | pass 3 |
| G-R1 [gates baselines] | X | `plan_coverage.txt`: 741 SQL sites in 163 modules | v8-ti-plans-a..d | plan tests as `op_app` (`tests/db/_app_plan.py`); a module that supports the seeded mode also runs in `db-scale` | baseline empty; pass 3 `py-db` and `db-scale` |
| G-R2 [gates baselines] | X | `noqa.txt`: 85 suppressions with one generic reason | v8-ti-noqa | fix the code or write the per-site reason | every line has its own reason or is gone |
| G-R3 [gates baselines] | X | other baselines | none | reasoned per entry already | none |
| G-X1 [gates baselines] | X | no ratchet covers test quality | v8-ti-guards | G2, G3, G4, G5, G7 | section 3 proofs |

### 2.5 Round reds (round 2, `b779e504bf`)

| id | class | where | lane | fix | proof |
|---|---|---|---|---|---|
| R1 | R | vitest `domainNeutral.scan.test.ts` | v8-r2-fix-py | owned (ed523a2e49) | pass 3 |
| R2 | R | iOS `SpaceUITests.testEmptyAfterEverythingWasFreed` | v8-r2-fix-py | owned | pass 3 device tier |
| R3 | R | offline tier hang in `tests/installer/*` | v8-test-speed | owned (49b931917c, fa98c0ea0d) | pass 3 offline tier finishes with junit |
| R4-R10, R16 | R | offline reds | v8-r2-fix-py | owned (ed523a2e49..aa54c7acfa) | pass 3 |
| R11 | R | leak sweep entry | v8-r2-fix-db | owned (cd4ebaaebc) | pass 3 |
| R12 | R | phone accept DB tests | v8-r2-fix-db | owned (31612ded66) | pass 3 |
| R13 | R | mixed DB reds | v8-r2-fix-db | owned (b66ca8482a, b571649486, bd439b8aba, ecae6544f5 + uncommitted) | pass 3 |
| R14 | R | captured sessions: 4-channel conv into the tensor-core path | v8-r2-fix-gpu | owned (4efdd23f84 and on) | pass 3 |
| R15 | R | real-model rows ok in 0.00 s | v8-r2-fix-gpu, v8-ti-parity | runner + R-P1 | pass 3 |
| RD-I1-api | R | api image: old ffmpeg base lacks `/ffprobe` | part-B build agent | handled (`scripts/release/build_ffmpeg_base.sh`) | pass 3 phase 0 |
| RD-I1-export | R | `flatbuffers==25.12.19` (`requirements-export.txt:28`, `requirements-test.txt:120`) vs `26.12.11` frozen into the ML set | v8-ti-export (unless `git log -S flatbuffers` on int shows it fixed) | pin `flatbuffers` in `requirements-ml.txt`; the same version in all three files | resolution check (v8-ti-export light check); pass 3 phase 0 builds `export` |
| RD-G1-samsung | R | `frame_engine/tests/host_jpeg_extraneous.rs:44` asserts landscape `(8160, 6120)`; the input is portrait | v8-r2-fix-gpu (addendum) | expected size from the input's own SOF header, not a literal | green with the portrait file and a landscape one |
| RD-PC | R | phone-covers pending-wave tests (`tests/db/test_phone_covers_plans.py`, `tests/phone/test_phone_covers_db.py`, 2 leak entries) | pass 3 | DB tier; `_route_tables.py` resolved hunk by hunk with fix-db at merge | pass 3 `py-db` |
| RD-W | R | watch: `op_api --test front` failed twice under load | pass 3 | runs in `rust-host` beside the loaded offline tier; a load-only red goes to the fix lane, never a retry | pass 3 |

## 3. Gates that stop it coming back

Every gate is wired in at least one of pre-commit, CI and `round.sh`, and is proven on a planted item by a test
under `tests/codegen/` or `tests/dev/` (offline tier, so CI runs the proof on every change).

### G1. Skip verdict, mandatory in every tier (v8-ti-skipgate)

- **List.** `scripts/dev/gate_skips.txt` lines become `<regex><TAB><condition><TAB><reason>`; the only condition is
  `covered-by:<tier>`. Fate of today's 13 lines: combine job id and `/s/[slug]`-class route sweep entries ->
  resolvers (C-D2), line goes; live video page -> `covered-by:fe-live-writes`; 3 fold-property lines -> P-C1;
  research arms -> P-C3; `GUARD_FINAL` -> P-B11; psycopg_c, trainer image, 3 render licence lines -> P-B6;
  trainer smoke -> P-B10. New: 4 iOS lines `covered-by:ios-device`. Target after this plan: 5 lines.
- **Loader.** `scripts/dev/gate_skips.py` (stdlib): parser and `--names <condition>` CLI; used by
  `gate_verdict.py`, the pytest plugin, `phone/ios/scripts/lib.sh` and `frontend/e2e/audit/test_live_mode.py:280-285`
  (which today calls `gate_verdict.load_skip_list`/`skip_allowed`/`DEFAULT_SKIPS`).
- **At run time.** `scripts/dev/gate_pytest.py` becomes the plugin: a hookwrapper on `pytest_runtest_makereport`
  (a skipped test report) and a `pytest_collectreport` hook (module-level `pytest.importorskip`/`skip`, 8 modules
  today, e.g. `tests/bench/test_gpu_decode_kernels.py:17`); under `OP_GATE_STRICT=1` an unlisted skip is a failure
  `unlisted skip: <id> <reason>`; a set regeneration switch is a session error. Loading: `scripts/dev` is not a
  package, so `tests/_gate_plugin.py` loads `gate_pytest.py` by path (as `tests/live/_gate.py` does today) and
  re-exports the hooks; `tests/conftest.py` names it in `pytest_plugins`; `frontend/e2e/conftest.py` loads it by
  path the same way (own venv). `skip_unless_seeded`, `skip_or_fail` and `tests/live/_gate.py` are deleted; their
  10 call sites use plain `pytest.skip` (the hook judges it); `scripts/codegen/vulture_whitelist.py:127-128` lose
  the two names.
- **After the run.** `gate_verdict.py --round DIR --tiers scripts/test/tiers.toml` (through `scripts/test/tiers.py`)
  reads every tier's junit (pytest, nextest, ctest, vitest `--reporter=junit`, gradle `build/test-results`, iOS via
  `scripts/dev/junit_from_xcresult.py`). Exit 0 only when every tier has a junit (else NOT RUN, 4), no failure or
  error, every skip matches a line whose covered-by tier passed the same id, every listed id ran (pytest:
  `scripts/dev/gate_collect_ids.sh`; Rust: `cargo nextest list` vs junit), and `--stale` finds no unused line. The
  existing CLI stays valid (options are added).
- **Wired:** `tests/conftest.py`, `frontend/e2e/conftest.py`, `round.sh` (last step), CI pytest-family jobs
  (`OP_GATE_STRICT=1` plus a verdict step on the job's junit; v8-ti-ci).
- **Planted proof:** `tests/dev/test_gate_strict.py` (pytester): unlisted test-level skip -> failed; unlisted
  module-level importorskip -> failed collect; listed with its tier passing -> exit 0; covered-by tier missing -> 4;
  zero-test tier -> 4; `REGENERATE=1` -> session error; stale line -> 1. `tests/codegen/test_gate_verdict.py`
  (existing) grows the three-column format and `--round`.

### G2. No-assertion and early-return detection, Python and e2e (v8-ti-guards)

`scripts/codegen/check_test_assertions.py` on `scripts/codegen/_ast_scan.py` over `tests/**/*.py` and
`frontend/e2e/**/*.py`: a `test_*` function fails when (a) it has no `assert`, `pytest.raises`, `pytest.fail`,
Playwright `expect(...)` and calls no helper that asserts (one level, resolved inside the repo), unless the `def`
line carries `# smoke: <claim>`; (b) it returns at top level before its first assertion; (c) it scans the repo
tree, i.e. calls `glob`/`rglob`/`iterdir`/`git grep` on a root derived from `REPO_ROOT`, `Path(__file__)` or
`.parents[n]` (not `tmp_path`: 525 glob sites exist, most on temporary trees), without asserting on the scanned
size or using `tests/_scan.py::scanned`. Baseline `scripts/codegen/baselines/test_assertions.txt` via
`_baseline.py`: every line carries its own reason (no generic reason; the checker refuses a reason shared by more
than one line). Hook `test-assertions` (`files: ^(tests|frontend/e2e)/.*\.py$`), CI `pre-commit`. Planted proof
`tests/codegen/test_check_test_assertions.py` (one planted file per rule, plus the P-A3/P-A4 shapes).

### G3. Rust: no early return, no print-only test, no unreasoned ignore (v8-ti-guards)

Widen `scripts/codegen/check_device_tests.py` (no second checker): rule 2 (no `eprintln!("skipping")`/early return
on a missing input or env) covers every crate, `op_*` included (remove the `op_*` exclusion of its `scan()` and the
docstring line "server crates ... may not depend on `gpu_parity`", per decision 3); rule 4: a `#[test]` that prints
and asserts nothing fails unless it is a writer whose ignore reason names its judge script and tier (both must
exist: the script file and the tier in `tiers.toml`); rule 5: `#[ignore]` only in card device files or on writers,
always `= "<reason>"`. Wired: its existing hook (`files: ^engine/`), CI `pre-commit`. Planted proof: its
`--self-test`, run by the GPU lane's tests `tests/codegen/test_check_device_tests.py` and
`tests/codegen/test_gpu_device_verdict.py` (read both before widening).

### G4. Swift and Kotlin test shapes (v8-ti-guards)

`scripts/codegen/check_phone_tests.py`: Swift `func test*` under `phone/ios/*Tests/`: no `guard ... environment ...
else { return }`; at least one `XCTAssert*`/`XCTFail`/`#expect`/`#require`/`Issue.record` (helpers by name in the
target); `XCTSkip` only for names in `gate_skips.txt`; `XCTExpectFailure` only with `isStrict: true`; no
`.disabled`/`withKnownIssue`; a `sleep` directly followed by an assertion flagged. Kotlin `@Test` under
`phone/android/**/src/*[Tt]est*/`: at least one assert call (`assert*`, `check`, Compose
`assertIs*`/`assertExists`/`assertTextEquals`), no `assume*`, no `@Ignore`. Brace-matching scanner, documented as
such (SwiftLint and ktlint have no built-in "test without assertion" rule). Hook (`files: ^phone/`), CI `pre-commit`.
Planted proof `tests/codegen/test_check_phone_tests.py`.

### G5. Vitest (v8-ti-guards)

`@vitest/eslint-plugin` (1.6.28; peers eslint >=8.57, typescript >=6: the repo has eslint ^10.16, typescript ~6.0)
rules `vitest/expect-expect` (with `assertFunctionNames: ['expect', 'pin']`), `vitest/no-disabled-tests`,
`vitest/no-focused-tests`, `vitest/valid-expect` in `frontend/eslint.config.js` (rule docs:
github.com/vitest-dev/eslint-plugin-vitest `docs/rules/`). The lock change lets the lane run `npm install` once.
Wired: the `frontend-lint` hook and `frontend.yml`. Planted proof: a vitest test that lints a planted source through
the ESLint Node API (`new ESLint().lintText`) and expects the four rule ids.

### G6. Tier coverage matrix (v8-ti-round owns `tiers.toml`; v8-ti-skipgate owns `tiers.py`; v8-ti-guards owns the checker)

`scripts/test/tiers.toml`, one `[[tier]]` per tier:

```toml
[[tier]]
name = "py-offline"            # unique
kind = "pytest"                # pytest | nextest | ctest | vitest | playwright | xcode | gradle | script
select = "pyproject"           # pytest: a -m expression or "pyproject"; nextest: profile + features + filterset
paths = ["tests/"]
round = "cpu-a"                # round.sh track, or "none: <reason>" (then ci is required)
ci = "ci.yml#pytest"           # workflow#job, or "none: <reason>" (then round is required)
needs = []                     # "images", "archive:<name>", "harness:op-r3-live", "harness:op-r3-gpu",
                               # "install:op-r3-inst", "gpu:<n>", "input:OP_X", "mac"
junit = "py-offline.xml"
covers_hooks = []              # pre-commit hook ids the round skips because this tier does their work
```

`scripts/codegen/check_tier_matrix.py`, static mode (pre-commit `always_run`, under a second): every pytest marker
(from `pyproject.toml` and from `config.addinivalue_line('markers', ...)` in conftests) is a tier selector or a listed
modifier (`integration`, `unbound`, `real_auth`, `slow`, `live_serial`); every cargo feature used by
`required-features` or `#[cfg(feature)]` in a test target is enabled by a tier; every nextest profile named by a
tier exists in `engine/.config/nextest.toml` with `report-skipped = "all"`; every test directory (each
`frontend/e2e/*/`, each vitest project of `vite.config.ts`, each iOS test target of `phone/ios/project.yml`, each
Android module with `src/test`, `src/androidTest` or a screenshot suite source set, `engine/video_engine/tests`) is
in a tier; every `round` track exists in `round.sh`; every `ci` job exists in its workflow; no tier has neither runner.
`--ids` mode (pass 3 phase 0 and the CI `pytest` job's collection step): one collection with a marks-dump plugin,
each tier's `-m` expression evaluated in memory with pytest's own `_pytest.mark.expression.Expression` (private API of
the pinned pytest; a test pins its import so an upgrade that moves it fails loudly), every collected id in exactly
one tier. Planted proof `tests/codegen/test_check_tier_matrix.py` (new marker without tier; new `[[test]]` feature;
new `frontend/e2e/newdir`; profile without `report-skipped`; tier with neither runner; id in two tiers).

### G7. Skip and ignore ratchet (v8-ti-guards)

`scripts/codegen/check_test_skips.py` counts per file: Python `pytest.skip(`, `skipif`, `importorskip`, `mark.skip`,
`xfail`; Rust `#[ignore` outside card device files and writers; vitest `.skip`/`.todo`/`.only`/`skipIf`; Swift
`XCTSkip`, `XCTExpectFailure`, `.disabled`; Kotlin `@Ignore`, `assume`. Baseline
`scripts/codegen/baselines/test_skips.txt` via `_baseline.py`, per-line reasons as in G2, only falls. Hook
`always_run`, CI `pre-commit`. Planted proof `tests/codegen/test_check_test_skips.py`.

### G8. CI on integration branches (v8-ti-ci)

G-B11. `actionlint` (existing hook) validates. Proof: `gh run list --branch int/v080 --limit 10` after the push.

### G9. Acceptance runs strict (v8-ti-ci, v8-ti-round)

G-B13.

### G10. Every test once (v8-ti-ci, v8-ti-round, v8-ti-guards)

The `events_server` split, the pre-commit `SKIP` list from `covers_hooks`, T6 removed, the fe tier without lint,
`gate.sh` replaced by `round.sh` (decision 5), proven by G6 `--ids` (each Python id in exactly one tier),
`cargo nextest list` per profile (each Rust id in one profile's selection, checked by the verdict) and
`round.sh --dry-run`, which prints every command and refuses a repeated command line.

### G11. Ledger targets that really run (v8-ti-guards)

`scripts/codegen/check_parity_ledger.py` rejects a `rust:` target that is `#[ignore]`d outside card device files or
sits in a target whose feature no tier enables, and a `python:` target whose markers put it in no tier (through
`tiers.py`). Planted proof in its existing test module.

## 4. Lanes

### 4.1 Rules for every lane (from the round-2 common brief, binding)

Worktree `.claude/worktrees/<lane>`, branch `lane/<lane>`, base `int/v080` at the tip the coordinator names (after
the merges under "starts after"). Shared environments only (main `.venv`, `node_modules` links); a lane that changes a
lock or requirements file may install once. Rust: `CARGO_TARGET_DIR=<cargo-cache-root>/<lane>`, `cargo clean`
at the end. Scratch `.claude/tmp/<lane>`. Corner-cut checklist: root cause every red; never skip, xfail, delete,
loosen or retry-loop a test; red then green for every changed test; names from the code; official docs for every
library or tool touched, cited; one commit per concern, hooks on, never `--no-verify`/`git stash`/push/merge;
`make contracts` with any wire change; a deleted or renamed test gets a row in `tests/parity/ledger/<lane>.tsv`
(existing rows are edited only by v8-ti-ledger). **Light checks only:** touched tests, guards, hooks on touched
files, a guard's `--self-test`; DB files on the seed server at `-n 2..4`; Mac runs only of the touched classes
(`--ui-class`) and one lane on the Mac at a time; v8-ti-web may run `frontend/e2e/audit` once (C-B1); v8-ti-parity
may run one model's writer and judge on GPU 1 to prove the chain. No full suites, no compose stacks, no image builds,
no `--all-files`. Every wait bounded; no `pgrep -f`, `pkill`, sleep loops.

### 4.2 Lanes and what each owns

| lane | owns (only this lane edits these, within its window) | starts after | model / effort | rows |
|---|---|---|---|---|
| **v8-ti-py** | `tests/curation/test_item_geometry.py`, `tests/test_scale_run.py`, `tests/schemas/test_wire_examples.py`, `tests/test_processing_choice.py`, `tests/backup/test_restore_swap.py`, the 6 P-A6 files (pragma line), `tests/differential/test_stacks.py` + new `test_operation_cases.py`, `tests/test_full_system.py`, `tests/validate_visual_results.py`, `scripts/validation/` (new renderer tool only), `tests/curation/test_trainer_smoke.py`, `tests/test_ingest_byte_readers.py`, `tests/domain/test_fold_properties.py`, `tests/export/test_yolo_converter.py`, `tests/research_scripts/*`, `tests/test_atomic_write_concurrent.py`, the 5 P-E3 files, the P-ZS scan fixes, new `tests/_scan.py`, new ledger file `tests/parity/ledger/v8-ti-py.tsv` | now (no overlap with fix-py, fix-db, test-speed diffs, checked 13 Dec) | Sonnet, medium | P-A1-A6, P-B2, P-B9 (files), P-B10, P-B11, P-C1, P-C2, P-C3 (tests), P-D1, P-E1, P-E3, P-ZS |
| **v8-ti-rust** | part 1: `engine/crates/op_media/tests/*_real.rs` (un-ignore only, no inputs), `op_engine_client/tests/engine/stub_engine.rs`, `op_phone_core/tests/browse.rs` + `op_phone_core/benches/`, `op_phone_core/Cargo.toml`, `op_media/Cargo.toml`; part 2: `op_media` input tests, `op_storage/tests/store/s3_tests.rs`, `op_engine_client/tests/` (`native_engine`), `op_api/tests/` raw preview, `frame_engine/src/models/rows.rs` (timing test only) + `frame_engine/benches/`, `frame_engine/tests/large_photo.rs`, the `Cargo.toml` of those crates, `scripts/codegen/check_layering.py` (dev edges), ledger file `v8-ti-rust.tsv` | part 1 now; part 2 after v8-r2-fix-gpu merges | Sonnet, medium | R-A5b, R-B3, R-B4b, R-C1/C2/X1 (non-card), R-E1, R-X3, P-D2 (un-ignore) |
| **v8-ti-ledger** | existing rows of `tests/parity/ledger/*.tsv` (text only), scripts in `.claude/tmp/v8-ti-ledger/` | now; row `c11-cli.tsv:16` after v8-ti-skipgate merges | Sonnet, medium | G-H2, G-H4, G-H5, P-B3b (row) |
| **v8-ti-skipgate** | `scripts/dev/{gate_verdict.py,gate_skips.txt,gate_pytest.py}`, new `scripts/dev/{gate_skips.py,junit_from_xcresult.py}`, new `scripts/test/tiers.py`, `tests/conftest.py` (sole owner in this plan: `pytest_plugins` line and the two `collect_ignore` lines of P-B9), new `tests/_gate_plugin.py`, delete `tests/live/_gate.py`, `tests/live/conftest.py`, `tests/live/_classes.py`, `tests/live/test_live_{embedding_state,served_facts,generic_detector,direct_upload}.py`, the P-B3 moves (`tests/backup/*_live.py` -> `tests/live/test_live_{backup_cli,restore}.py`), `frontend/e2e/conftest.py`, `frontend/e2e/live/conftest.py`, `frontend/e2e/live/test_{live_video_page,route_sweep,live_video_range,map_renders,live_video_on_map,deep_link,data_agreement}.py`, `frontend/e2e/audit/test_gate_mode.py`, `frontend/e2e/audit/test_live_mode.py` (whole file: list-format lines 270-290 and C-E1), `scripts/codegen/vulture_whitelist.py` (lines 127-128), `env.template` (the `OP_E2E_GATE` line), `tests/codegen/test_gate_verdict.py`, `tests/dev/test_gate_script.py` (format update only), new `tests/dev/test_gate_strict.py`, ledger file `v8-ti-skipgate.tsv` | v8-test-speed (it changes `tests/live/conftest.py`), v8-r2-fix-py (`env.template`), v8-quality-gates (`vulture_whitelist.py`), v8-ti-py (`collect_ignore` targets) merged | Sonnet, high | G1, P-B3, P-B3b (test), P-B6 (list), P-B9 (`collect_ignore`), P-C8, P-C9, C-C6 (list), C-E1, C-V3 (converter), G-B14, G-H3 |
| **v8-ti-export** | `tests/_tiers.py`, `tests/{gpu,differential,export,docker}/conftest.py`, `pyproject.toml` (markers list only: `export`, `image`, `host_data`, `not_at_scale`), marker lines of the P-B5/P-B6/P-C5/P-C7 tests, `scripts/validation/ch2_gate.sh` (plans selection line), `requirements-ml.txt`, `requirements-export.txt`, `requirements-test.txt`, `ATTRIBUTION.md` (if its check asks) | v8-test-speed (`pyproject.toml`), v8-r2-fix-db (`tests/db/test_state_plans.py`) merged | Sonnet, high | P-B5, P-B6 (markers), P-C3 (pins), P-C5, P-C7, RD-I1-export |
| **v8-ti-parity** | new `scripts/native_parity/run_real.py`, `scripts/native_parity/real_models.toml`, `tests/scripts/test_run_real.py`, the 7 timing prints -> `benches/` of their card crates (test fns removed, bench targets added in those `Cargo.toml`), writer ignore reasons, `scripts/test/gpu_device_tests.sh` (`--harnesses-only` option and the list), `clock_dump` if fix-gpu left it | v8-r2-fix-gpu merged | Sonnet, high | R-P1, R-P2, R-A1/R-A4 (judge side), R-D2, G-O5, G-O6 (MobileCLIP bar) |
| **v8-ti-web** | `frontend/src/lib/table/tableController.test.ts`, the 9 scan test files, new `frontend/src/lib/test/sourceFiles.ts`, `frontend/scripts/run-e2e.mjs`, `frontend/e2e/audit/test_audit_checkpoint.py`, `frontend/e2e/fixtures/live_routes.py`, `frontend/e2e/stubbed/library/test_zoom.py`, `frontend/e2e/stubbed/test_processing.py`, new `frontend/e2e/stubbed/visual/`, `frontend/e2e/requirements.txt`, `frontend/e2e/stubbed/library/perf_tile_size.py` -> `scripts/bench/`, audit tests that need a live URL moved as new files into `frontend/e2e/live/` | v8-quality-gates merged (`frontend/src/lib`, `package-lock.json`); `test_live_mode.py` stays with skipgate | Sonnet, medium | C-A5, C-A6, C-B1, C-B7, C-D1, C-D2, C-E3, C-V1, G-O9 (refs) |
| **v8-ti-phone** | `phone/ios/CropwrightUITests/**` (OfflineReopen, *ScreenshotTests, UITestSupport), `phone/ios/scripts/{test.sh,lib.sh,screens.sh}`, delete `phone/ios/scripts/gate_offline.sh`, new `phone/ios/screens/reference/`, `phone/android/core/src/{test,androidTest}/**`, `phone/android/scripts/{test.sh,screens.sh,lib.sh}`, the Android screenshot reference folder the update task writes, new `scripts/dev/compare_screens.py` | v8-r2-fix-py merged (it edits iOS UI tests and holds the Mac) | Sonnet, high | C-A1-A4, C-B4, C-B5, C-C6 (`lib.sh`), C-C7, C-V2, C-V3 (`test.sh`) |
| **v8-ti-plans-a..d** | new or extended `tests/db/test_<module>_plans.py` for one quarter each of `plan_coverage.txt` (modules sorted by path, 4 contiguous chunks of about 41), their lines of that baseline | v8-r2-fix-db and v8-ti-export merged (`test_state_plans.py`) | Sonnet, medium (4 in parallel; the coordinator keeps all deletions when the baseline file conflicts) | G-R1 |
| **v8-ti-ci** | `.github/workflows/{ci,frontend,phone-ios,phone-android}.yml`, `Makefile` (test targets, `gate` -> `round.sh --only`), `docs/releases/RELEASE_CHECKLIST.md`, `CONTRIBUTING.md` (testing section), `CLAUDE.md` ("Testing"), `docs-site/docs/developer-guide/testing.mdx`, `docker/test/README.md` (GPU tier, runner names) | v8-quality-gates (workflows, CONTRIBUTING), v8-ti-py (CLAUDE.md names its moved files), v8-ti-skipgate (variable rename, verdict CLI) merged | Sonnet, medium | G8, G9 (checklist), G10 (Makefile/CI), P-B4, P-C4, P-C6, P-X1, R-B1 (CI), R-B4b (CI S3 job), C-B1 (CI), C-X1, G-B11, G-B13, G-E4 |
| **v8-ti-round** | `scripts/test/round.sh`, `scripts/test/lib/round_*.sh`, `scripts/test/tiers.toml`, `engine/.config/nextest.toml` (profiles other than `gpu-device`), `docker/video-engine/Dockerfile` (`test` and `test-results` stages), `docker/video-engine/README.md`, `.gitignore` line for `scripts/test/test_inputs.env`, `scripts/test/test_inputs.env.example` (non-GPU lines), delete `scripts/dev/gate.sh` and `tests/dev/test_gate_script.py`, new `tests/scripts/test_round_sh.py` | v8-ti-skipgate (`tiers.py`, verdict), v8-r2-fix-gpu (runner, nextest file), v8-ti-ci (job names it writes into `tiers.toml`) merged; may code from Wave B against the G6 schema | Sonnet, high; Opus review before pass 3 | section 5, P-B1, P-B7, P-B8, R-B1/R-B2 (round), C-B2, C-B3, C-B6, C-C4, C-C5, G-E1-E3, G-E5, G-O7, G-O8, R-X4 (profiles) |
| **v8-ti-guards** | `.pre-commit-config.yaml` (sole owner in this plan), `scripts/codegen/{check_tier_matrix,check_test_assertions,check_test_skips,check_phone_tests}.py` (new), `check_parity_ledger.py`, `check_device_tests.py` (widen), `scripts/codegen/baselines/{test_assertions,test_skips}.txt` (new), `frontend/eslint.config.js`, `frontend/package.json` + `package-lock.json` (sole owner in this plan), the matching `tests/codegen/test_*.py`, one vitest lint-rule test | last of the code lanes: after v8-ti-py, -rust, -web, -phone, -export, -parity, -skipgate, -ci and -round merged, so the hooks meet the fixed tree and the real `tiers.toml`, `round.sh` and CI jobs, and the baselines are taken from it | Sonnet, high | G2-G7, G11, R-X2, P-D2 (checker), P-ZS (rule), G-H7, G-X1 |
| **v8-ti-noqa** | the 66 files of `scripts/codegen/baselines/noqa.txt` (suppression lines only) and that baseline | after v8-ti-guards merged | Haiku, low; Sonnet review | G-R2 |

Handovers (one owner at a time, in this order): `scripts/test/gpu_device_tests.sh` and `engine/.config/nextest.toml`
fix-gpu -> v8-ti-parity (the runner) and v8-ti-round (new profiles); `tests/dev/test_gate_script.py` skipgate ->
round (deleted); `tests/parity/ledger/c11-cli.tsv:16` ledger after skipgate; `scripts/codegen/check_device_tests.py`
fix-gpu -> guards; `scripts/codegen/check_layering.py` fix-gpu -> v8-ti-rust part 2; `env.template` fix-py ->
skipgate; `vulture_whitelist.py` quality-gates -> skipgate; `pyproject.toml` test-speed -> export;
`tests/live/conftest.py` test-speed -> skipgate.

Addenda for running lanes (the coordinator sends them now):
- **v8-r2-fix-gpu:** (1) `host_jpeg_extraneous.rs:44` reads the expected size from the input (RD-G1-samsung);
  (2) name the inputs file `scripts/test/test_inputs.env.example` / `test_inputs.env` (decision 4);
  (3) `report-skipped = "all"` in `[profile.gpu-device.junit]`; keep `test-threads = 1`; record a two-way run of one
  card crate (R-X4); (4) build once: `cargo nextest archive` with every device feature, then per package from the
  archive (decision 8), and honour an exported `CARGO_TARGET_DIR`; (5) `HARNESSES` writers get the ignore reason of
  decision 12 so v8-ti-parity can select them (the timing prints are moved by v8-ti-parity); (6) bare `#[ignore]` in
  card files get reasons; (7) `gpu_parity::inputs` stays CUDA-free.
- **v8-test-speed:** report the `-n` that finishes the offline tier fastest on 16 cores without load failures; do not
  edit the markers list.
- **inputs agent:** move `.claude/tmp/g1-inputs/` to `artifacts_local/test_inputs/` (gitignored) and write the local
  `scripts/test/test_inputs.env`.

### 4.3 Order

```
now      : running lanes (fix-py, fix-db, fix-gpu, test-speed, quality-gates; phone-covers done)
           Wave A: v8-ti-py, v8-ti-rust part 1, v8-ti-ledger (except c11-cli:16)
batch 1  : merge the running lanes, then Wave A as it finishes
Wave B   : v8-ti-skipgate, v8-ti-export, v8-ti-rust part 2, v8-ti-parity, v8-ti-web, v8-ti-phone   (after batch 1)
           v8-ti-plans-a..d                                                                     (after export merges)
batch 2  : merge Wave B (skipgate first: the list format and strict plugin are then in place for the others' tests)
Wave C   : v8-ti-ci (after skipgate), then v8-ti-round (after ci; may code from Wave B)
batch 3  : merge ci, then round
Wave D   : v8-ti-guards on the merged tree (baselines from the fixed tree), merge; then v8-ti-noqa, merge
pass 3   : section 5
```

Nothing is circular: `tiers.toml` and its rows are written by v8-ti-round after the CI jobs exist (v8-ti-ci) and
after the runner exists (fix-gpu); the checker and hooks (v8-ti-guards) arrive last and meet a tree on which they are
green; the CI strict switch arrives with v8-ti-ci after the skip fixes of Waves A and B. After every merge: guards
(`pytest tests/codegen tests/guards -q`), one Alembic head. Each lane's worktree, branch, scratch and cargo dir go in
the same step as its merge.

### 4.4 Step 0 (coordinator, now)

Send the addenda; have the inputs agent move the inputs; run the local cleanup script
`artifacts_local/plan_hub/tools/op_cleanup.sh` (untracked, dry run first, then `--apply`) and
`artifacts_local/plan_hub/tools/cargo_cache_gc.sh --apply`: the disk is at 82 % and pass 3 needs about 250 GB.

## 5. Test pass 3

### 5.1 The script

`scripts/test/round.sh` (committed, `--help`, `shellcheck`/`shfmt` clean through the hooks):

```
scripts/test/round.sh [--out DIR] [--expect-head SHA] [--inputs FILE] [--only TIER,...] [--phase 0|1|2|3|4]
                      [--mac-host macstudio] [--device-udid UDID --team ID] [--dry-run] [--help]
```

It reads `tiers.toml` through `tiers.py`, runs each tier once on the merged tree, writes `<out>/<tier>.xml`,
`<out>/<tier>.log` (exit code on the last line), `<out>/head.txt`, `<out>/load.tsv` (1-minute load, used RAM, GPU
memory every 60 s) and ends with `gate_verdict.py --round <out> --tiers scripts/test/tiers.toml --stale
--expect-head <sha> --require-clean`. Default `--out artifacts_local/rounds/<utc>/`. `--dry-run` prints every
command and refuses a repeated one. Every long step has a `timeout`; stacks use their own project names
(`op-r3-live`, `op-r3-s3`, `op-r3-gpu`, `op-r3-v070`, `op-r3-inst`, `op-r3-scale`) and distinct port bases, and are
brought down with `down -v --remove-orphans`; cargo is called directly with
`CARGO_TARGET_DIR=<cargo-cache-root>/round3` (never through `native_cargo.sh`, which sets its own dir), and
`cargo clean` runs at the end; `OP_GATE_STRICT=1` for every pytest tier; `OP_SECRETS_DIR` points at the main
checkout's `secrets/`.

### 5.2 Tiers and tracks (48 cores, 503 GB RAM, GPU 0 A6000, GPU 1 RTX 3080 Ti, GPU 2 A6000)

Host processes are pinned with `taskset -c`; containers (seed server, testcontainers, stacks) with `--cpuset-cpus`
where the compose file or harness allows it; where it does not (testcontainers of `rust-db`), tracks B and C share
cores 16-37 and `load.tsv` shows it.

| phase | track (cores / card) | tiers, in order |
|---|---|---|
| 0 build (alone, about 2-3 h) | all | images once (`scripts/release/build_and_publish.sh --dry-run`, local round tags, never `:latest`); video engine `docker build --target test-results --output ...` -> `video-engine-ctest`; image audit + Trivy; nextest archives (default, `db`, `host-data`, `s3-tests`, `stack-tests`, GPU all-features); cargo release build (native tier binary); `npm run build` once (reused by the e2e harness); TensorRT engines per card (reused when unchanged, plan 11); G6 `--ids` (one collection) |
| 1 CPU tiers (about 75 min; the e2e part is measured in the first dry run: `run-e2e.mjs` uses `min(6, cores/2)` workers, 5 under `taskset`) | A: 0-15 | `py-offline` (`-n 16` or the `-n` v8-test-speed reports) |
| | B: 16-25 | `py-db` (`-m 'db and not events_server' -n 8`, seed server), `py-db-events` (`-m events_server -p no:xdist`), `rust-db` (profile `db`); then `db-scale` starts (`ch2_gate.sh --project r3-scale --rows 1000000`, own compose `op-r3-scale`; runs on through phases 2-3 within its own bounds) |
| | C: 26-37 | `precommit` (`pre-commit run --all-files`, then `--hook-stage pre-push`, `SKIP` from `covers_hooks`), `rust-host` (fmt, clippy `-D warnings`, doc, nextest default, `cargo test --doc`, deny, shear), `rust-host-data`, `py-native` (`-m native tests/`), `py-families`, `py-host-data`, `release-checks` |
| | D: 38-47 | `fe-unit` (`vitest run --maxWorkers=6 --reporter=junit`), `fe-e2e` (`xvfb-run -a npm run test:e2e`: stubbed + audit + visual) |
| | GPU 0 | `rust-gpu-device` (`scripts/test/gpu_device_tests.sh --gpu 0 --junit <out>/rust-gpu-device.xml`, from the archive), then `native-parity-real` (`scripts/native_parity/run_real.py`) |
| | Mac (remote, one run at a time) | `ios-unit-ui` (`tools/mac_build.sh r3-ios phone/ios/scripts/test.sh --skip-screens`), `ios-screens` (`test.sh --screens-only` + `compare_screens.py`), `ios-device` (`test.sh --device-udid <udid> --team <id>`, then the Release app reinstalled on the owner's phone), `android-unit-core-device` (`phone/android/scripts/test.sh --device`), `android-screens` (the suite test task, C-B5) |
| 2 stacks (after the phase-1 CPU tracks end; about 90 min) | 0-23, GPU 1 | `op-r3-gpu` (`docker/test/compose.yml` + `compose.real-engine.yml`, `OP_TEST_GPU_ID=1`): `py-gpu`, `rust-stack` (if `native_engine` is kept); then `py-export` (export image, GPU 1 visible) |
| | 24-47 | `op-r3-live` (stub engine): `py-live` (parallel part, then the `live_serial` part); down; `op-r3-s3` (`compose.s3.yml` + `compose.store-s3.yml`, `OP_UPLOAD_DIRECT=true`): `py-live-s3`, `rust-s3`; down |
| | GPU 0 (after phase-1 GPU tiers) | `py-image` (`-m image`, round tags) |
| 3 installs (GPU 2, then GPU 0; about 2-3 h) | shared, light | `acceptance_run.sh --upgrade-from v0.7.0 --prepare-only` -> `op-r3-v070`; fresh 0.8.0 install `op-r3-inst` (`--executor rust`); `py-differential` (reference `op-r3-v070`, candidate `op-r3-inst`); `acceptance` (`acceptance_run.sh ... --strict`, incl. the combine phase); `fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance` (coordinator stage, Haiku verdicts) against `op-r3-inst` Cropwright; phone live rows (`phone/ios/scripts/gate_backup.sh`, `gate_space.sh`; `phone/android/scripts/gate_backup.sh`, `gate_offline.sh`, `gate_space.sh`) from the Mac against `op-r3-inst` over the LAN (`./openprocessor network lan`); live screenshots at 1440 and 430, each viewed and recorded; upgrade `op-r3-v070` -> 0.8.0 with `acceptance_run.sh --upgrade-from v0.7.0 ... --strict` (`upgrade`); TensorRT executor reinstall of `op-r3-inst` on GPU 0 (`install-trt`) |
| 4 verdict, cleanup | | `gate_verdict.py --round`; stacks down; `cargo clean`; scratch removed; `git worktree list` main + int-v080 only |

### 5.3 Pass bar

- `gate_verdict.py` exit 0: every tier of `tiers.toml` has a junit; **zero failures and errors; zero skips not
  `covered-by` a tier where the same id passed; zero "not run"** (every collected Python id and every listed Rust id
  ran; every device test ran with the switch on and its inputs present; no "skipping" line in the device log; one
  passing compare per real-weights model).
- `acceptance.json` (fresh and upgrade): every phase pass under `--strict`; `db-scale`: all five parts exit 0.
- Screens: every visual test green; every live screenshot viewed and recorded in `RESULTS.md`.
- `git status` clean at the expected head before and after; stacks, target dir and scratch gone.
- A red is never retried into green: it goes to the one fix lane; the re-run covers the touched tiers plus
  pre-commit and pre-push on all files.

## 6. What the owner must provide

1. **Yes to push `int/v080` to GitHub** (and later integration branches) so CI runs there (G8); the macOS runners of
   `phone-ios.yml` cost minutes on pushes that change phone paths.
2. **packer on this host** (needs sudo): HashiCorp's apt repository, per developer.hashicorp.com "Install Packer"
   (P-C4).
3. **During pass 3:** the iPhone cabled to the Mac, unlocked, Developer Mode on; and, only if the phone lane finds no
   scripted pairing for the iOS gate simulator, one sign-in on it (`gate_backup.sh prepare`: the system browser
   sign-in cannot be scripted).
4. **The deletes the permission system refuses** (merged lanes' scratch, cargo dirs, `/tmp` leftovers) from the
   coordinator's cleanup list. Models, engines, COCO, set P, the video set and the generated GPU inputs are on this host.

## 7. Review fixes (`plan_review.md`, 13 Dec)

| review item | resolution |
|---|---|
| B1 real-weights writers and judges unrun | decision 12; rows R-P1, R-P2; new lane v8-ti-parity; tier `native-parity-real`; fix-gpu addendum (5); R-A1/R-A4 proofs now name the tier |
| B2 circular `tiers.toml`/G6 | `tiers.toml` owned by v8-ti-round, written after v8-ti-ci's jobs and fix-gpu's runner exist; the checker (v8-ti-guards) merges last (section 4.3); loader `tiers.py` by skipgate |
| B3 10 call sites, vulture lines, list-format test | all in v8-ti-skipgate's owns list (section 4.2), incl. `test_live_mode.py` whole file and `vulture_whitelist.py:127-128`; real test names `tests/codegen/test_gate_verdict.py`, `tests/dev/test_gate_script.py` |
| B4 same-file collisions | one owner per file plus the handover list (section 4.2); `tests/conftest.py`, `tests/live/conftest.py`, `env.template` -> skipgate after test-speed and fix-py; `frontend/package.json` -> guards only (web needs no `package.json` change: the default targets live in `run-e2e.mjs`); `testing.mdx` -> v8-ti-ci only (the variable is named only in `env.template`, checked with `rg`) |
| B5 P-B3 depth, harness compose, P-C5 marker | P-B3 to flat `tests/live/test_live_{backup_cli,restore}.py`, `STACK_ACTING`; CLI-vs-harness compose stated, known-unproven if the CLI cannot take the harness files; P-C5 moved to v8-ti-export |
| B6 Rust helper order and rule reversal | decision 3 (op_* dev-dependency, explicit reversal); every helper-using row in v8-ti-rust part 2 after fix-gpu; G3 removes the `op_*` exclusion |
| B7 video engine CI vs image policy | decision 9; R-B2 round-only with `--output-junit` and a `test-results` stage; Dockerfile and README owned by v8-ti-round; own `docker build` (not `build_and_publish.sh`) |
| B8 Android task names | C-B5 rewritten for AGP 9.5.3 test suites (`update`/`test{Suite}{Target}{Variant}TestSuite`), names and reference folder taken from `gradle :app:tasks --all` and recorded |
| B9 nextest junit and process model | decision 7 (`report-skipped = "all"`, per-profile `test-threads = 1`, list-vs-junit check); R-X4 two-way proof run; fix-gpu addendum (3) |
| B10 trainer smoke, GUARD_FINAL, remaining list lines | decisions 10, 11; rows P-B10, P-B11; G1 lists the fate of all 13 current lines (target 5) |
| B11 module-level export marker | P-B5: module marks only for the four all-external modules, per-test marks for the single real rows; proof "offline count of `tests/export` unchanged" |
| B12 live split skips and double ids | P-C8: markers `live_s3`, `live_direct`; selections; 2 stack-ups (3 if proven needed) |
| S13 P-A5 premise | P-A5 rewritten: the ceiling test exists; crash points derived from a dry run |
| S14 ledger row conflict | P-B3b: v8-ti-ledger rewrites `c11-cli.tsv:16` after skipgate merges; owner assertion owed is a row |
| S15 G2(c) breadth | G2(c) limited to repo-rooted scans; per-line reasons on every baseline line (G2, G7) |
| S16 baselines from an unfixed tree | v8-ti-guards is the last code lane (Wave D) |
| S17 rename after merge | decision 4 and fix-gpu addendum (2): final names now; `--junit` already exists in the runner |
| S18 GPU builds once | decision 8; fix-gpu addendum (4) |
| S19 three parsers, two orchestrators | decision 6 (`tiers.py`), decision 5 (`gate.sh` replaced by `round.sh`) |
| S20 plugin loading, module-level skips | G1: `tests/_gate_plugin.py` loads by path; `pytest_collectreport` hook; planted module-level case |
| S21 xcresult chain | C-V3: `test.sh` always writes the tests JSON; converter consumes the `lib.sh` shape; the `mac_build.sh` claim removed |
| S22 wrong names | `frontend/e2e/stubbed/library/test_zoom.py`; cleanup scripts `artifacts_local/plan_hub/tools/op_cleanup.sh` and `cargo_cache_gc.sh` (local, untracked); both GPU-lane test modules named in G3 |
| S23 P-C7 premise | decision 10; P-C7 rewritten (`not_at_scale`, tier `db-scale`); G-R1 notes the scale tier |
| S24 `--ids` cost | G6: one collection, expressions evaluated in memory, once in phase 0 |
| S25 audit dir half verified | C-B1: run all 262 once first; live-needing tests moved by v8-ti-web as new files under `e2e/live` |
| S26 G8 scope, coverage job | G-B11 and G-E4 rewritten (push branches only; coverage artifact for the events step) |
