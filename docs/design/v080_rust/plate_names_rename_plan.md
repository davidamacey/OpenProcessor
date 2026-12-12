# Plain plate names: retire the "identity text" vocabulary

Status: plan, 11 December 2026. Nothing here is built yet. Base: `int/v080` at `f530699708`, lane branch
`lane/v8-plate-names`. Written for a Sonnet implementer with no conversation memory: every name below was
read from the code at that commit. Run all Python through `<worktree>/.venv/bin/python` (a link to the main
checkout's venv); never `pip install`, never Docker, a database or a GPU in the lane.

**The user's job.** A detector finds the objects in a photo. One of those detectors is the owner's own
hand-labelled YOLO26n licence-plate detector; a small line reader reads the plate. Today the code calls them
`identity_text_detector` and `identity_text_reader` and the whole plate feature "identity text". The owner
decided on 11 December 2026 that these names are confusing: the models are `plate_detector` and
`plate_reader`, and settings, CLI, database, contracts and UI words use plain "plate" names. LPR, "license
plate", `nanov11` and `plate_*` are not private; only the company initials and names are.

**Scope measured.** `rg -i 'identity_text|identity-text|IDENTITY_TEXT|identityText'`: 3,281 hits in 476 files
(contracts 558, frontend 541, `src/services` 421, `docs/design` 262, tests about 900, `src/db` 117, Rust 80).

**Binding rules.** No alias or shim for an old name: it is deleted in the same change. Retired settings are
refused at startup (`src/config/retired_env.py`, `scripts/lib/retired_env.sh`, `contracts/json/retired_env.json`).
Database renames go through new Alembic revisions with one head (`tests/db/test_migrations.py`,
`tests/db/_schema_head.py`). `make contracts` output is committed with the wire change. Hooks on, one commit per
concern, never `--no-verify`.

**Docs read for this plan.** PostgreSQL 18 ALTER TABLE (`RENAME TO`, `RENAME CONSTRAINT`, `DISABLE TRIGGER`,
`ADD CONSTRAINT ... NOT VALID`, `VALIDATE CONSTRAINT`; https://www.postgresql.org/docs/18/sql-altertable.html),
ALTER POLICY (`RENAME TO`; https://www.postgresql.org/docs/18/sql-alterpolicy.html), ALTER TRIGGER (`RENAME TO`;
https://www.postgresql.org/docs/18/sql-altertrigger.html), JSON functions (`jsonb_set`, `-`, `||`, `?`;
https://www.postgresql.org/docs/18/functions-json.html); Alembic operation reference (`op.execute`, `op.get_bind`;
https://alembic.sqlalchemy.org/en/latest/ops.html); Celery task naming and beat (a renamed task is a new task name;
messages for an unregistered name are rejected, https://docs.celeryq.dev/en/stable/userguide/tasks.html#names).
Repo precedents: `0069_retire_detector_output` (config bodies rewritten, `body_sha256` recomputed, trigger
`config_revisions_immutable` disabled for the statement), `0072_processing_from_policy` (ledger rows moved in key
ranges as the owner role, idempotent), `schema_0058/changes.py` (`swap_check` for closed lists),
`migrate_retired_env` in `scripts/lib/retired_env.sh` (the 0.8.0 upgrade of an existing `.env`, `OLD|NEW` table,
backup kept as `.env.pre-0.8.0`).

## 1. What "identity text" means, place by place

| Where | What it means today | New plain name |
|---|---|---|
| Triton/engine model `identity_text_detector`, install group of the same name | the plate detector | `plate_detector` (model and group) |
| Model `identity_text_reader`, install group `identity_text`, converter `identity_text`, `export/weights/identity_text*.py` | the plate line reader (fast-plate-ocr) | `plate_reader` (model, group, converter, modules) |
| Library plate pass (`library_identity_text` job, analysers `identity_text_boxes` / `identity_text_read`) | find and read the plates of a library | job `library_plates`, analysers `plate_boxes` / `plate_read` |
| Mode `off`/`raw`, policy row, ceiling `OP_IDENTITY_TEXT_MAX_MODE`, purge, retention, groups, words, filter, share, export option | the privacy setting of plate text | `plate_text` (`OP_PLATE_TEXT_MAX_MODE`, `plate_text_policies`, `plate-text purge`, ...) |
| Region profile flag `identity_text: true` (workspaces) | "this profile's regions carry text on an object that the mode governs"; `processing_words.LINKED_IDENTITY_TEXT` says "Plate and sign text on objects" | `plate_text: true`. **This is the one place broader than plates** (a workspace may mark sign or tail-number regions). Decision: `plate_text`, because the library always reads plates, the only shipped profile that sets it is `license_plate.json`, the screens already say "Plate text", and the owner asked for plate names. Docs say: "set `plate_text` to put a profile's region text under the plate text setting". Owner question 4 offers `object_text` instead. |
| Erasure subject kind and privacy purge kind `identity_text` | erase/purge every plate reading of a project | `plate_text` |
| Log redaction key `identity_text` (`src/core/logging.py`) | a log field holding plate text | `plate_text` |
| `IDENTITY_TEXT_WEIGHT` (search copy) | the tsvector weight of plate readings | `PLATE_TEXT_WEIGHT` |
| Workspace nav label "Text on objects", section `identity_text` | the plate screens of a workspace | label "Plate text", section and route `plate_text` |

UI words follow the repo's US-English hook (`scripts/codegen/check_us_spelling.py` maps `licence` to `license`):
screens say "license plate" or "plate", never "licence".

## 2. Old to new mapping

### 2.1 Substitution order for the rename script

Write `.claude/tmp/plate_rename.py` (scratch, deleted at the end): an ordered list of `(regex, replacement)` applied
per commit to that commit's file set only, skipping the frozen paths of section 3. Word boundaries are
`(?<![A-Za-z0-9])` / `(?![A-Za-z0-9])` so `identity_text_reads` and `identity_text_read` are matched as whole
tokens. Apply the specific rows first; the generic rows last. Review every prose hit by hand afterwards
(`git diff --word-diff`), especially UI strings and docs.

| # | Old (all case forms: snake, SCREAMING, Pascal, camel, kebab) | New | Commit |
|---|---|---|---|
| 1 | `identity_text_detector` | `plate_detector` | C2 |
| 2 | `identity_text_reader` | `plate_reader` | C2 |
| 3 | install group / converter / builtin family `identity_text` (only in: `scripts/lib/model_groups.sh`, `model_setup.sh`, `export/weights/identity_text.py` `ConverterEntry(name=...)`, `src/services/training/builtin_engines.py` second argument, `--only identity_text`) | `plate_reader` | C2 |
| 4 | module `identity_text_source` / `identity_text_numpy` / `identity_text_tiny`; `weights.identity_text`; `IDENTITY_TEXT_ONNX` / `IDENTITY_TEXT_CONFIG` (test env) | `plate_reader_source` / `plate_reader_numpy` / `plate_reader_tiny`; `weights.plate_reader`; `PLATE_READER_ONNX` / `PLATE_READER_CONFIG` | C2 |
| 5 | Rust `IdentityTextBuilder`, `IdentityTextError`, `models::identity_text` | `PlateReaderBuilder`, `PlateReaderError`, `models::plate_reader` | C2 |
| 6 | `scripts.research.identity_text`, `scripts/research/identity_text/` | `scripts.research.plates`, `scripts/research/plates/` | C2 |
| 7 | `OP_TEST_IDENTITY_TEXT_PREDS` | `OP_TEST_PLATE_PREDS` | C2 |
| 8 | `TEXT_DETECTOR_MODEL`, `TEXT_READER_MODEL` (`src/config/identity_text.py`) and `IDENTITY_TEXT_DETECTOR`, `LINE_READER` (`src/config/library_identity_text.py`) | one pair `PLATE_DETECTOR_MODEL`, `PLATE_READER_MODEL` in `src/config/identity_text.py` (renamed in C4); the library config imports them (removes today's duplicate pair) | C2 |
| 9 | `library_identity_text` (job kind, module stems `src/config/library_identity_text.py`, `src/routers/curation/library_identity_text.py`, `src/schemas/curation/library_identity_text.py`) | job kind `library_plates`; modules: `src/config/library_plates.py`; router `library_plate_text.py`; schema `library_plate_text.py` | C4 |
| 10 | `identity_text_boxes`, `identity_text_read` (analyser kinds), `READ_ANALYSER = 'identity_text_read'` | `plate_boxes`, `plate_read`, `'plate_read'` | C4 |
| 11 | `IDENTITY_TEXT_READ_MIN_PX`, `IDENTITY_TEXT_VEHICLE_MIN_PX`, `IDENTITY_TEXT_DUPLICATE_IOU`, `IDENTITY_TEXT_IN_VEHICLE_MIN`, `IDENTITY_TEXT_DETECTOR_FLOOR` | `PLATE_READ_MIN_PX`, `PLATE_VEHICLE_MIN_PX`, `PLATE_DUPLICATE_IOU`, `PLATE_IN_VEHICLE_MIN`, `PLATE_DETECTOR_FLOOR` | C4 |
| 12 | `OP_IDENTITY_TEXT_MAX_MODE`, CLI word `identity-text`, `cmd_identity_text`, `scripts/purge_identity_text.py`, `op-purge-identity-text` | `OP_PLATE_TEXT_MAX_MODE`, `plate-text`, `cmd_plate_text`, `scripts/purge_plate_text.py`, `op-purge-plate-text` | C5 (C4 must leave these untouched) |
| 13 | generic `identity_text` / `IDENTITY_TEXT` / `IdentityText` / `identityText` / `identity-text` / `identity text` / `Identity Text` | `plate_text` / `PLATE_TEXT` / `PlateText` / `plateText` / `plate-text` / `plate text` / `Plate Text` | C4 |
| 14 | UI copy "Text on objects", "text on an object", "Plate and sign text on objects" | "Plate text", "plate text", "Plate text" (hand edit, not regex) | C4 |

Row 13 covers, among others: `IdentityTextMode`/`IDENTITY_TEXT_MODES`/`MODES`, `IdentityTextPolicy` (SQLAlchemy
model and pydantic schema), `IdentityTextPolicyUpdate`, `IdentityTextOffError`, `IdentityTextNotMarkedError`,
`IdentityTextPurgeRefusedError`, `IdentityTextErrorDetail`, `IdentityTextWord(s)`, `IdentityTextReading`,
`PhotoIdentityText`, `PhotoIdentityTextReadings`, `IdentityTextGroup(s)`, `IdentityTextStatus`,
`IdentityTextPurge`, `IdentityTextEstimate`, `IdentityTextDraw`, `IdentityTextCorrection`,
`IdentityTextUnavailableReason`, `IdentityTextState`, `identity_text_ceiling`, `identity_text_status_of`,
`identity_text_searchable`, `marks_identity_text`, `active_profile_marks_identity_text`,
`require_identity_text_admitted`, `redact_identity_text`, `erase_identity_text`, `with_identity_text`,
`include_identity_text`, `identity_texts`, `IDENTITY_TEXTS_MAX`, `IDENTITY_TEXT_TABLES`, `IDENTITY_TEXT_WEIGHT`,
`IDENTITY_TEXT_PURGE_SWEEP`, `IDENTITY_TEXT_RETENTION`, `IDENTITY_TEXT_PURGE_INTERVAL_S`,
`IDENTITY_TEXT_RETENTION_AT`, `IDENTITY_TEXT_FILENAME`, `render_identity_text_lines`, `write_identity_text`,
`LINKED_IDENTITY_TEXT`, `SECTION_IDENTITY_TEXT`, `runner.IDENTITY_TEXT`, the TS functions
`getIdentityTextWords`, `getIdentityTextPolicy`, `putIdentityTextPolicy`, `listIdentityTextGroups`, and test ids
`identity-text-*`.

### 2.2 File and directory renames (`git mv`)

| Old | New | Commit |
|---|---|---|
| `models/identity_text_detector/` (`config.pbtxt` `name:` too) | `models/plate_detector/` | C2 |
| `models/identity_text_reader/` | `models/plate_reader/` | C2 |
| `engine/crates/frame_engine/src/models/identity_text.rs` | `.../models/plate_reader.rs` | C2 |
| `export/identity_text_source.py` | `export/plate_reader_source.py` | C2 |
| `export/weights/identity_text.py`, `export/weights/identity_text_numpy.py` | `export/weights/plate_reader.py`, `export/weights/plate_reader_numpy.py` | C2 |
| `tests/export/identity_text_tiny.py`, `test_identity_text_source.py`, `test_identity_text_converter.py` | `plate_reader_tiny.py`, `test_plate_reader_source.py`, `test_plate_reader_converter.py` | C2 |
| `tests/installer/test_identity_text_group.py`, `test_identity_text_detector_group.py` | `test_plate_reader_group.py`, `test_plate_detector_group.py` | C2 |
| `scripts/research/identity_text/` | `scripts/research/plates/` | C2 |
| `tests/research_scripts/test_identity_text.py` | `tests/research_scripts/test_plates.py` | C2 |
| `scripts/bench/library_eval_identity_text.py` | `scripts/bench/library_eval_plate_text.py` | C4 |
| `src/config/identity_text.py` | `src/config/plate_text.py` | C4 |
| `src/config/library_identity_text.py` | `src/config/library_plates.py` | C4 |
| `src/services/curation/identity_text_{mode,policy,purge,scrub,gate,groups,words}.py` | `plate_text_{...}.py` | C4 |
| `src/services/library/identity_text.py` | `src/services/library/plate_readings.py` | C4 |
| `src/services/library/identity_text_{pass,job}.py` | `plate_pass.py`, `plate_job.py` | C4 |
| `src/services/library/identity_text_{remove,estimate,filter}.py` | `plate_text_{remove,estimate,filter}.py` | C4 |
| `src/services/periodic/identity_text_{purge,retention}.py` | `plate_text_{purge,retention}.py` | C4 |
| `src/db/repos/identity_text_{policies,purge,groups,claims}.py` | `plate_text_{...}.py` | C4 |
| `src/db/repos/library_identity_text_{reads,estimate}.py` | `library_plate_{reads,estimate}.py` | C4 |
| `src/db/queries/library_filter/identity_text.py` | `.../plate_text.py` | C4 |
| `src/routers/curation/identity_text.py`, `identity_text_policy.py`, `library_identity_text.py` | `plate_text.py`, `plate_text_policy.py`, `library_plate_text.py` | C4 |
| `src/schemas/curation/library_identity_text.py`, `library_photo_identity_text.py` | `library_plate_text.py`, `library_photo_plate_text.py` | C4 |
| `tests/**/test_identity_text_*.py`, `tests/_identity_text_library.py`, `tests/db/_identity_text_world.py`, `tests/library/test_library_identity_text_reads.py`, `tests/schemas/test_library_identity_text_wire.py`, `tests/curation/test_export_identity_text.py` | `test_plate_text_*.py` (same rule), `tests/_plate_text_library.py`, `tests/db/_plate_text_world.py`, `test_library_plate_reads.py`, `test_library_plate_text_wire.py`, `test_export_plate_text.py` | C4 |
| `tests/db/test_identity_text_library_migration.py`, `tests/storage/test_identity_text_library_schema_offline.py`, `tests/storage/test_identity_text_count_offline.py` (they test released revisions 0058/0059) | `tests/db/test_migration_0058_library_plates.py`, `tests/storage/test_migration_0058_schema_offline.py`, `tests/storage/test_migration_0059_count_offline.py`; their revision-id strings stay | C4 |
| `tests/config/test_identity_text_ceiling.py`, `tests/installer/test_cli_identity_text.py`, `tests/scripts/test_purge_identity_text.py`, `tests/scripts/test_identity_text_eval.py` | `test_plate_text_ceiling.py`, `test_cli_plate_text.py`, `test_purge_plate_text.py`, `test_plate_text_eval.py` | C5 (eval: C4) |
| `scripts/purge_identity_text.py` | `scripts/purge_plate_text.py` | C5 |
| `frontend/src/lib/api_identityText.ts` (+`.test.ts`) | `frontend/src/lib/api_plateText.ts` (+`.test.ts`) | C4 |
| `frontend/src/lib/identityText/` | `frontend/src/lib/plateText/` | C4 |
| `frontend/src/lib/components/identityText/` (with `IdentityTextReading.svelte` + test) | `frontend/src/lib/components/plateText/` (`PlateTextReading.svelte`) | C4 |
| `frontend/src/routes/p/[project]/identity_text/` (`identityTextLayout.test.ts`) | `frontend/src/routes/p/[project]/plate_text/` (`plateTextLayout.test.ts`) | C4 |
| `frontend/e2e/audit/identity_text_views.py`, `e2e/stubbed/test_identity_text.py`, `test_identity_text_search.py`, `e2e/stubbed/library/identity_text_stub.py` | `plate_text_views.py`, `test_plate_text.py`, `test_plate_text_search.py`, `plate_text_stub.py` | C4 |
| `docs/research/identity_text_eval.md`, `docs/research/identity_text_detector_eval.md` | `docs/research/plate_reading_eval.md`, `docs/research/plate_detector_eval.md` | C6 |

Name collisions checked: none of the new paths exists at `f530699708` (`frontend/src/lib/api_libraryPlates.ts`,
`src/domain/typed_plate_text.py` and the `library/plates/` components keep their names).

### 2.3 Wire (routes, fields, codes): all C4, `make contracts` in the same commit

| Old | New |
|---|---|
| `GET/PUT /curation/projects/{project}/identity_text/policy` | `/curation/projects/{project}/plate_text/policy` |
| `GET .../identity_text/groups`, `GET .../identity_text/words` | `.../plate_text/groups`, `.../plate_text/words` |
| `GET .../library/identity_text/estimate`, `POST .../library/identity_text/purge` | `.../library/plate_text/estimate`, `.../library/plate_text/purge` |
| `GET/POST .../library/photos/{image_id}/identity_text`, `PUT/DELETE .../identity_text/{box_id}` | `.../library/photos/{image_id}/plate_text`, `.../plate_text/{box_id}` |
| fields `identity_text`, `identity_text_match`, `identity_text_to_check` (library filter, `PhotoDetail.identity_text`, `SharedPhotoDetail.identity_text`) | `plate_text`, `plate_text_match`, `plate_text_to_check` |
| `identity_text_mode`, `identity_text_available`, `identity_text_unavailable_reason` (`LibrarySettings`, capabilities) | `plate_text_mode`, `plate_text_available`, `plate_text_unavailable_reason` |
| capability key and `LinkedSwitch.key`/`section` `identity_text` | `plate_text` |
| export option `include_identity_text`, file `identity_text.jsonl`, manifest key | `include_plate_text`, `plate_text.jsonl` |
| region profile field `identity_text` (and example comment key `_identity_text_comment`) | `plate_text` (`_plate_text_comment`) |
| error codes `identity_text_off`, `_mode_above_ceiling`, `_not_marked`, `_still_on`, `_unavailable`, `_filter_refused`, `_too_many`, `_not_off` | `plate_text_off`, `plate_text_mode_above_ceiling`, ... (same suffixes) |
| OpenAPI schemas `IdentityText*`, `PhotoIdentityText*` (14) and operation ids | `PlateText*`, `PhotoPlateText*`; operation ids regenerate |
| Rust phone contract `engine/crates/op_phone_core/src/wire_contract.rs` entry `("PhotoDetail", "identity_text", ...)` | `"plate_text"` |
| `contracts/json/job_kinds.json` kinds and lock names | regenerated: `plate_text_purge`, `library_plates`, `PLATE_TEXT_PURGE_SWEEP` = **108**, `PLATE_TEXT_RETENTION` = **112** (numbers never change) |

### 2.4 Database

| Object | Old | New | Revision |
|---|---|---|---|
| model-name values in `analysers.name`, `region_boxes.detector`, `box_state.detector`, `sum_box.detector` (see 4.1), `model_suppression_settings.model_name`, `serving_reports.model`, JSON string values in `config_revisions.body` | `identity_text_detector`, `identity_text_reader` | `plate_detector`, `plate_reader` | 0073 |
| `analysers.config_sha256` of the library read analyser | `319a75911e2ca8c79a6ce8ad86430e90726c3c0435be07d50a6a40b9aa15639a` | `2f4039fbfc1fa87beb6067f2a7cf2b58ee4ffccba9942441a0fe1e322bee81ef` | 0073 |
| table | `identity_text_policies` | `plate_text_policies` | 0074 |
| constraints | `pk_identity_text_policies`, `fk_identity_text_policies_project_id_projects`, `fk_identity_text_policies_updated_by_user_key_users`, `ck_identity_text_policies_mode`, `ck_identity_text_policies_raw_retention_days` | `pk_plate_text_policies`, `fk_plate_text_policies_project_id_projects`, `fk_plate_text_policies_updated_by_user_key_users`, `ck_plate_text_policies_mode`, `ck_plate_text_policies_raw_retention_days` | 0074 |
| trigger, RLS policy | `identity_text_policies_updated_by`, `p_identity_text_policies_project` | `plate_text_policies_updated_by`, `p_plate_text_policies_project` | 0074 |
| closed list `ck_analysers_kind` + rows | `identity_text_boxes`, `identity_text_read` | `plate_boxes`, `plate_read` | 0074 |
| `analysers.name` of the read analyser | `identity_text_read` | `plate_read` | 0074 |
| `analysis_ledger.kind` rows (primary-key column, no check) | `identity_text_boxes`, `identity_text_read` | `plate_boxes`, `plate_read` | 0074 |
| closed list `ck_privacy_purges_kind` + rows; `ck_erasure_jobs_subject_kind` + rows | `identity_text` | `plate_text` | 0074 |
| `jobs.kind` rows | `library_identity_text`, `identity_text_purge` | `library_plates`, `plate_text_purge` | 0074 |
| `jobs.params` key (export jobs) | `include_identity_text` | `include_plate_text` | 0074 |
| region profile bodies in `config_revisions.body` (kind `region_profile`) | keys `identity_text`, `_identity_text_comment` | `plate_text`, `_plate_text_comment` | 0074 |
| SQLAlchemy | `IdentityTextPolicy`, `IDENTITY_TEXT_MODES` (`src/db/models/library_advanced.py`), `ANALYSER_KINDS`, `PURGE_KINDS`, `ERASURE_SUBJECT_KINDS`, `src/db/table_use.py` key | new names and values | C4 |

Left as written (historical records, not read for decisions): `region_text_runs.params`, `privacy_purges.counts`,
`jobs.result`, finished-job `idempotency_key` strings, export `manifest.json` files already on disk.

### 2.5 Settings, CLI, install, Celery

| Old | New | Commit |
|---|---|---|
| `OP_IDENTITY_TEXT_MAX_MODE` | `OP_PLATE_TEXT_MAX_MODE`; old name in `RETIRED_ENV` (py, maps to new), `RETIRED_RENAMED_ENV` (sh, `OLD|NEW`, so the upgrade renames it in `.env`), regenerated `contracts/json/retired_env.json`; `docker-compose.yml` (4 services), `env.template` | C5 |
| `OP_INGEST_PRIMARY_IDENTITY_TEXT`, `OP_INGEST_SECONDARY_IDENTITY_TEXT` (made by `DetectionProfile.from_env` from the field name) | `..._PLATE_TEXT`; both old names retired the same way | C4 (with the field) |
| `./openprocessor identity-text purge --project SLUG [--dry-run\|--yes]` | `./openprocessor plate-text purge ...` (`openprocessor` dispatch, `scripts/lib/cli_core.sh` help and `cmd_plate_text`, `Dockerfile` COPY, `pyproject.toml` per-file ignore, `CLAUDE.md` CLI list) | C5 |
| install groups `identity_text_detector`, `identity_text`; steps `identity_text_detector_weights`, `identity_text_weights` | groups `plate_detector`, `plate_reader`; steps `plate_detector_weights`, `plate_reader_weights` (`MODEL_SETUP_ALL_GROUPS`, `model_setup_group_models`, `_ms_run_group_steps`, `COMPOSE_USER_SUPPLIED_MODELS`) | C2 |
| supplied source `<model cache>/pytorch_models/identity_text_detector/identity_text_detector.{pt,onnx}` | `<model cache>/pytorch_models/plate_detector/plate_detector.{pt,onnx}` | C2 (upgrade: C3) |
| default `OP_MODEL_PRELOAD` tokens in `docker-compose.yml`, `docker/test/compose.real-engine.yml` | `plate_detector`, `plate_reader` | C2 |
| Celery `op.periodic.identity_text_purge`, `op.periodic.identity_text_retention`, beat keys, `*_tick` functions, `src/config/task_routes/periodic.py` | `op.periodic.plate_text_purge`, `op.periodic.plate_text_retention` | C4 |

No Prometheus metric carries the old name (checked).

## 3. What must NOT change

| Path | Why |
|---|---|
| `src/db/migrations/versions/0019h_drop_core_globals.py`, `0058_identity_text_library.py`, `0059_identity_text_count.py`, `0060_triton_model_residency.py` (`down_revision`), `0067_plate_search_weight.py` | released revisions (0.7.0 shipped through them); revision ids are stored in every install's `alembic_version` |
| `src/db/migrations/schema_0019/`, `schema_0036/`, `schema_0058/`, `schema_0059/`, `schema_0067/` | frozen helpers of released revisions; their old literals are what ran |
| `src/db/migrations/schema_0020/tables.py` | frozen, **except** the one import fix of owner question 2 |
| `src/db/migrations/released_revisions.txt` | only the lines `released_revisions.py` prints after the question-2 fix |
| `CHANGELOG.md` sections `[0.7.0]` and older | past entries; only `[Unreleased]` changes |
| `docs/design/v070_rebuild/**`, `docs/design/plate_reading_plan.md`, `cluster_search_makemodel_plan.md`, `deployment_profiles_plan.md`, `copy_text_ocr_v2_plan.md`, `code_cleanup_plan.md`, `changed_file_same_photo_plan.md` | finished plans: a record of what was planned under the names of the time. Exception: a markdown link or cited path the checkers fail on is updated. |
| raw output quoted in research reports (log lines, JSON excerpts, table cells copied from a run artifact) | editing them would falsify the record (section 7, C6) |
| advisory-lock numbers 108 and 112 | a running old worker and a new one must still exclude each other |
| `examples/region_profiles/license_plate.json` file name | public example name; only its values change |

New files that must spell the old names (the migration tables): `src/db/migrations/versions/0073_plate_model_names.py`,
`0074_plate_text_names.py`, `schema_0073/`, `schema_0074/`, their tests, `src/config/retired_env.py`,
`scripts/lib/retired_env.sh`, `contracts/json/retired_env.json`, `scripts/lib/model_renames.sh` and its test.

## 4. The two revisions

Both follow the repo pattern `versions/00NN_name.py` + `schema_00NN/{__init__,changes,apply}.py`, frozen literal lists
(never import a live constant whose value may change), upgrade and downgrade, idempotent on rerun. Set
`tests/db/_schema_head.py` `HEAD = '0074_plate_text_names'`. If `int/v080` gained an `0073` before merge, the
coordinator renumbers both.

### 4.1 `0073_plate_model_names` (C2, data only, no DDL)

1. `RENAMED = (('identity_text_detector', 'plate_detector'), ('identity_text_reader', 'plate_reader'))`.
2. `analysers`: inside the transaction, as the owner role, `ALTER TABLE analysers DISABLE TRIGGER analysers_immutable`;
   `UPDATE analysers SET name = new WHERE name = old` for both pairs; then the read-analyser hash:
   `UPDATE analysers SET config_sha256 = NEW_READ_SHA WHERE kind = 'identity_text_read' AND config_sha256 = OLD_READ_SHA`;
   `ENABLE TRIGGER`. `schema_0073/changes.py` holds `READ_PARAMS_OLD` as a literal dict (the JSON below), builds
   `READ_PARAMS_NEW` by replacing `readers.line[0]`, and computes both hashes with its own copy of the canonical
   JSON rule (`json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True)` + SHA-256). Pre-rename value,
   printed at `f530699708` by `read_params(LIBRARY_PLATE_PROFILE, line_reader_installed=True)`:
   `{"boxes_per_photo":16,"read_min_px":32,"readers":{"line":["identity_text_reader","1"],"ocr":["paddleocr_rec_trt_uint8","1"]},"rules":{"text_border_margin":0.08,"text_charset":"[A-Z0-9]","text_confident_char_min":0.0,"text_confusables":{},"text_crop_margin":0.0,"text_crop_min_height":56,"text_format":"","text_hint_aspect_max":7.0,"text_hint_aspect_min":1.5,"text_hint_enabled":true,"text_hint_len_max":10,"text_hint_len_min":4,"text_hint_rec_floor":0.7,"text_hint_require_letters_and_digits":false,"text_join":"","text_len_max":10,"text_len_min":2,"text_min_confidence":0.6,"text_min_height_ratio":0.6,"text_pattern":"[A-Z0-9 -]{2,}","text_placeholders":["NO PLATE","NOPLATE"],"text_reader":"ocr","text_recognizer":"pair","text_reject_sequences":true,"text_stopwords":[],"text_uppercase":true,"text_vote_basis":"capture_window","text_vote_method":"off","text_vote_min_frames":2,"text_vote_window_s":5.0}}`
   (old hash `319a7591...639a`, new `2f4039fb...81ef`; the `line_reader_installed=False` variant has no model name and
   keeps its hash `0826e106...e65e`). Without this remap every stored plate box of the owner's library would be read
   again. The box analyser's parameters hold no model name (only its `name` column changes), so nothing is
   searched again.
3. `region_boxes.detector` and `box_state.detector`: `UPDATE ... SET detector = new WHERE detector = old`, in
   `item_key` ranges as the owner role, one statement per range (the 0072 pattern). Then read how the summary
   triggers of `sum_box` (`src/db/models/summaries.py`) treat an `UPDATE OF detector`: if they move the counts,
   do nothing more; if not, `UPDATE sum_box SET detector = new WHERE detector = old` (and the same for the second
   summary table with a `detector` column, `summaries.py:144`). State which in the module docstring.
4. `model_suppression_settings.model_name`, `serving_reports.model`: plain `UPDATE` (a person's suppression change
   for the plate detector must survive).
5. `config_revisions.body`: for each row whose body text contains an old name (`body::text LIKE '%identity_text_%'`),
   replace every JSON *string value* equal to an old name (walk the JSON in Python, as 0069 does), recompute
   `body_sha256` with `src.db.repos.config_base.body_sha256` (0069 precedent), trigger `config_revisions_immutable`
   disabled for the statement.
6. Before writing, `rg -n "identity_text_detector|identity_text_reader" src/services src/db` for any other stored
   use (for example the promoted-model table `models.name`, `src/db/models/training.py`); add a statement for each
   hit, or say in the docstring why it is not stored.
7. Downgrade: the same steps with the pairs reversed.

Tests: `tests/storage/test_plate_model_names_offline.py` (no DB): the frozen dicts hash to the two constants, differ
only in `readers.line[0]`, every statement names a frozen table, the downgrade is the mirror. Seen red first (write
it before `schema_0073`). Lane proof, recorded in the commit body, not committed:
`config_sha256(read_params(LIBRARY_PLATE_PROFILE, line_reader_installed=True)) == NEW_READ_SHA` after the C2 rename.
`tests/db/test_plate_model_names_migration.py` (marker `db`, pending wave): seed rows at 0072, upgrade, assert every
column above, the analyser ids unchanged, downgrade restores.

### 4.2 `0074_plate_text_names` (C4)

1. `ALTER TABLE identity_text_policies RENAME TO plate_text_policies`; five `RENAME CONSTRAINT` (2.4);
   `ALTER TRIGGER identity_text_policies_updated_by ON plate_text_policies RENAME TO plate_text_policies_updated_by`;
   `ALTER POLICY p_identity_text_policies_project ON plate_text_policies RENAME TO p_plate_text_policies_project`.
   Grants, `FORCE ROW LEVEL SECURITY` and the primary-key index follow the rename (renaming the constraint renames
   its index).
2. Closed lists with `swap_check` (`schema_0051/changes.py`): drop the check, update the rows, add the new check
   `NOT VALID`, validate. Lists frozen in `schema_0074/changes.py` as the full old and new tuples of
   `ANALYSER_KINDS`, `PURGE_KINDS`, `ERASURE_SUBJECT_KINDS` (copy today's values; do not import). `analysers` rows
   need `analysers_immutable` disabled for the update; also `UPDATE analysers SET name = 'plate_read' WHERE name =
   'identity_text_read'`.
3. `analysis_ledger.kind`: key ranges of `photo_key`, owner role, idempotent (0072 pattern).
4. `jobs`: `UPDATE jobs SET kind = ...` for both kinds (every row, so the jobs screen reads history with known
   kinds); `UPDATE jobs SET params = (params - 'include_identity_text') || jsonb_build_object('include_plate_text',
   params -> 'include_identity_text') WHERE params ? 'include_identity_text'`.
5. `config_revisions.body` of `region_profile` documents: rename the keys `identity_text` and
   `_identity_text_comment`, recompute `body_sha256` (as 4.1 step 5).
6. Downgrade mirrors every step.

Tests: `tests/storage/test_plate_text_names_offline.py` (statement text, frozen lists equal the live
`src/db/models` lists after C4 for the new side and today's for the old side), red first.
`tests/db/test_plate_text_names_migration.py` (pending wave): upgrade/downgrade with seeded rows, RLS still scopes
`plate_text_policies` (run as `op_app`, `tests/db/_app_plan.py`), drift check clean.

**Released revision 0020 imports a renamed name.** `src/db/migrations/schema_0020/tables.py` imports
`IDENTITY_TEXT_MODES` from `src/db/models/library_advanced.py`. Renaming the live constant breaks that import. The
fix (owner question 2) replaces the import with a local literal `IDENTITY_TEXT_MODES: Final = ('off', 'raw')` in
`schema_0020/tables.py` (the SQL it emits is byte-identical), then `scripts/db/released_revisions.py --check`
lists every released revision whose checksum covers that module; regenerate exactly those lines with
`released_revisions.py <revision>`. Proof in the commit body: the `CREATE TABLE` text of `IDENTITY_TEXT_POLICIES`
rendered by `schema_0010.ddl` before and after is identical. The other live constants imported by released
revisions (`PURGE_KINDS` in `0004`/`schema_0019`, `ERASURE_SUBJECT_KINDS` in `0019h`, `ANALYSER_KINDS` in
`schema_0037`) keep their names; only their values change, which the checksum by design does not see and 0074
swaps at head. Check after C4: `.venv/bin/python -c "import importlib, pkgutil, src.db.migrations as m;
[importlib.import_module(n) for _, n, _ in pkgutil.walk_packages(m.__path__, m.__name__ + '.')]"` imports cleanly.

## 5. Upgrade of an existing install (C3)

**Recommendation: a one-time migration step, not a clean break.** Without it, `models install` finds no supplied
detector at the new path, skips the group with a warning and the install goes on: plate finding silently turns
off and the owner's detector looks lost. The repo already has this kind of step for 0.8.0 (`migrate_retired_env`);
it moves data once and never makes an old name work at runtime, so it is not a shim. It is deleted with the other
0.8.0 upgrade code in the release after next.

`scripts/lib/model_renames.sh` (new, sourced by `setup-openprocessor.sh` next to `retired_env.sh`), called right after
`migrate_retired_env` in both the dry-run and the real branch (around line 4570), before the preflight seed:

| Step | Rule |
|---|---|
| table | `RENAMED_MODELS=("identity_text_detector\|plate_detector" "identity_text_reader\|plate_reader")` |
| supplied source in the model cache | for each `<cache>/pytorch_models/OLD/OLD.{pt,onnx}`: if `NEW/NEW.<ext>` is absent, `mkdir -p` + `cp -p`, then compare SHA-256 and fail on a mismatch; if present and equal, nothing; if present and different, refuse naming both paths. **Copy, never move or delete**: the cache may be shared with an install not yet upgraded, the file is small, and it is the owner's irreplaceable model. Print where the old copy stays. |
| converted model in the install | if `models/OLD/1/` exists and `models/NEW/1/` does not, `mv models/OLD/1 models/NEW/1` (mkdir NEW first); then remove only the seed files `config.pbtxt`, `labels.txt`, `MODEL_VERSION` from `models/OLD` and `rmdir` it; anything else left there is reported and kept. Both version dirs present: refuse with the two paths. The next `models install` verifies the manifest and converts again when it does not match (the reader's converter name changes, so the reader is converted again from its public source). |
| `.env` | in `OP_MODEL_PRELOAD`, replace the whole tokens OLD with NEW; same backup rule as `migrate_retired_env` (`.env.pre-0.8.0`, mode 600, first one kept) |
| dry run | prints each action, changes nothing |
| rerun | no-op |

Test: `tests/installer/test_model_renames.py` (tmp dirs, no Docker): copy and hash check, refusal on a different
target, version-dir move, seed files removed and dir kept when it holds other files, preload rewrite, dry run,
rerun. Red first.

## 6. Naming scans (C1)

`scripts/codegen/check_naming_leaks.py` Scan B, today
`gemma|lpr|nanov11|sam_worker|sam_drain|segment_plate|Sam3Client|SAM3_(URL|URLS|HTTPX|SKIP)|v6|plates?_|hdd_source|license plate`:

| Term | Keep or drop | Reason |
|---|---|---|
| `lpr`, `nanov11`, `plates?_`, `license[ _-]?plate`, `segment_plate` | **drop** | owner, 11 Dec: plate words are public product words; the new model names are `plate_*` |
| `gemma` | keep | design guard: the VLM is chosen from the catalog, generic code must not hardcode one model |
| `sam_worker`, `sam_drain`, `Sam3Client`, `SAM3_*` | keep | retired names of the old segmenter worker; guards against bringing them back |
| `v6` | keep | guards the retired `v6_*` classifier vocabulary; not a plate word (noisy, but out of this scope) |
| `hdd_source` | keep | retired query parameter |
| Scan A (company names, initials, private hosts and paths), Scan C (private class registry), Scan D (owner LAN address) | keep | private |

Then delete every allowlist entry the scan reports unused (it fails on unused entries; the whole-file entry for this
plan, added with it, stays because the plan still spells `gemma` and `v6`), and fix the comment lines in
`naming_leak_allowlist.txt` (around lines 23, 78, 87-92) and the docstring. `tests/test_naming_leaks.py`: switch the
domain-vocabulary examples from `license_plate` to `hdd_source`; add a test that `plate_detector`, `lpr`, `nanov11`
and "license plate" are not hits while `gemma` still is (red before the edit).

`frontend/src/lib/domainNeutral.scan.test.ts` (owner question 3): drop `plate` and `lpr` from `DOMAIN_PATTERN`
(plates are a built-in feature since 6 Dec, like faces), delete `PLATE_FEATURE_FILES`, keep `VEHICLE_DOMAIN_PATTERN`,
and keep in `ALLOWED` only the files its "still needs its entry" test demands; delete the comment about neutral
`identity_text_*` identifiers.

## 7. Commits

Each commit: hooks on, conventional message, cite the docs read in the body, tree green at that commit.

| # | Message | Files | Verification (all light, in the lane) |
|---|---|---|---|
| C1 | `chore(codegen): stop treating plate, LPR and license plate words as leaks` | section 6 files; `.pre-commit-config.yaml` and `CONTRIBUTING.md` lines that describe the `plate_*` rule; `scripts/README.md` if it does | `check_naming_leaks.py` exit 0; `pytest tests/test_naming_leaks.py`; `cd frontend && npx vitest run src/lib/domainNeutral.scan.test.ts` |
| C2 | `refactor(models): name the plate models plate_detector and plate_reader` | rows 1-8 of 2.1 and the C2 rows of 2.2 and 2.5: `models/`, `engine/crates/frame_engine` (`models/{mod,families}.rs`, `trt/needed.rs` `USER_SUPPLIED`, `trt/needed/tests.rs`, `front/tensor/families_tests.rs`, `models/tests/family.rs`, `tests/repository_configs.rs`, `tests/permodel_timing_device.rs`, `tests/trt_rows_fp16_device.rs`, `branches/ocr/slots.rs`), `engine/crates/vit_rs` (README, `src/cct/*.rs` comments, `tests/fixtures/make_cct_fixtures.py`, `tiny_cct/model.json` `converter.name`), `export/` (`model_sources.py`, `trt/sources/plate.py`, README), every Python literal of the two names (`src/config/identity_text.py`, `src/config/library_identity_text.py`, `src/services/system_capabilities.py`, `src/services/training/builtin_engines.py`, `src/services/curation/identity_text_words.py` help text), `examples/region_profiles/license_plate.json` values, `tests/_region_profile_fixture.py`, `scripts/lib/{model_groups,model_setup,config,compose_files,install_summary,cli_core}.sh`, `scripts/setup.sh`, compose preload defaults, `deploy/cloud/model-licences.tsv` and the two `user-data`/`vendor-data` copies, `scripts/codegen/frame_engine_{trt_goldens,contract}.py` + regenerated `engines_needed_cases.json`, `scripts/research/plates/`, `scripts/bench`, `scripts/validation`, the C2 tests, the docs lines naming the models, groups and source path (`INSTALLATION.md`, `docs/OCR.md`, `export/README.md`, `ATTRIBUTION.md`, the `[Unreleased]` bullet in `CHANGELOG.md`), revision 0073 + tests, `make contracts` (`frame_engine_v1.json`) | `CARGO_TARGET_DIR=/mnt/nvm/scratch/op-cargo/v8-plate-names CARGO_BUILD_JOBS=6 nice -n 10 cargo fmt/clippy -D warnings/test --locked -p frame_engine -p vit_rs` (device tests compile only); pytest `tests/export tests/installer/test_plate_*_group.py tests/installer/test_compose_model_preload.py tests/research_scripts tests/test_committed_model_configs.py tests/test_plan_models_region.py tests/curation/test_plate_example_profile.py tests/test_example_region_profiles.py tests/storage/test_plate_model_names_offline.py`; `make contracts-check PYTHON=.venv/bin/python`; the hash lane proof; `rg -n 'identity_text_(detector\|reader)'` hits only frozen paths, 0073 and `CHANGELOG` past sections |
| C3 | `feat(installer): carry the plate model files and preload names over on upgrade` | `scripts/lib/model_renames.sh`, `setup-openprocessor.sh` (source + two calls), `tests/installer/test_model_renames.py`, `tests/installer/test_static.py` if it pins the sourced list | `pytest tests/installer/test_model_renames.py tests/installer/test_static.py`; shellcheck hook |
| C4 | `refactor(plates): rename the identity text feature to plate text` | rows 9-11, 13, 14 of 2.1; C4 rows of 2.2; all of 2.3; 2.4 C4 rows; revision 0074 + tests; `schema_0020/tables.py` import fix and the regenerated `released_revisions.txt` lines (owner question 2); `tests/db/_schema_head.py`; the ingest-profile env retirements; Celery names; `src/core/logging.py`; `src/db/table_use.py`; `src/app/factory.py`; the whole frontend (types, routes folder, `projectPaths.ts` section and label, components, stores, URL keys in `libraryUrl.ts`, test ids, e2e); `engine/crates/op_phone_core/src/wire_contract.rs`; `make contracts` output; the docs that name routes, fields or error codes (`docs/CURATION.md`, `SECURITY.md`, `docs/design/curation_api_contract.md`, `docs-site/docs/guides/plate-text.mdx`, `docs-site/docs/developer-guide/plate-text-dev.mdx`, `README.md` if it lists them) because `check_docs_vs_code.py` fails on a route that does not exist. Leave every row-12 token untouched. One commit: the token is shared by DB, wire, frontend and docs, so any split leaves svelte-check or the docs check red. | pytest `-m 'not live and not families and not db and not native and not differential' -n 8 --no-cov` on the touched dirs only: `tests/curation tests/library tests/services tests/periodic tests/schemas tests/storage tests/scripts tests/erasure tests/sharing tests/domain tests/core tests/config tests/codegen tests/test_no_legacy_region_scalars.py`; `make contracts-check`; `scripts/docs/check_docs_vs_code.py`; `scripts/codegen/check_us_spelling.py`; `scripts/codegen/check_cited_paths.py`; `scripts/db/released_revisions.py --check`; the migration import check of section 4; `cargo test --locked -p op_phone_core`; frontend hooks (prettier, eslint, knip, svelte-check) + `npx vitest run` on the changed test files (`git diff --name-only HEAD~ -- frontend \| rg 'test\.ts$'`); mypy hook on touched files; `rg -n -i 'identity_text\|identity-text\|identitytext\|identity text'` outside section 3 shows only row-12 tokens |
| C5 | `refactor(cli): plate-text purge and OP_PLATE_TEXT_MAX_MODE` | row 12 and the C5 rows of 2.2 and 2.5: `src/config/plate_text.py` `CEILING_ENV`, `src/config/retired_env.py`, `scripts/lib/retired_env.sh`, `contracts/json/retired_env.json` (`make contracts`), `docker-compose.yml`, `env.template`, `openprocessor`, `scripts/lib/cli_core.sh`, `scripts/purge_plate_text.py`, `Dockerfile`, `pyproject.toml`, `CLAUDE.md`, `INSTALLATION.md`, `SECURITY.md`, `docs/CURATION.md`, docs-site pages naming the variable or the command, their tests | pytest `tests/installer/test_cli_plate_text.py tests/config/test_plate_text_ceiling.py tests/scripts/test_purge_plate_text.py tests/installer/test_retired_cropwright_env.py tests/compose` + the retired-env tests (`rg -l retired_env tests`); `make contracts-check`; docs check |
| C6 | `docs(plates): plate names in the docs, research reports and changelog` | `docs/research/plate_reading_eval.md`, `docs/research/plate_detector_eval.md` (renamed; prose, paths and commands updated, quoted raw output untouched, one dated line at the top: "Names updated 11 Dec 2026: `identity_text_*` became `plate_*`; the runs used the old names; no number changed"), `docs/research/README.md` and the other research notes with a mention (same rule), every code comment citing the two old report paths, `docs/WHITEPAPER.md`, `docs/design/README.md`, live plans `docs/design/v080_rust/{00_plan,01_lane_cards,02_sources,07_deployment_layouts_plan,09_tensorrt_executor_plan,10_selectable_pipeline_plan}.md`, remaining `docs-site/docs` pages, `[Unreleased]` bullet in `CHANGELOG.md` (what was renamed, the upgrade step, the retired variables) | `check_docs_vs_code.py`, `check_cited_paths.py`, `check_us_spelling.py`, `check_naming_leaks.py`; the final gate below |

### Final gate (end of C6)

```bash
rg -l -i 'identity_text|identity-text|identitytext|identity text' \
  -g '!src/db/migrations/versions/0019h_drop_core_globals.py' -g '!src/db/migrations/versions/0058_*' \
  -g '!src/db/migrations/versions/0059_*' -g '!src/db/migrations/versions/0060_*' -g '!src/db/migrations/versions/0067_*' \
  -g '!src/db/migrations/versions/0073_*' -g '!src/db/migrations/versions/0074_*' \
  -g '!src/db/migrations/schema_00{19,20,36,58,59,67,73,74}/**' -g '!src/db/migrations/released_revisions.txt' \
  -g '!tests/db/test_migration_0058_*' -g '!tests/storage/test_migration_005*' -g '!tests/**/test_plate_*_migration.py' \
  -g '!tests/storage/test_plate_*_offline.py' -g '!src/config/retired_env.py' -g '!scripts/lib/retired_env.sh' \
  -g '!contracts/json/retired_env.json' -g '!scripts/lib/model_renames.sh' -g '!tests/installer/test_model_renames.py' \
  -g '!tests/**/test_retired*' -g '!CHANGELOG.md' -g '!docs/design/v070_rebuild/**' \
  -g '!docs/design/{plate_reading_plan,cluster_search_makemodel_plan,deployment_profiles_plan,copy_text_ocr_v2_plan,code_cleanup_plan,changed_file_same_photo_plan}.md' \
  -g '!docs/design/v080_rust/plate_names_rename_plan.md' -g '!docs/research/*.md' \
  -g '!engine/crates/op_db/schema/head.sql'
```

must print nothing. Then `rg -n -i 'identity' CHANGELOG.md` shows hits only in `[0.7.0]` and older plus the new
rename bullet, and `rg -n -i 'identity.?text' docs/research` shows only the dated notes and quoted raw output.
`engine/crates/op_db/schema/head.sql` is regenerated in the wave (below), never by hand.

## 8. Owed wave rows (coordinator, after merge)

| Row | What it proves |
|---|---|
| Offline suite, `--all-files` pre-commit and pre-push on the merged tree | nothing outside the touched dirs broke |
| DB tier: `tests/db` (migrations up/down/drift and one head, `test_plate_*_migration.py`, the plate text plan tests as `op_app`, RLS) | 0073/0074 on PostgreSQL 18 |
| Discovery query on a copy of the op-cmp database after upgrade: every `text`/`jsonb` column searched for `identity_text`; hits only in the historical columns of 2.4 | no stored name was missed |
| `scripts/codegen/dump_schema.py --compose-project <harness>` writes `engine/crates/op_db/schema/head.sql` at `0074_plate_text_names`; `cargo test -p op_db` DB tier | the Rust database tests load the new schema |
| Installer upgrade on op-cmp: install `int/v080` `f530699708` with a detector supplied at the old path and a project with policy `off` and plate readings, then upgrade to the merged branch | detector copied and converted to `models/plate_detector`, plate finding on, `.env` renamed, preload rewritten, policy kept, ledger rows `plate_boxes`/`plate_read` done, **no photo searched or read again** (analyser ids and the read hash kept), purge CLI `plate-text purge --dry-run` counts |
| Image rebuild: `api`/`ml` (purge script path), `export` (converter modules), `frame-engine` (Rust), `cropwright` | images build and start; image-vs-git audit |
| GPU rows: `frame_engine` device tests `permodel_timing_device.rs` `plate_detector`/`plate_reader`, `trt_rows_fp16_device.rs`, `tests/gpu/test_gpu_line_reader.py` | the engine loads and runs both models under the new names |
| Frontend: `npm run check`, `npm run build`, full vitest, stubbed Playwright e2e (`test_plate_text*.py`, `library/test_plates.py`), and a headed look (`DISPLAY=:11`) at the plate text screens of a workspace and the library settings | screens, routes and words work |

## 9. Owner decisions

1. **Upgrade path: one-time migration step (recommended) or clean break?** Recommended: the step of section 5
   (copies the supplied detector, never deletes it). A clean break would make every existing install lose plate
   finding silently until someone moves the file by hand.
2. **May `schema_0020/tables.py` (released revision 0020) get its one import replaced by the same literal, with the
   printed checksum lines refreshed?** Recommended yes: the SQL is byte-identical and the repo's own rule says a
   revision should hold its lists. The alternative keeps the live constant named `IDENTITY_TEXT_MODES` forever,
   an old name the rename is meant to remove.
3. **Drop `plate`/`lpr` from Cropwright's domain-neutral scan?** Recommended yes: plates are a built-in feature
   (6 Dec decision) and every renamed file would otherwise join its allow-list. Vehicle words stay scanned. If no:
   C4 adds the renamed files to `PLATE_FEATURE_FILES` instead.
4. **Region profile flag `plate_text` (recommended) or `object_text`?** It is the one name broader than plates (a
   workspace profile may mark sign text). Recommended `plate_text` for one vocabulary; `object_text` would keep a
   second name for the same mode and policy.
