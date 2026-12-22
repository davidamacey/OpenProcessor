# Upgrading from 0.7.0 to 0.8.0: what changes and who carries it

This ledger lists every change between the tag `v0.7.0` and 0.8.0 that an install of 0.7.0 meets when its owner
runs `./openprocessor upgrade`, and says for each one who carries it over:

- **A**: the upgrade does it (an installer step, a database revision or a refusal with a clear message), and a test
  proves it.
- **B**: the upgrade did not do it but can; fixed in 0.8.0 (the commit is named) or planned as a follow-up.
- **C**: a real break. Nothing the upgrade can do keeps the old behaviour; the owner is told in the changelog, the
  release notes and the docs, and the row says what to do.

The rule behind it: an owner who upgrades keeps the library, the settings, the profiles, the phones and the shares,
with no step to take, unless a row of class C says otherwise. There is no compatibility code in the app: the upgrade
moves the data, the settings and the files once.

The release acceptance run proves the class A rows on a real 0.7.0 install (`scripts/release/acceptance_run.sh
--upgrade-from v0.7.0`, phases `upgrade_seed`, `upgrade_layout`, `upgrade_carry`; the steps are in
`docs/releases/RELEASE_CHECKLIST.md`), and `tests/db/test_upgrade_from_release.py` proves the database rows.

How the upgrade runs: `./openprocessor upgrade` runs the new release's installer over the install. In order it
backs up the release files and `.env`, upgrades `.env` (`scripts/lib/retired_env.sh`, `migrate_retired_env`), carries
the plate model files over (`scripts/lib/model_renames.sh`), refuses any setting it cannot carry, plans the GPUs and
the layout, installs the model files (`model_setup_run_groups`), starts the services (the `db-migrate` service applies
the database revisions first) and checks health. Documents read: Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html), PostgreSQL 18 ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html), Keep a Changelog 1.1.0
(https://keepachangelog.com/en/1.1.0/), Docker Compose `up --remove-orphans`
(https://docs.docker.com/reference/cli/docker/compose/up/).

## Settings (`.env`)

| Change | Class | Step and test | Your action |
|---|---|---|---|
| Triton-era names renamed to the engine's names (`OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`, `OP_TRITON_IDLE_UNLOAD_S`, `OP_TRITON_MODEL_REPO`, `OP_HOME_TRITON_MEM_RESERVATION`, `TRITON_GPU_ID`, `OP_FRAME_ENGINE_REGION_MIB`, `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`) | A | `migrate_retired_env` renames each and keeps the value; the old file stays as `.env.pre-0.8.0`. `tests/installer/test_env_upgrade.py` | None |
| Settings of parts that are gone removed (Triton's address, image and ports, the Python segmenter's pool, the model-server settings of the frame engine, `OP_ONNX_ASSET_SOURCE`, the split home layout's limits and grace) | A | `migrate_retired_env` deletes them. `tests/installer/test_env_upgrade.py` | None |
| Plate text names (`OP_IDENTITY_TEXT_MAX_MODE`, `OP_INGEST_PRIMARY_IDENTITY_TEXT`, `OP_INGEST_SECONDARY_IDENTITY_TEXT`) | A | renamed to the `PLATE_TEXT` names. `tests/installer/test_env_upgrade.py`, `tests/config/test_retired_env_model_names.py` | None |
| `OP_INGEST_PRIMARY_DETECTOR_OUTPUT`, `OP_INGEST_SECONDARY_DETECTOR_OUTPUT`, `OP_TRT_BUILD_TARGET`, `OP_TRT_WORKSPACE_GB` | B, fixed | The app refuses each at start, but the installer left them, so the new containers stopped after the upgrade. The upgrade now removes them. `tests/installer/test_env_upgrade.py`; `test_every_name_retired_since_v070_is_carried_or_refused_by_the_upgrade` there holds the rule for every name retired since | None |
| Region profile (`OP_REGION_PROFILE_PATH`, `OP_REGION_DETECTION_<FIELD>`), item text (`OP_ITEM_TEXT_ENABLED`, `OP_ITEM_TEXT_MIN_CONFIDENCE`) and prompt packs (`OP_PROMPT_PACK_PATH`, `OP_PROMPT_PACK_PATHS`) | A | The `db-migrate` step runs `python -m src.services.settings_import` over the moved values; every project is read first and nothing is written if any value is refused. The profile becomes a region profile document under the name 0.7.0 stamped its results with (the file's name, `OP_REGION_DETECTION_NAME`, or `region`; `deployment-default` when that is no name a document can take or another document of that name holds other values), activated in each project that never activated a profile, so the region results made in 0.7.0 are not marked stale. A project with its own active profile gets the item text values in a new revision of it (a profile that already has the keys is never changed), and a project that activated the environment profile by name gets the imported body. A project whose profile axis was switched off stays off. Each pack file becomes a pack document, and the `OP_PROMPT_PACK_PATH` pack is activated where no pack is active (0.7.0 read "off" like "never activated"). An existing document or activation is never overwritten and a rerun writes nothing. Refused, with the variable named and no value printed: `OP_REGION_PROFILE` by name alone (only startup code registered such a profile), a value a profile document refuses (out of range), a file that cannot be read where the import runs (`db-migrate` mounts `./data` and has `/app/examples`), a pack whose name a document cannot take (a built-in or reserved name), item text that differs from the default when no project has a profile to hold it, and a document of the chosen name that holds other contents. `tests/profile_documents/`, `tests/db/test_profile_import_write.py`, `tests/curation/test_region_impact.py`, `tests/config/test_retired_env.py` | None |
| `OP_REGION_DETECTION_IDENTITY_TEXT`, `OP_REGION_DETECTION_DETECTOR_OUTPUT` | B, fixed | Read by 0.7.0 through the region detection settings, then silently ignored by 0.8.0. The upgrade now renames the first to `OP_REGION_DETECTION_PLATE_TEXT` (which then moves into the region profile, see the region profile row) and removes the second, and the app refuses both if left. `tests/installer/test_env_upgrade.py::test_the_region_detection_settings_of_v070_are_carried_not_dropped`, `tests/config/test_retired_env_model_names.py` | None |
| The local VLM's serving arguments (`VLM_REASONING_PARSER`, `VLM_CHAT_TEMPLATE`, `VLM_EXTRA_ARGS`) | B, fixed | 0.7.0 never wrote them, so a card that picked `qwen3-vl-4b` (about 21 GB free) started vLLM with the compose default parser, which belongs to another catalog row, and the VLM never served ("could not locate think start/end tokens"). The 0.8.0 installer writes the picked catalog row's values, so the upgrade serves that VLM. `tests/installer/test_setup_env_and_flags.py` | None |
| A setting the installer cannot carry | A | `refuse_retired_env` stops the upgrade before anything is changed and names the replacement | Edit the line it names, run the upgrade again |
| Layout: 0.8.0 adds `OP_LAYOUT` | A | the installer derives it from the footprint (`tiny`, `small`: `home`; `standard`: `scale`) and writes `OP_HOME_APP_MEM_LIMIT`. `tests/installer/test_env_upgrade.py::test_the_installer_rerun_gives_a_v070_home_install_its_layout_and_its_new_limits`, acceptance phase `upgrade_layout` | None |
| GPU placement key `triton` of `--gpu-plan` is `engine` | A for the install (the kept placement is read from `FRAME_ENGINE_GPU_ID`), C for a script | the installer refuses `--gpu-plan triton=N` naming the keys it takes | A script that passes `--gpu-plan triton=N` must pass `engine=N` |
| `.env` becomes the short starter file; the installer's computed values are in `.install/managed.env` (a value in `.env` wins) | A | the installer rewrites `.env` once, your own settings kept in one block; the old file is `.env.pre-0.8.0` (`tests/installer/test_env_upgrade.py`) | None |
| Sign-in and single sign-on, email, phone hints and title drafts, video transcode, export retention, curation feature switches and labelling words, the default region profile, prompt packs and ingest detectors moved into the app (Settings, Server settings; Settings, Features; the config documents) | A | the database step imports the old values by itself (`python -m src.services.settings_import`, `.install/settings-import.env`); a value the app refuses stops the upgrade naming it. The mail account keeps the rule 0.7.0 checked at start (a host needs `OP_SMTP_FROM`, the other mail settings need a host), so only an account 0.7.0 itself refused to start with stops the import, which names the variable to add (`tests/server_settings/test_import.py`). In a checkout run the import once and delete the moved lines | Check Settings after the upgrade |
| `GPU_ID`, `OP_PE_TEXT_TRITON_MODEL` (use `PE_TEXT_MODEL`), `OP_EMBEDDING_DIM`, `OP_ENCODER_EMBEDDING_DIM`, `OP_API_PREFIX`, `OP_API_TAG`, `PUBLIC_API_PREFIX` | A, C for a non-default prefix | the upgrade removes a line holding the default (`/curation`, `Curation`); a different `OP_API_PREFIX` stops the upgrade, because that install served its API elsewhere | Remove the line; the prefix is `/curation` |
| The Grafana admin password, the Hugging Face token, the OpenTranscribe password and the built-in VLM key are files under `secrets/` | A | each value moves from `.env` into its file (mode 600, never printed) and the line is removed; a name left behind is refused at start with the file to use | None |

## Services and images

| Change | Class | Step and test | Your action |
|---|---|---|---|
| `triton-server`, `triton-sdk`, and the home layout's `worker` and `worker-fast` are gone; `engine-build` is new | A | the start runs `docker compose up -d --remove-orphans` after `compose_stop_inactive`. `tests/installer/test_compose_stop_inactive.py`, acceptance phase `upgrade_layout` (no `worker` or `worker-fast` left) | None |
| The Triton image stays in Docker's image store | A (nothing runs it) | none needed | Optional: `docker image rm` the old Triton image to free disk |
| The segmenter is the Rust `op-segmenter` and reads SAM 3 files from `${OP_MODEL_CACHE_DIR}/sam3` | A | the installer fetches and checks them with the install's HuggingFace token (`scripts/lib/segmenter_weights.sh`, `tests/installer/test_segmenter_weights.py`) | Keep the token the 0.7.0 install used (`HF_TOKEN_FILE`) |
| The model-export worker starts on every install with the `core` tier | A | the installer turns on the compose profile `export` | A library-only install downloads a larger image |

## Model files

| Change | Class | Step and test | Your action |
|---|---|---|---|
| With no `OP_MODEL_CACHE_DIR` the source weights are in `./cache/pytorch_models` (were `./pytorch_models`) | A | `model_cache_move_weights` (`scripts/lib/bind_dirs.sh`) renames the folder once before the plate model rename (a copy compared byte for byte, then removed, across disks); it refuses and changes nothing when both places hold different files. `tests/installer/test_weights_move.py`, `tests/release/test_acceptance_upgrade.py` | None; with both folders filled, keep the weights you want in `cache/pytorch_models` and run the upgrade again |
| Triton engines (`model.plan`) are replaced by the engine's own weights (`model.safetensors`, `model.json`) | A | the upgrade runs every model group of the install's tiers: each checkpoint is fetched from its publisher, checked against its pinned SHA-256 and converted (`model_setup_run_groups`, `tests/installer/test_model_setup.py`) | None, with internet access (next row) |
| The model files come from their publishers, not from this project's release | C | a 0.7.0 model cache holds the release's ONNX files, not the publishers' checkpoints, so the first 0.8.0 install of each group downloads them once | The upgrade needs internet access. With none, a model group fails and the summary names it; the engine cannot serve it until `./openprocessor models install` runs with access |
| The plate models are `plate_detector` and `plate_reader` (were `identity_text_detector`, `identity_text_reader`) | A | `migrate_model_renames` copies the supplied detector (the old copy stays), moves the model folders and renames the preload list; revisions `0075` and `0076` rename the stored names. `tests/installer/test_model_renames.py`, `tests/installer/test_plate_detector_group.py` | None |
| A detector you uploaded (`POST /models/upload`) or a model you promoted from a training run in 0.7.0 | A (C when the source file is gone) | its folder holds only a 0.7.0 engine, which 0.8.0 cannot load. The installer takes each such model out of `OP_MODEL_PRELOAD` before the start and, once the stack is healthy, converts it again in the same version folder (`scripts/lib/legacy_models.sh`, `export/convert_legacy.py`): an uploaded model from its checkpoint in `pytorch_models/`, a promoted one from the checkpoint of the run behind its live promotion; a converted model goes back into the list. `tests/installer/test_legacy_models.py`, `tests/export/test_convert_legacy.py`, `tests/models/test_upgrade_in_place.py`, `tests/promote/test_promoted_artifact_key.py` | None, unless the install summary names a model whose source file is gone: upload it again with `POST /models/upload`, or promote the run again with `POST /curation/projects/{project}/train/promote/{job_id}` and `"overwrite": true`; `./setup-openprocessor.sh --repair` retries |
| Old engine files (`model.plan`) stay in `models/` | A (not read) | none | Optional: delete them to free disk |

## Models and cards

| Change | Class | Step and test | Your action |
|---|---|---|---|
| The default detector is `yolo26_small_trt`; the old default stays installed and loads when a profile names it (lane S0, pending) | A, C for a script that relies on the model of a default `/detect` | an upgraded install follows the new default unless a person chose another detector | Name the detector if you need the old one |
| `OP_MODEL_ON_DEMAND` is retired: every model loads on first use, and models load by task (lane S0, pending) | A | the upgrade removes the line; `OP_MODEL_PRELOAD` only says what is warm at start | None |
| Plate reading is an add-on, off by default (lanes S0, S1, pending) | A | an upgraded install that holds a supplied plate detector keeps plates on | None |
| A 12 GB card (11,264 MiB free or more) gets the `small` profile (lane F3, pending) | A | the installer plans the profile again | None |
| Models unload on a refused load on small cards (lanes S0, F3, pending) | A | idle models make room; the next task that needs one reloads it | Expect a pause of a few seconds when tasks alternate |
| The upgrade builds every engine once for your card: about an hour for the full set on first upgrade; a later repair or reinstall reuses them (lane P1, pending; RR15 replaces the figure) | A | the upgrade's engines step | Allow about an hour for the first upgrade |
| The installer writes `.install/timings-<utc>.tsv`, one row per step (lane F2, pending) | A | — | None |

## Database (applied by `db-migrate` on the first start)

| Change | Class | Step and test | Your action |
|---|---|---|---|
| A restore point of the data before the database changes | A | the upgrade runs the install's own `backup now` first and stops, changing nothing, when it fails (an install with no backup place gets a warning) | Run `./openprocessor backup init` before upgrading if you have no backup place |
| The schema of 0.7.0 (head `0070_transcript_link_key`) reaches the 0.8.0 head | A | revisions `0071` to the head. `tests/db/test_upgrade_from_release.py` (pending the wave run) | None |
| Ingest profile: `"output": "fused"` on a detector removed | A | revision `0071_retire_detector_output`. `tests/domain/test_retire_detector_output_revision.py` | None |
| Ingest profile: `"output": "raw"` on a detector | B, fixed | Before: the profile could not be read or used after the upgrade until saved again (the old upgrade note). Now revision `0094_raw_detector_output` removes the key (every detector answers boxes suppressed inside the model, which is what `raw` asked for) and appends a sentence to each changed revision's description, so the profile's history says what the upgrade did. `tests/domain/test_raw_detector_output_revision.py`, `tests/db/test_raw_detector_output_migration.py` (pending the wave run) | None. The suppression settings of each model are on `GET /models/{model_name}/suppression` |
| Ingest policy `embedding.mode` `lazy` and `none`, `clustering.automatic` | A | revision `0074_processing_from_policy` moves them into the project's processing choice. `tests/db/test_processing_from_policy_migration.py` | None |
| Open-vocabulary set `run_on_ingest` | A | revision `0078_pose_and_prompt_stages` turns the `open_vocab` stage on for a project whose active set ran on ingest. `tests/db/test_pose_and_prompt_stages_migration.py`, `tests/domain/test_pose_and_prompt_stages_revision.py` | None |
| Region profile flag `identity_text` is `plate_text`; the plate policy table, analyser kinds, job kinds and export option move with it | A | revisions `0075_plate_model_names`, `0076_plate_text_names`; stored plate readings keep their analyser hash, so nothing is read again. `tests/db/test_plate_model_names_migration.py`, `tests/db/test_plate_text_names_migration.py` | None |
| The plate policy becomes the privacy row, every display action `show` | A | revision `0082_privacy_and_video_reads`. `tests/db/test_migration_0082.py` | None |
| The word search reads every text of a photo, plate lines included | A | revision `0086_copy_text_searchable` remakes the affected search documents. `tests/db/test_migration_0086.py` | Optional: lines a 0.7.0 plate purge deleted come back only when the photo's text is read again (reprocess the `ocr` scope) |
| Jobs that were queued or paused at the upgrade | A | their rows keep their kind (renamed by `0076` where needed) and resume (`auto_resume`) | Let long jobs finish first, as for any upgrade |
| Models gain the columns `purpose` and `source_sha256` (lane U0, pending) | A | revision `0107_model_purpose`; the upgrade moves the data | None |
| Served model names and the model residency setting are renamed (lane T1, pending) | A | revision `0108_served_names`; the upgrade moves the data | None |
| A restore point taken by 0.7.0 | A by design | the restore checks the dump's revision is in the chain, restores it and runs the revisions up to the head (`src/services/backup/dump_restore.py`); no test restores a 0.7.0 dump yet (proposed) | None |
| Revisions `0098_drop_unused_schema` and `0099_drop_unbuilt_research` drop `upgrade_runs`, unused columns and the research tables and columns no feature was built on (calibrations, backend validations, evaluation runs, cluster naming and loop preset columns, `cluster_memberships.state`) | A | applied by `db-migrate`; the downgrade adds the columns back empty | None |

## API, command line and clients

| Change | Class | Step and test | Your action |
|---|---|---|---|
| Cropwright, the web app | A | ships in the same release | Reload the browser tab after the upgrade |
| Identity text is plate text on the wire: routes under `/plate_text/` and `/library/photos/{image_id}/plate_text`, fields `plate_text*`, error codes `plate_text_*`, export option `include_plate_text`, job kinds `library_plates` and `plate_text_purge` | C | the old routes answer 404 and the old fields 422 | A script or client of your own uses the new names |
| Request fields that are gone answer 422: `formats` of model upload and export, `embedded_nms` of a model test, `fp16` of promote, `output` of an ingest detector, `clustering` of the ingest policy, `run_on_ingest` of an open-vocabulary set, `embedding.mode` `lazy` and `none` | C | refused with the field named | Drop the field (the processing choice replaces the policy switches) |
| `GET /models/status` loses `triton_trt` and `triton_trt_end2end` and gains `served` | C | — | A monitor that read the old fields reads `served` |
| Three lists page by cursor: bulk ingest failures, cluster representatives, dataset import entries (`next_cursor` replaces `offset` or `page`) | C | — | Follow `next_cursor` |
| Command line: the command `identity-text purge` is `plate-text purge`; the command `download status` and the make targets `download-face-models` and `download-paddleocr` are gone | C | — | Update scripts that call them |
| The health key, status component, model kind, detector source and analysis or text backend `triton` is `frame_engine` (lane T1, pending) | C | — | Change the call: read `frame_engine` |
| `triton_name` and `suggested_triton_name` (also `triton_model_name`) are `served_name` and `suggested_served_name`, in the promote, model, export-upload and curation model wire (lane T1, pending) | C | — | Change the call |
| Bake-off `triton_model` and `--triton-model` are `served_model` and its flag (lane T1, pending) | C | — | Change the call and your profile files |
| `triton_status`, `triton_loaded`, `triton_unloaded`, `unloaded_from_triton`, `triton_unreachable` start with or name `frame_engine` instead: `frame_engine_status`, `frame_engine_loaded`, `frame_engine_unloaded`, `unloaded_from_frame_engine`, `frame_engine_unreachable` (lane T1, pending) | C | — | Change the call |
| Error codes `triton_name_invalid`, `triton_name_reserved_separator` are `served_name_invalid`, `served_name_reserved_separator` (lane T1, pending) | C | — | Change the call |
| Error codes `triton_deadline_exceeded`, `triton_unavailable` are `frame_engine_deadline_exceeded` and `frame_engine_unavailable` or `engine_unavailable` (lane T1, pending) | C | — | Change the call |
| Metric `op_frame_engine_triton_call_errors_total` is `op_frame_engine_model_call_errors_total` (lane T3, pending) | C | the shipped dashboards follow | Change your own dashboards and alerts |
| The `/v1` twins of the core API and the core `/clusters` routes are gone (`/v1/detect` is `/detect`); `GET /health` is gone | C | a `/v1` path answers 404 | Call the unversioned path; call `/ready` in place of `/health` (`/curation/health` stays) |
| `/ingest`, `/ingest/batch`, `/ingest/directory` take one `stages` object in place of `enable_detection`, `enable_clip`, `enable_faces`, `enable_ocr`, `detect_near_duplicates`, `defer_heavy_ops`; `/analyze` and `/analyze/batch` take a `plan` in place of their flags | C | a removed flag answers 422 naming its replacement | Send `stages` or `plan` (examples in `CHANGELOG.md`, Changed) |
| The evaluations route of an embedding space and the promote request body are gone | C | — | Promote with no body |
| Five routes nothing called are gone (the connection-pool diagnostic, the legacy crop-label delete, the batch regions write, the UMAP rebuild and the source-object presign; the replacements are in `CHANGELOG.md`, Removed) and the `max_workers` parameter of `POST /ocr/batch` | C | — | Use the replacement the changelog names |

## Phones

| Change | Class | Step and test | Your action |
|---|---|---|---|
| A phone app of 0.7.0 against a 0.8.0 server | A | every route the 0.7.0 phone app calls is served by 0.8.0 and the fields it reads are kept (checked against `contracts/openapi/`); its device report lacks the new pass fields, which default to an idle pass (revision `0083_phone_pass_progress`) | None. The "uploading N of M" status needs the 0.8.0 app |
| A phone app of 0.8.0 against a 0.7.0 server | C | 0.7.0 refuses the new fields of the device report (unknown fields are refused) and the app cannot read the server's phone list | Upgrade the server first, then the phone apps |
| Paired phones and their tokens | A | the device rows are kept; `0083` adds columns with defaults | None |

## Shares

| Change | Class | Step and test | Your action |
|---|---|---|---|
| Share links and shared albums made in 0.7.0 | A | no share route or table is removed | None |
| Covers (blur) of faces and plates apply in the app only; shares, zips and print exports send the plain picture, as 0.7.0 did | A | the outbound switch is off; nothing to carry | None |

## Release notes: upgrade

Copy this section into the GitHub release.

**Upgrading from 0.7.0.** Run `./openprocessor upgrade`. It upgrades `.env` (the old file is kept as
`.env.pre-0.8.0`), carries the plate model files over, installs the new model files, moves the database to 0.8.0 and
keeps your layout. Your library, settings, profiles, paired phones and shares carry over. Take a backup first if the
data matters.

What you may have to do:

- **Internet access during the upgrade.** Every model is now the publisher's own file, downloaded and converted on
  your machine; a 0.7.0 install does not hold those files yet. Without access a model group fails and the summary
  names it: run `./openprocessor models install` when access is back.
- **Detectors you uploaded or promoted in 0.7.0** are converted by the upgrade. Only a model whose source file is gone
  is named in the install summary: upload it again, or promote the run again with `"overwrite": true`;
  `./setup-openprocessor.sh --repair` retries.
- **Upgrade the server before the phone apps.** A 0.7.0 phone app keeps working with a 0.8.0 server; a 0.8.0 phone
  app cannot report to a 0.7.0 server.
- **Models.** The default detector is YOLO26, every model loads when a task needs it (a small card pauses a few
  seconds when tasks alternate), plate reading is off unless your install already holds a plate detector, and the
  upgrade builds every engine once for your card: about an hour for the full set, and a later repair or reinstall
  reuses them. <!-- pending lanes S0, F3, P1; RR15 replaces the figure -->
- **Renamed on the wire**: names with `triton` in routes' fields, error codes and the metrics are now `frame_engine`
  or `served_name`; change your calls. <!-- pending lanes T1, T3 -->
- **Breaking API changes**: `GET /health`, the core `/clusters` routes and every `/v1` twin are gone; the legacy request
  flags of the ingest and analyze routes are replaced by `stages` and `plan`; the embedding-space evaluations route
  and the promote body are gone; the API prefix is fixed at `/curation`.
- **`.env` is short now**: moved settings are imported into the app by the upgrade, four secrets become files under
  `secrets/`, and the old file is kept as `.env.pre-0.8.0`.
- **Scripts and clients of the API**: identity text is plate text in routes, fields and error codes; removed request
  fields answer 422; three lists page by cursor; `--gpu-plan triton=N` is `engine=N`; the command
  `identity-text purge` is `plate-text purge`.

The full list, with what the upgrade does for each change: `docs/releases/upgrade_0.7.0_to_0.8.0.md`.
