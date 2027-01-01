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
| Triton-era names renamed to the engine's names (`OP_TRITON_PRELOAD`, `OP_TRITON_IDLE_UNLOAD_S`, `OP_TRITON_MODEL_REPO`, `OP_HOME_TRITON_MEM_RESERVATION`, `TRITON_GPU_ID`, `OP_FRAME_ENGINE_REGION_MIB`, `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`) | A | `migrate_retired_env` renames each and keeps the value; the old file stays as `.env.pre-0.8.0`. `tests/installer/test_env_upgrade.py` | None |
| Settings of parts that are gone removed (Triton's address, image and ports, the Python segmenter's pool, the model-server settings of the frame engine, `OP_ONNX_ASSET_SOURCE`, the split home layout's limits and grace) | A | `migrate_retired_env` deletes them. `tests/installer/test_env_upgrade.py` | None |
| The on-demand switch is gone (`OP_TRITON_ON_DEMAND`, `OP_MODEL_ON_DEMAND`): every model the start list leaves out loads on first use | A | `migrate_retired_env` deletes both. `tests/installer/test_env_upgrade.py` | None |
| The default detector is `yolo26_small_trt` (was `yolov11_small_trt_end2end`, which stays installed and loads when named) | A | the installer writes the new `OP_INGEST_PRIMARY_DETECTOR_MODEL` when the old `.env` names the old default, and says so; another detector stays. `tests/installer/test_env_upgrade_rewrite.py` | Set the old name in `.env` after the upgrade to keep using it |
| Plate text names (`OP_IDENTITY_TEXT_MAX_MODE`, `OP_INGEST_PRIMARY_IDENTITY_TEXT`, `OP_INGEST_SECONDARY_IDENTITY_TEXT`) | A | renamed to the `PLATE_TEXT` names. `tests/installer/test_env_upgrade.py`, `tests/config/test_retired_env_model_names.py` | None |
| `OP_INGEST_PRIMARY_DETECTOR_OUTPUT`, `OP_INGEST_SECONDARY_DETECTOR_OUTPUT`, `OP_TRT_BUILD_TARGET`, `OP_TRT_WORKSPACE_GB` | B, fixed | The app refuses each at start, but the installer left them, so the new containers stopped after the upgrade. The upgrade now removes them. `tests/installer/test_env_upgrade.py`; `test_every_name_retired_since_v070_is_carried_or_refused_by_the_upgrade` there holds the rule for every name retired since | None |
| Region profile (`OP_REGION_PROFILE_PATH`, `OP_REGION_DETECTION_<FIELD>`), item text (`OP_ITEM_TEXT_ENABLED`, `OP_ITEM_TEXT_MIN_CONFIDENCE`) and prompt packs (`OP_PROMPT_PACK_PATH`, `OP_PROMPT_PACK_PATHS`) | A | The `db-migrate` step runs `python -m src.services.settings_import` over the moved values; every project is read first and nothing is written if any value is refused. The profile becomes a region profile document under the name 0.7.0 stamped its results with (the file's name, `OP_REGION_DETECTION_NAME`, or `region`; `deployment-default` when that is no name a document can take or another document of that name holds other values), activated in each project that never activated a profile, so the region results made in 0.7.0 are not marked stale. A project with its own active profile gets the item text values in a new revision of it (a profile that already has the keys is never changed), and a project that activated the environment profile by name gets the imported body. A project whose profile axis was switched off stays off. Each pack file becomes a pack document, and the `OP_PROMPT_PACK_PATH` pack is activated where no pack is active (0.7.0 read "off" like "never activated"). An existing document or activation is never overwritten and a rerun writes nothing. Refused, with the variable named and no value printed: `OP_REGION_PROFILE` by name alone (only startup code registered such a profile), a value a profile document refuses (out of range), a file that cannot be read where the import runs (`db-migrate` mounts `./data` and has `/app/examples`), a pack whose name a document cannot take (a built-in or reserved name), item text that differs from the default when no project has a profile to hold it, and a document of the chosen name that holds other contents. `tests/profile_documents/`, `tests/db/test_profile_import_write.py`, `tests/curation/test_region_impact.py`, `tests/config/test_retired_env.py` | None |
| `OP_REGION_DETECTION_IDENTITY_TEXT`, `OP_REGION_DETECTION_DETECTOR_OUTPUT` | B, fixed | Read by 0.7.0 through the region detection settings, then silently ignored by 0.8.0. The upgrade now renames the first to `OP_REGION_DETECTION_PLATE_TEXT` (which then moves into the region profile, see the region profile row) and removes the second, and the app refuses both if left. `tests/installer/test_env_upgrade.py::test_the_region_detection_settings_of_v070_are_carried_not_dropped`, `tests/config/test_retired_env_model_names.py` | None |
| The local VLM's serving arguments (`VLM_REASONING_PARSER`, `VLM_CHAT_TEMPLATE`, `VLM_EXTRA_ARGS`) | B, fixed | 0.7.0 never wrote them, so a card that picked `qwen3-vl-4b` (about 21 GB free) started vLLM with the compose default parser, which belongs to another catalog row, and the VLM never served ("could not locate think start/end tokens"). The 0.8.0 installer writes the picked catalog row's values, so the upgrade serves that VLM. `tests/installer/test_setup_env_and_flags.py` | None |
| `OP_DB_SSLROOTCERT`, `OP_JOB_DRAIN_S`, `OP_JOB_MAX_RUNNING`, `OP_JOB_POLL_INTERVAL_S` | A | They configured the Rust database client and job runner of 0.7.0, which 0.8.0 does not ship (Celery runs every job). The upgrade deletes the lines and the app refuses each if left. `tests/installer/test_env_upgrade_universe.py`, `tests/installer/test_env_upgrade.py` | None |
| The model start list (`OP_TRITON_PRELOAD`, now `OP_MODEL_PRELOAD`) | A | A list the installer computed (the same line in `.env` and `.install/managed.env`, or only in `managed.env`) is computed again. A list a person wrote is kept under the new name and the install summary prints it: it says only what is warm at start. The upgrade removes spaces, empty items and repeated names, and takes out every name with no installed weights (for example a model of the other embedding family, or a plate detector you never supplied), which 0.7.0 skipped and the new engine refuses to start on; the summary names them. `tests/installer/test_env_upgrade.py`, `tests/installer/test_env_upgrade_start_list.py` | None, unless the summary names a model you want: install it and it loads on first use. Your original line stays in `.env.pre-0.8.0` |
| A setting the installer cannot carry | A | `refuse_retired_env` stops the upgrade before anything is changed and names the replacement | Edit the line it names, run the upgrade again |
| Layout: 0.8.0 adds `OP_LAYOUT` | A | the installer derives it from the footprint (`tiny`, `small`: `home`; `standard`: `scale`) and writes `OP_HOME_APP_MEM_LIMIT`. `tests/installer/test_env_upgrade.py::test_the_installer_rerun_gives_a_v070_home_install_its_layout_and_its_new_limits`, acceptance phase `upgrade_layout` | None |
| GPU placement key `triton` of `--gpu-plan` is `engine` | A for the install (the kept placement is read from `FRAME_ENGINE_GPU_ID`), C for a script | the installer refuses `--gpu-plan triton=N` naming the keys it takes | A script that passes `--gpu-plan triton=N` must pass `engine=N` |
| `.env` becomes the short starter file; the installer's computed values are in `.install/managed.env` (a value in `.env` wins) | A | the installer rewrites `.env` once, your own settings kept in one block; the old file is `.env.pre-0.8.0` (`tests/installer/test_env_upgrade.py`) | None |
| Sign-in and single sign-on, email, phone hints and title drafts, video transcode, export retention, curation feature switches and labelling words, the default region profile, prompt packs and ingest detectors moved into the app (Settings, Server settings; Settings, Features; the config documents) | A | the database step imports the old values by itself (`python -m src.services.settings_import`, `.install/settings-import.env`); a value the app refuses stops the upgrade naming it. The mail account keeps the rule 0.7.0 checked at start (a host needs `OP_SMTP_FROM`, the other mail settings need a host), so only an account 0.7.0 itself refused to start with stops the import, which names the variable to add (`tests/server_settings/test_import.py`). In a checkout run the import once and delete the moved lines | Check Settings after the upgrade |
| `GPU_ID`, `OP_PE_TEXT_TRITON_MODEL` (use `PE_TEXT_MODEL`), `OP_EMBEDDING_DIM`, `OP_ENCODER_EMBEDDING_DIM`, `OP_API_PREFIX`, `OP_API_TAG`, `PUBLIC_API_PREFIX` | A, C for a non-default prefix | the upgrade removes a line holding the default (`/curation`, `Curation`); a different `OP_API_PREFIX` stops the upgrade, because that install served its API elsewhere | Remove the line; the prefix is `/curation` |
| The Grafana admin password, the Hugging Face token, the OpenTranscribe password and the built-in VLM key are files under `secrets/` | A | each value moves from `.env` into its file (mode 600, never printed) and the line is removed; a name left behind is refused at start with the file to use | None |
| With direct upload on (`OP_UPLOAD_DIRECT=true`), a bucket endpoint given as an IPv6 address (`OP_STORAGE_S3_PUBLIC_ENDPOINT`, else `OP_STORAGE_S3_ENDPOINT`) is refused at the start of the web server | C | Its Content Security Policy now names the bucket, and a browser does not match an IPv6 address there, so the upload could not work. `frontend/src/lib/nginxEdge.test.ts` | Give the endpoint by host name or IPv4 address |

### Every 0.7.0 setting

One rule for each name of the 0.7.0 `env.template`, from the env catalog and the lists of
`scripts/lib/retired_env.sh`. Generated by `scripts/release/env_keyset_diff.py --table`;
`tests/installer/test_env_upgrade_universe.py` fails when it is stale or a name has no rule.

<!-- settings-table:begin -->
| Setting | Class | Where it goes |
|---|---|---|
| `ALLOY_IMAGE` | keep | unchanged |
| `API_GPU_ID` | keep | unchanged |
| `API_PORT` | keep | unchanged |
| `API_UPSTREAM` | keep | unchanged |
| `API_WORKERS` | keep | unchanged |
| `ARCFACE_MODEL` | keep | unchanged |
| `CARGO_CACHE_SCOPE` | keep | unchanged |
| `CLIP_IMAGE_MODEL` | keep | unchanged |
| `CLIP_TEXT_MODEL` | keep | unchanged |
| `COMPOSE_PROJECT_NAME` | keep | unchanged |
| `DCGM_EXPORTER_IMAGE` | keep | unchanged |
| `DCGM_PORT` | keep | unchanged |
| `DEBUG` | keep | unchanged |
| `DOCS_PORT` | keep | unchanged |
| `DOCS_UPSTREAM` | keep | unchanged |
| `EVALUATOR_GPU_ID` | keep | unchanged |
| `FACE_DETECT_MODEL` | keep | unchanged |
| `FLOWER_PORT` | keep | unchanged |
| `FRAME_ENGINE_GPU_ID` | keep | unchanged |
| `FRAME_ENGINE_METRICS_PORT` | keep | unchanged |
| `GF_SECURITY_ADMIN_PASSWORD` | move into a secret file | `secrets/grafana/admin_password` |
| `GPU_ID` | drop | the line is deleted |
| `GPU_PROFILE` | keep | unchanged |
| `GRAFANA_IMAGE` | keep | unchanged |
| `GRAFANA_PORT` | keep | unchanged |
| `HF_HUB_OFFLINE` | keep | unchanged |
| `HF_TOKEN` | move into a secret file | `secrets/huggingface/token` |
| `LOKI_IMAGE` | keep | unchanged |
| `LOKI_PORT` | keep | unchanged |
| `MAX_FILE_SIZE_MB` | keep | unchanged |
| `MEDIA_GPU_ID` | keep | unchanged |
| `MKL_NUM_THREADS` | keep | unchanged |
| `MLFLOW_ALLOWED_HOSTS` | keep | unchanged |
| `MLFLOW_EXPERIMENT_NAME` | keep | unchanged |
| `MLFLOW_IMAGE` | keep | unchanged |
| `MLFLOW_PORT` | keep | unchanged |
| `MLFLOW_TRACKING_URI` | keep | unchanged |
| `NODE_EXPORTER_IMAGE` | keep | unchanged |
| `OCR_DET_MODEL` | keep | unchanged |
| `OCR_REC_MODEL` | keep | unchanged |
| `OMP_NUM_THREADS` | keep | unchanged |
| `OP_API` | keep | unchanged |
| `OP_API_BASE_URL` | keep | unchanged |
| `OP_API_CONCURRENCY_LIMIT` | keep | unchanged |
| `OP_API_IMAGE` | keep | unchanged |
| `OP_API_INTERNAL_LISTEN` | keep | unchanged |
| `OP_API_KEEP_ALIVE_S` | keep | unchanged |
| `OP_API_KEY` | keep | unchanged |
| `OP_API_LISTEN` | keep | unchanged |
| `OP_API_LOOPBACK_URL` | keep | unchanged |
| `OP_API_MAX_CONNECTIONS` | keep | unchanged |
| `OP_API_METRICS_URL` | keep | unchanged |
| `OP_API_PREFIX` | refuse | deleted when it is `/curation`, else the upgrade stops |
| `OP_API_REPLICAS` | keep | unchanged |
| `OP_API_SHUTDOWN_GRACE_S` | keep | unchanged |
| `OP_API_TAG` | refuse | deleted when it is `Curation`, else the upgrade stops |
| `OP_API_TRUSTED_FRONTS` | keep | unchanged |
| `OP_API_UPSTREAM_CONNECT_TIMEOUT_S` | keep | unchanged |
| `OP_BACKUP_DIR` | keep | unchanged |
| `OP_BACKUP_NAS_DIR` | keep | unchanged |
| `OP_BAKEOFF_BASELINES_PATH` | keep | unchanged |
| `OP_BAKEOFF_CONCURRENCY` | keep | unchanged |
| `OP_BAKEOFF_GPUS` | keep | unchanged |
| `OP_BAKEOFF_HOST_GPUS` | keep | unchanged |
| `OP_BAKEOFF_PROFILE` | keep | unchanged |
| `OP_BAKEOFF_PROFILE_CLASS_FILTER` | keep | unchanged |
| `OP_BAKEOFF_PROFILE_CONTEXT_CLASS_IDS` | keep | unchanged |
| `OP_BATCH_MAX_ITEMS_PER_REQUEST` | keep | unchanged |
| `OP_BATCH_SYNC_MAX` | keep | unchanged |
| `OP_BEAT_MEM_LIMIT` | keep | unchanged |
| `OP_BIND_ADDRESS` | keep | unchanged |
| `OP_BUILD_DATE` | keep | unchanged |
| `OP_BUILD_SHA` | keep | unchanged |
| `OP_BUILD_VERSION` | keep | unchanged |
| `OP_CLUSTER_GPU_DEVICE` | drop | the line is deleted |
| `OP_CLUSTER_REFRESH_INTERVAL_S` | keep | unchanged |
| `OP_COMBINE_PAGE_SIZE` | keep | unchanged |
| `OP_CONFIG_POLL_S` | keep | unchanged |
| `OP_CORE_ENCODER` | keep | unchanged |
| `OP_CPU_POOL_THREADS` | keep | unchanged |
| `OP_CROP_MAX_SIDE` | keep | unchanged |
| `OP_CROPWRIGHT_BIND_ADDRESS` | keep | unchanged |
| `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` | keep | unchanged |
| `OP_CROPWRIGHT_IMAGE` | keep | unchanged |
| `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` | keep | unchanged |
| `OP_CROPWRIGHT_PORT` | keep | unchanged |
| `OP_CURATION_PROJECT` | keep | unchanged |
| `OP_DATA_DIR` | keep | unchanged |
| `OP_DATASET_IMPORT_CHUNK` | keep | unchanged |
| `OP_DATASET_IMPORT_MAX_FAILED_CHUNKS` | keep | unchanged |
| `OP_DATASET_IMPORT_MAX_PENDING` | keep | unchanged |
| `OP_DATASET_PREVIEW_MAX_FILES` | keep | unchanged |
| `OP_DATASET_UPLOAD_MAX_BYTES` | keep | unchanged |
| `OP_DATASET_UPLOAD_MAX_FILES` | keep | unchanged |
| `OP_DATASET_UPLOAD_TTL_H` | keep | unchanged |
| `OP_DB_API_CONNECTIONS_TOTAL` | keep | unchanged |
| `OP_DB_APP_PASSWORD_FILE` | keep | unchanged |
| `OP_DB_APP_USER` | keep | unchanged |
| `OP_DB_DIRECT_HOST` | keep | unchanged |
| `OP_DB_HOST` | keep | unchanged |
| `OP_DB_NAME` | keep | unchanged |
| `OP_DB_OWNER_PASSWORD_FILE` | keep | unchanged |
| `OP_DB_OWNER_USER` | keep | unchanged |
| `OP_DB_POOLER` | keep | unchanged |
| `OP_DB_PORT` | keep | unchanged |
| `OP_DB_SSLMODE` | keep | unchanged |
| `OP_DB_SSLROOTCERT` | drop | the line is deleted |
| `OP_DB_SUPER_PASSWORD_FILE` | keep | unchanged |
| `OP_DB_VECTOR_PASSWORD_FILE` | keep | unchanged |
| `OP_DISK_CRITICAL_PCT` | keep | unchanged |
| `OP_DISK_LOW_PCT` | keep | unchanged |
| `OP_DOCKER_GID` | keep | unchanged |
| `OP_DOCS_IMAGE` | keep | unchanged |
| `OP_E2E_GATE` | not a setting | a test harness variable that was in the 0.7.0 template by mistake |
| `OP_EMBEDDING_BACKFILL_S` | keep | unchanged |
| `OP_EMBEDDING_DIM` | drop | the line is deleted |
| `OPENBLAS_NUM_THREADS` | keep | unchanged |
| `OP_ENCODER_EMBEDDING_DIM` | drop | the line is deleted |
| `OP_EVENT_API_URL` | keep | unchanged |
| `OP_EXIFTOOL_BIN` | keep | unchanged |
| `OP_EXIFTOOL_MAX_WAITING` | keep | unchanged |
| `OP_EXIFTOOL_POOL_SIZE` | keep | unchanged |
| `OP_EXIFTOOL_QUEUE_WAIT_S` | keep | unchanged |
| `OP_EXIFTOOL_READ_TIMEOUT_S` | keep | unchanged |
| `OP_EXIFTOOL_TRACKS_POOL_SIZE` | keep | unchanged |
| `OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S` | keep | unchanged |
| `OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S` | keep | unchanged |
| `OP_EXPORT_IMAGE` | keep | unchanged |
| `OP_EXPORT_KEEP_LAST` | move into the app | Settings > Server settings > Exports |
| `OP_EXTRA_ORIGINS` | keep | unchanged |
| `OP_FACES_ENABLED` | keep | unchanged |
| `OP_FOOTPRINT` | keep | unchanged |
| `OP_FRAME_ENGINE_BUDGET_MIB` | keep | unchanged |
| `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS` | keep | unchanged |
| `OP_FRAME_ENGINE_COLOUR_TABLES` | keep | unchanged |
| `OP_FRAME_ENGINE_CROP_MAX_SIDE` | keep | unchanged |
| `OP_FRAME_ENGINE_DRAIN_SECONDS` | keep | unchanged |
| `OP_FRAME_ENGINE_ENCODE_THREADS` | keep | unchanged |
| `OP_FRAME_ENGINE_EXPECT_BUS_ID` | keep | unchanged |
| `OP_FRAME_ENGINE_HEALTH_SECONDS` | keep | unchanged |
| `OP_FRAME_ENGINE_HOST_DECODE_MIB` | keep | unchanged |
| `OP_FRAME_ENGINE_IMAGE` | keep | unchanged |
| `OP_FRAME_ENGINE_INSTANCE` | drop | the line is deleted |
| `OP_FRAME_ENGINE_JPEG_QUALITY` | keep | unchanged |
| `OP_FRAME_ENGINE_LANDING_ROOT` | keep | unchanged |
| `OP_FRAME_ENGINE_LANES` | keep | unchanged |
| `OP_FRAME_ENGINE_MAX_IN_FLIGHT` | keep | unchanged |
| `OP_FRAME_ENGINE_MAX_MEGAPIXELS` | keep | unchanged |
| `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` | keep | unchanged |
| `OP_FRAME_ENGINE_METRICS_PORT` | keep | unchanged |
| `OP_FRAME_ENGINE_MIN_MEGAPIXELS` | keep | unchanged |
| `OP_FRAME_ENGINE_POOL_MIB` | keep | unchanged |
| `OP_FRAME_ENGINE_PORT` | keep | unchanged |
| `OP_FRAME_ENGINE_REGION_MIB` | rename | `OP_FRAME_ENGINE_INPUT_MIB` |
| `OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS` | keep | unchanged |
| `OP_FRAME_ENGINE_SLAB_WAIT_SECONDS` | keep | unchanged |
| `OP_FRAME_ENGINE_SOURCE_ROOT` | keep | unchanged |
| `OP_FRAME_ENGINE_STAGE_SYNC` | keep | unchanged |
| `OP_FRAME_ENGINE_TRANSPORT` | drop | the line is deleted |
| `OP_FRAME_ENGINE_TRITON_CHANNELS` | drop | the line is deleted |
| `OP_FRAME_ENGINE_TRITON_DEVICE_ID` | drop | the line is deleted |
| `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS` | rename | `OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS` |
| `OP_FRAME_ENGINE_TRITON_URL` | drop | the line is deleted |
| `OP_FRAME_ENGINE_URL` | keep | unchanged |
| `OP_FRAME_ENGINE_WORKERS` | keep | unchanged |
| `OP_GATEWAY_SUBPATHS` | keep | unchanged |
| `OP_GID` | keep | unchanged |
| `OP_GPU_ALLOWED_IDS` | keep | unchanged |
| `OP_GPU_ARBITER_CONTAINERS` | keep | unchanged |
| `OP_GPU_CLAIM_WAIT_S` | keep | unchanged |
| `OP_GPU_LABELS` | keep | unchanged |
| `OP_GRAFANA_PORT` | keep | unchanged |
| `OP_GRAFANA_URL` | keep | unchanged |
| `OP_HEARTBEAT_DIR` | keep | unchanged |
| `OP_HOME_API_MEM_LIMIT` | drop | the line is deleted |
| `OP_HOME_BULK_CONCURRENCY` | keep | unchanged |
| `OP_HOME_BULK_MEM_LIMIT` | drop | the line is deleted |
| `OP_HOME_CURATION_QUEUES` | drop | the line is deleted |
| `OP_HOME_FAST_CONCURRENCY` | keep | unchanged |
| `OP_HOME_FAST_MEM_LIMIT` | drop | the line is deleted |
| `OP_HOME_MAX_MEMORY_PER_CHILD_KB` | keep | unchanged |
| `OP_HOME_TRITON_MEM_RESERVATION` | rename | `OP_HOME_ENGINE_MEM_RESERVATION` |
| `OP_IDENTITY_TEXT_MAX_MODE` | rename | `OP_PLATE_TEXT_MAX_MODE` |
| `OP_IMAGE_REPO` | keep | unchanged |
| `OP_IMAGE_TAG` | keep | unchanged |
| `OP_INGEST_DISPATCH_S` | keep | unchanged |
| `OP_INGEST_MAX_DETECTORS` | keep | unchanged |
| `OP_INGEST_PRIMARY_ASSIGNS_CLASS` | keep | unchanged |
| `OP_INGEST_PRIMARY_CONFIDENCE_FLOOR` | keep | unchanged |
| `OP_INGEST_PRIMARY_DETECTOR_MODEL` | keep | unchanged |
| `OP_INGEST_PRIMARY_INPUT_SIZE` | keep | unchanged |
| `OP_INGEST_PRIMARY_LABELS_PATH` | keep | unchanged |
| `OP_INGEST_PRIMARY_NAME` | keep | unchanged |
| `OP_INGEST_SECONDARY_CONFIDENCE_FLOOR` | keep | unchanged |
| `OP_INGEST_SECONDARY_DETECTOR_MODEL` | keep | unchanged |
| `OP_INGEST_SECONDARY_DETECTOR_VERSION` | keep | unchanged |
| `OP_INGEST_SECONDARY_INPUT_SIZE` | keep | unchanged |
| `OP_INGEST_SECONDARY_NAME` | keep | unchanged |
| `OP_INTERACTIVE_CONCURRENCY` | keep | unchanged |
| `OP_INTERACTIVE_MEM_LIMIT` | keep | unchanged |
| `OP_ITEM_TEXT_ENABLED` | move into the app | Region profiles > Item text |
| `OP_ITEM_TEXT_MIN_CONFIDENCE` | move into the app | Region profiles > Item text |
| `OP_JOB_DRAIN_S` | drop | the line is deleted |
| `OP_JOB_FENCE_MARGIN_S` | keep | unchanged |
| `OP_JOB_HEARTBEAT_TICK_S` | keep | unchanged |
| `OP_JOB_LEASE_TTL_S` | keep | unchanged |
| `OP_JOB_MAX_RUNNING` | drop | the line is deleted |
| `OP_JOB_POLL_INTERVAL_S` | drop | the line is deleted |
| `OP_JOBS_CONCURRENCY` | keep | unchanged |
| `OP_JOBS_MAX_MEMORY_PER_CHILD_KB` | keep | unchanged |
| `OP_JOBS_MEM_LIMIT` | keep | unchanged |
| `OP_JOBS_REPLICAS` | keep | unchanged |
| `OP_KNN_BACKEND` | keep | unchanged |
| `OP_LANDING_ROOT` | keep | unchanged |
| `OP_LIBRARY_RENDER_IMAGE` | keep | unchanged |
| `OP_LIBRARY_SECRETS_DIR` | keep | unchanged |
| `OP_LOCAL_VLM_ENDPOINT` | keep | unchanged |
| `OP_LOOPBACK_PORTS` | keep | unchanged |
| `OP_MAINTENANCE_FILE` | keep | unchanged |
| `OP_MAP_TILE_ATTRIBUTION` | keep | unchanged |
| `OP_MAP_TILE_URL` | keep | unchanged |
| `OP_MAX_INGEST_CONCURRENCY` | keep | unchanged |
| `OP_MEDIA_ANALYSE_CONCURRENCY` | keep | unchanged |
| `OP_MEDIA_CACHE_MAX_GB` | keep | unchanged |
| `OP_MEDIA_REMUX_CONCURRENCY` | keep | unchanged |
| `OP_MEDIA_TRANSCODE` | move into the app | Settings > Server settings > Videos |
| `OP_MEDIA_TRANSCODE_CONCURRENCY` | keep | unchanged |
| `OP_METRICS_MAX_PROJECT_LABELS` | keep | unchanged |
| `OP_METRICS_REFRESH_INTERVAL_S` | keep | unchanged |
| `OP_MLFLOW_CONFUSION_MATRIX_EVERY` | keep | unchanged |
| `OP_MLFLOW_MODEL_NAME` | keep | unchanged |
| `OP_MLFLOW_PORT` | keep | unchanged |
| `OP_MLFLOW_PUBLIC_URL` | keep | unchanged |
| `OP_ML_IMAGE` | keep | unchanged |
| `OP_MODEL_CACHE_DIR` | keep | unchanged |
| `OP_NEW_CLASS_GENERIC_TERMS` | move into the app | Project settings > Features > Too-general class names |
| `OP_NEW_CLASS_NON_OBJECT_TERMS` | move into the app | Project settings > Features > Names that are not an object |
| `OP_NVML_INDEX` | keep | unchanged |
| `OP_OIDC_ADMIN_GROUP` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_ALLOW_HTTP` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_AUTO_CREATE` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_BUTTON_TEXT` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_CLIENT_ID` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_CLIENT_SECRET_FILE` | keep | unchanged |
| `OP_OIDC_ISSUER` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_QUOTA_CLAIM` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_ROLE_CLAIM` | move into the app | Settings > Server settings > Sign-in |
| `OP_OIDC_SCOPES` | move into the app | Settings > Server settings > Sign-in |
| `OP_ONNX_ASSET_SOURCE` | drop | the line is deleted |
| `OP_OPEN_VOCAB_CONCURRENCY` | keep | unchanged |
| `OP_OPEN_VOCAB_SWEEP_S` | keep | unchanged |
| `OP_OUTLIER_CACHE_TTL_S` | keep | unchanged |
| `OP_OUTLIER_MAX_MEMBERS` | keep | unchanged |
| `OP_PASSWORD_MIN_LENGTH` | move into the app | Settings > Server settings > Sign-in |
| `OP_PASSWORD_SIGN_IN` | move into the app | Settings > Server settings > Sign-in |
| `OP_PERIODIC_MEM_LIMIT` | keep | unchanged |
| `OP_PE_TEXT_TRITON_MODEL` | rename | `PE_TEXT_MODEL` |
| `OP_PGBOUNCER_IMAGE` | keep | unchanged |
| `OP_PGBOUNCER_MAX_CLIENT_CONN` | keep | unchanged |
| `OP_PGBOUNCER_MAX_PREPARED` | keep | unchanged |
| `OP_PGBOUNCER_POOL_SIZE` | keep | unchanged |
| `OP_PG_EFFECTIVE_CACHE_SIZE` | keep | unchanged |
| `OP_PG_MAINTENANCE_WORK_MEM` | keep | unchanged |
| `OP_PG_MAX_CONNECTIONS` | keep | unchanged |
| `OP_PG_MEM_LIMIT` | keep | unchanged |
| `OP_PG_SHARED_BUFFERS` | keep | unchanged |
| `OP_PG_WORK_MEM` | keep | unchanged |
| `OP_PHONE_HINTS` | move into the app | Settings > Server settings > Phones |
| `OP_PHONE_SYNC_PAGE` | keep | unchanged |
| `OP_PHONE_TITLE_DRAFTS` | move into the app | Settings > Server settings > Phones |
| `OP_PHONE_TOMBSTONE_DAYS` | keep | unchanged |
| `OP_PHONE_UPLOAD_EXPIRE_H` | keep | unchanged |
| `OP_PHONE_UPLOAD_MAX_BYTES` | keep | unchanged |
| `OP_PHONE_UPLOAD_PUBLIC_URL` | keep | unchanged |
| `OP_PHONE_UPLOAD_ROOT` | keep | unchanged |
| `OP_PHOTO_PATH_BLOCKING` | keep | unchanged |
| `OP_PHOTO_PATH_URL` | keep | unchanged |
| `OP_POSTGRES_IMAGE` | keep | unchanged |
| `OP_PREFLIGHT_SCAN_CAP` | keep | unchanged |
| `OP_PROBE_ACTIONABLE_MIN_CONFIDENCE` | move into the app | Project settings > Features > Confidence to offer the model class |
| `OP_PROJECTS_DATA_ROOT` | keep | unchanged |
| `OP_PROMETHEUS_PORT` | keep | unchanged |
| `OP_PROMETHEUS_URL` | keep | unchanged |
| `OP_PROMPT_PACK_PATH` | move into the app | the Prompt packs screen |
| `OP_PROMPT_PACK_PATHS` | move into the app | the Prompt packs screen |
| `OP_PUBLIC_URL` | keep | unchanged |
| `OP_PY_API_URL` | keep | unchanged |
| `OP_QUARANTINE_OVERLAY` | keep | unchanged |
| `OP_QUARANTINE_SOURCE_HOST` | keep | unchanged |
| `OP_QUARANTINE_SOURCE_TARGET` | keep | unchanged |
| `OP_QUEUE_PASSWORD_FILE` | keep | unchanged |
| `OP_QUEUE_URL` | keep | unchanged |
| `OP_REAPER_INTERVAL_S` | keep | unchanged |
| `OP_REGION_DETECTION_DETECTOR_MODEL` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_NAME` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_SECONDARY_SHAPE_GROUPS` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_BORDER_MARGIN` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_CHARSET` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_CONFUSABLES` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_FORMAT` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_MIN_HEIGHT_RATIO` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_PLACEHOLDERS` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_READER` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_REJECT_SEQUENCES` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DETECTION_TEXT_STOPWORDS` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_DRAIN_POLL_INTERVAL_S` | keep | unchanged |
| `OP_REGION_DRAIN_STABLE_POLLS` | keep | unchanged |
| `OP_REGION_EMBED_ENABLED` | keep | unchanged |
| `OP_REGION_MAX_BOXES_PER_WRITE` | keep | unchanged |
| `OP_REGION_PROFILE` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_PROFILE_PATH` | move into the app | the Region profiles screen, where the upgrade made your profile a document |
| `OP_REGION_WORKER_MAX_NO_VERDICT_ATTEMPTS` | keep | unchanged |
| `OP_REGION_WORKER_METRICS_PORT` | keep | unchanged |
| `OP_REGION_WORKER_VLM_CONCURRENCY` | keep | unchanged |
| `OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY` | keep | unchanged |
| `OP_REPROCESS_SYNC_MAX` | keep | unchanged |
| `OP_REQUIRED_MODELS` | keep | unchanged |
| `OP_S3_ALLOWED` | keep | unchanged |
| `OP_S3_ENDPOINT_URL` | keep | unchanged |
| `OP_S3_FETCH_WORKERS` | keep | unchanged |
| `OP_S3_INFLIGHT_MB` | keep | unchanged |
| `OP_S3_LIST_WORKERS` | keep | unchanged |
| `OP_S3_MAX_OBJECT_MB` | keep | unchanged |
| `OP_S3_PATH_STYLE` | keep | unchanged |
| `OP_S3_REGION` | keep | unchanged |
| `OP_SCORES_ENABLED` | move into the app | Project settings > Features > Item scores |
| `OP_SCORES_KNN_K` | keep | unchanged |
| `OP_SCORES_NPROBE` | keep | unchanged |
| `OP_SCORES_SHADOW` | move into the app | Project settings > Features > Item scores |
| `OP_SEARCH_IMAGE_MAX_BYTES` | keep | unchanged |
| `OP_SECRETS_DIR` | keep | unchanged |
| `OP_SEGMENTER_HTTPX_KEEPALIVE` | keep | unchanged |
| `OP_SEGMENTER_HTTPX_MAX_CONNECTIONS` | keep | unchanged |
| `OP_SEGMENTER_IMAGE` | keep | unchanged |
| `OP_SEGMENTER_SKIP_VERIFY_SCORE` | keep | unchanged |
| `OP_SEGMENTER_URL` | keep | unchanged |
| `OP_SEGMENTER_URLS` | keep | unchanged |
| `OP_SELECT_CACHE_TTL_S` | keep | unchanged |
| `OP_SELECT_DIVERSE_ENABLED` | move into the app | Project settings > Features > Diverse selection |
| `OP_SELECT_JOB_MAX_N` | keep | unchanged |
| `OP_SELECT_MAX_N` | keep | unchanged |
| `OP_SELECT_SYNC_MAX_OPS` | keep | unchanged |
| `OP_SEMANTIC_SEARCH_ENABLED` | move into the app | Project settings > Features > Search by meaning |
| `OP_SERVER_IMAGE` | keep | unchanged |
| `OP_SMTP_FROM` | move into the app | Settings > Server settings > Email |
| `OP_SMTP_HOST` | move into the app | Settings > Server settings > Email |
| `OP_SMTP_PASSWORD_FILE` | keep | unchanged |
| `OP_SMTP_PORT` | move into the app | Settings > Server settings > Email |
| `OP_SMTP_SECURITY` | move into the app | Settings > Server settings > Email |
| `OP_SMTP_USERNAME` | move into the app | Settings > Server settings > Email |
| `OP_SOURCE_EXTRA_ROOTS` | keep | unchanged |
| `OP_SOURCE_PATH_ALIASES` | keep | unchanged |
| `OP_SOURCE_ROOT` | keep | unchanged |
| `OP_SOURCE_ROOT_HOST` | keep | unchanged |
| `OP_STAGED_INGEST` | keep | unchanged |
| `OP_STATE_DIR` | keep | unchanged |
| `OP_STOP_GRACE_ASSIST_LOOP` | keep | unchanged |
| `OP_STOP_GRACE_AUTOLABEL` | keep | unchanged |
| `OP_STOP_GRACE_EVAL` | keep | unchanged |
| `OP_STOP_GRACE_EXPORT` | keep | unchanged |
| `OP_STOP_GRACE_HOME` | drop | the line is deleted |
| `OP_STOP_GRACE_JOBS` | keep | unchanged |
| `OP_STOP_GRACE_TRAIN` | keep | unchanged |
| `OP_STORAGE_CACHE_MAX_AGE_S` | keep | unchanged |
| `OP_STORAGE_CACHE_MAX_BYTES` | keep | unchanged |
| `OP_STORAGE_CACHE_ROOT` | keep | unchanged |
| `OP_STORAGE_S3_ACCESS_KEY_ID_FILE` | keep | unchanged |
| `OP_STORAGE_S3_ALLOW_HTTP` | keep | unchanged |
| `OP_STORAGE_S3_ENDPOINT` | keep | unchanged |
| `OP_STORAGE_S3_PUBLIC_ENDPOINT` | keep | unchanged |
| `OP_STORAGE_S3_REGION` | keep | unchanged |
| `OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE` | keep | unchanged |
| `OP_STORAGE_SCRATCH_ROOT` | keep | unchanged |
| `OP_STORAGE_URL` | keep | unchanged |
| `OP_TIERS` | keep | unchanged |
| `OP_TLS_HSTS` | keep | unchanged |
| `OP_TLS_LOCAL_CA` | keep | unchanged |
| `OP_TLS_PIN_SHA256` | keep | unchanged |
| `OP_TRAIN_COMPARE_INPUT_SIZE` | keep | unchanged |
| `OP_TRAIN_COMPARE_MAX_IMAGES` | keep | unchanged |
| `OP_TRAIN_DEFAULT_GPUS` | keep | unchanged |
| `OP_TRAINER_IMAGE` | keep | unchanged |
| `OP_TRAIN_GPU_ORDER` | keep | unchanged |
| `OP_TRAIN_INCUMBENT_MODELS` | keep | unchanged |
| `OP_TRAIN_PRESETS_PATH` | keep | unchanged |
| `OP_TRAIN_RUNS_ROOT` | keep | unchanged |
| `OP_TRAIN_STAGING` | keep | unchanged |
| `OP_TRAIN_TEXT_CLASS_NAMES` | keep | unchanged |
| `OP_TRAIN_TMP_ROOT` | keep | unchanged |
| `OP_TRANSCRIBE_PASSWORD` | move into a secret file | `secrets/transcribe/password` |
| `OP_TRANSCRIBE_TOKEN_FILE` | keep | unchanged |
| `OP_TRANSCRIBE_URL` | keep | unchanged |
| `OP_TRANSCRIBE_USERNAME` | keep | unchanged |
| `OP_TRITON_HTTP_URL` | drop | the line is deleted |
| `OP_TRITON_IDLE_UNLOAD_S` | rename | `OP_MODEL_IDLE_UNLOAD_S` |
| `OP_TRITON_IMAGE` | drop | the line is deleted |
| `OP_TRITON_MODEL_REPO` | rename | `OP_MODEL_REPO` |
| `OP_TRITON_ON_DEMAND` | drop | the line is deleted |
| `OP_TRITON_PRELOAD` | rename + reset | `OP_MODEL_PRELOAD`; a value the installer computed is computed again |
| `OP_TRT_BUILD_TARGET` | drop | the line is deleted |
| `OP_TRT_WORKSPACE_GB` | drop | the line is deleted |
| `OP_TRUSTED_PROXIES` | keep | unchanged |
| `OP_UI_BIND_ADDRESS` | keep | unchanged |
| `OP_UID` | keep | unchanged |
| `OP_UPLOAD_ACCEPTED_EXTENSIONS` | keep | unchanged |
| `OP_UPLOAD_ADMISSION_WAIT_S` | keep | unchanged |
| `OP_UPLOAD_BODY_IDLE_TIMEOUT_S` | keep | unchanged |
| `OP_UPLOAD_BYTES_IN_FLIGHT` | keep | unchanged |
| `OP_UPLOAD_COMMIT_TIMEOUT_S` | keep | unchanged |
| `OP_UPLOAD_DIRECT` | keep | unchanged |
| `OP_UPLOAD_HANDOFF_QUEUE` | keep | unchanged |
| `OP_UPLOAD_MAX_BYTES_PER_REQUEST` | keep | unchanged |
| `OP_UPLOAD_MAX_IMAGES_PER_REQUEST` | keep | unchanged |
| `OP_UPLOAD_PHOTOS_IN_WORK` | keep | unchanged |
| `OP_VALKEY_MAXMEMORY` | keep | unchanged |
| `OP_VALKEY_MEM_LIMIT` | keep | unchanged |
| `OP_VECTOR_PROBES_PERCENT` | keep | unchanged |
| `OP_VIDEO_ANALYSE` | keep | unchanged |
| `OP_VIDEO_DETECTOR_PRECISION` | keep | unchanged |
| `OP_VIDEO_ENGINE_FRESH_SLOTS` | keep | unchanged |
| `OP_VIDEO_ENGINE_IMAGE` | keep | unchanged |
| `OP_VIDEO_ENGINE_SLOTS` | keep | unchanged |
| `OP_VIDEO_ENGINE_URLS` | keep | unchanged |
| `OP_VIZ_MAX_N` | keep | unchanged |
| `OP_VIZ_PROJECTION_ENABLED` | move into the app | Project settings > Features > Map of the vectors |
| `OP_VLM_API_KEY` | move into a secret file | `secrets/vlm/env_endpoint` |
| `OP_VLM_CROP_MAX_SIDE` | keep | unchanged |
| `OP_VLM_EXTERNAL_POLICY` | keep | unchanged |
| `OP_VLM_HTTPX_KEEPALIVE` | keep | unchanged |
| `OP_VLM_HTTPX_MAX_CONNECTIONS` | keep | unchanged |
| `OP_VLM_JSON_MODE` | keep | unchanged |
| `OP_VLM_MAX_IMAGES_PER_CALL` | keep | unchanged |
| `OP_VLM_MODEL` | keep | unchanged |
| `OP_VLM_OPEN_IMAGES_PER_CALL` | keep | unchanged |
| `OP_VLM_POLL_S` | keep | unchanged |
| `OP_VLM_PROVIDER` | keep | unchanged |
| `OP_VLM_SECRETS_DIR` | keep | unchanged |
| `OP_VLM_TEMPERATURE` | keep | unchanged |
| `OP_VLM_URL` | keep | unchanged |
| `OP_VLM_WAIT_S` | keep | unchanged |
| `OP_VLM_WORKER_METRICS_PORT` | keep | unchanged |
| `OP_WORKER_METRICS_PORT` | keep | unchanged |
| `PE_CROP_MODEL` | keep | unchanged |
| `PE_CROP_SIZE` | keep | unchanged |
| `PE_IMAGE_MODEL` | keep | unchanged |
| `PE_TEXT_MODEL` | keep | unchanged |
| `PHONE_UPLOAD_PORT` | keep | unchanged |
| `PROMETHEUS_IMAGE` | keep | unchanged |
| `PROMETHEUS_PORT` | keep | unchanged |
| `PUBLIC_API_PREFIX` | refuse | deleted when it is `/curation`, else the upgrade stops |
| `PUBLIC_TRITON_API_URL` | rename | `PUBLIC_API_URL` |
| `S3_LOCAL_IMAGE` | keep | unchanged |
| `S3_LOCAL_PORT` | keep | unchanged |
| `SEGMENTER_COMPILE` | drop | the line is deleted |
| `SEGMENTER_DEVICE` | drop | the line is deleted |
| `SEGMENTER_ENABLE_MASKS` | drop | the line is deleted |
| `SEGMENTER_GPU_ID` | keep | unchanged |
| `SEGMENTER_INSTANCES` | drop | the line is deleted |
| `SEGMENTER_PORT` | keep | unchanged |
| `SEGMENTER_SHARED_WEIGHTS` | drop | the line is deleted |
| `TRITON_GPU_ID` | rename | `FRAME_ENGINE_GPU_ID` |
| `TRITON_GRPC_PORT` | drop | the line is deleted |
| `TRITON_HTTP_PORT` | drop | the line is deleted |
| `TRITON_METRICS_PORT` | drop | the line is deleted |
| `TUSD_IMAGE` | keep | unchanged |
| `VALKEY_EXPORTER_IMAGE` | keep | unchanged |
| `VALKEY_IMAGE` | keep | unchanged |
| `VIDEO_ENGINE_0_GPU_ID` | keep | unchanged |
| `VIDEO_ENGINE_0_METRICS_PORT` | keep | unchanged |
| `VIDEO_ENGINE_1_GPU_ID` | keep | unchanged |
| `VIDEO_ENGINE_1_METRICS_PORT` | keep | unchanged |
| `VLM_CATALOG_ID` | keep | unchanged |
| `VLM_CHAT_TEMPLATE` | keep | unchanged |
| `VLM_DTYPE` | keep | unchanged |
| `VLM_EXTRA_ARGS` | keep | unchanged |
| `VLM_GPU_ID` | keep | unchanged |
| `VLM_GPU_MEMORY_UTILIZATION` | keep | unchanged |
| `VLM_GPU_TOTAL_MIB` | keep | unchanged |
| `VLM_IMAGE` | keep | unchanged |
| `VLM_LIMIT_MM_IMAGES` | keep | unchanged |
| `VLM_MAX_MODEL_LEN` | keep | unchanged |
| `VLM_MODEL` | keep | unchanged |
| `VLM_PORT` | keep | unchanged |
| `VLM_REASONING_PARSER` | keep | unchanged |
| `VLM_REVISION` | keep | unchanged |
| `VLM_SERVED_MODEL_NAME` | keep | unchanged |
| `YOLO_MODEL` | keep | unchanged |
<!-- settings-table:end -->

## Services and images

| Change | Class | Step and test | Your action |
|---|---|---|---|
| `triton-server`, `triton-sdk`, and the home layout's `worker` and `worker-fast` are gone; `engine-build` is new | A | the start runs `docker compose up -d --remove-orphans` after `compose_stop_inactive`. `tests/installer/test_compose_stop_inactive.py`, acceptance phase `upgrade_layout` (no `worker` or `worker-fast` left) | None |
| The Triton image stays in Docker's image store | A (nothing runs it) | none needed | Optional: `docker image rm` the old Triton image to free disk |
| The segmenter is the Rust `op-segmenter` and reads SAM 3 files from `${OP_MODEL_CACHE_DIR}/sam3` | A | the installer fetches and checks them with the install's HuggingFace token (`scripts/lib/segmenter_weights.sh`, `tests/installer/test_segmenter_weights.py`) | Keep the token the 0.7.0 install used (`HF_TOKEN_FILE`) |
| Every gRPC port of the frame engine asks for a sign-in; new `secrets/engine/` (clients file, the product's secret), a second network `engine_net` on the engine, and port 4620, closed until `engine-clients publish` | A for the product; C for a script of yours that called the engine directly | `ensure_control_plane_secrets` makes the files and `up -d` recreates the engine and its callers. `tests/installer/test_control_plane_secrets.py`, `tests/compose/test_engine_callers_env.py` | None for the product. A script of your own makes a client (`./openprocessor engine-clients add NAME`) and sends the sign-in |
| The model-export worker starts on every install with the `core` tier | A | the installer turns on the compose profile `export` | A library-only install downloads a larger image |

## Model files

| Change | Class | Step and test | Your action |
|---|---|---|---|
| With no `OP_MODEL_CACHE_DIR` the source weights are in `./cache/pytorch_models` (were `./pytorch_models`) | A | `model_cache_move_weights` (`scripts/lib/bind_dirs.sh`) renames the folder once before the plate model rename (a copy compared byte for byte, then removed, across disks); it refuses and changes nothing when both places hold different files. `tests/installer/test_weights_move.py`, `tests/release/test_acceptance_upgrade.py` | None; with both folders filled, keep the weights you want in `cache/pytorch_models` and run the upgrade again |
| Triton engines (`model.plan`) are replaced by the engine's own weights (`model.safetensors`, `model.json`) | A | the upgrade runs every model group of the install's tiers: each checkpoint is fetched from its publisher, checked against its pinned SHA-256 and converted (`model_setup_run_groups`, `tests/installer/test_model_setup.py`) | None, with internet access (next row) |
| The model files come from their publishers, not from this project's release | C | a 0.7.0 model cache holds the release's ONNX files, not the publishers' checkpoints, so the first 0.8.0 install of each group downloads them once | The upgrade needs internet access. With none, a model group fails and the summary names it; the engine cannot serve it until `./openprocessor models install` runs with access |
| The plate models are `plate_detector` and `plate_reader` (were `identity_text_detector`, `identity_text_reader`) | A | `migrate_model_renames` copies the supplied detector (the old copy stays), moves the model folders and renames the preload list; revisions `0075` and `0076` rename the stored names. `tests/installer/test_model_renames.py`, `tests/installer/test_plate_detector_group.py` | None |
| A detector you uploaded (`POST /models/upload`) or a model you promoted from a training run in 0.7.0 | A (C when the source file is gone) | its folder holds only a 0.7.0 engine, which 0.8.0 cannot load. The installer takes each such model out of `OP_MODEL_PRELOAD` before the start and, once the stack is healthy, converts it again in the same version folder (`scripts/lib/legacy_models.sh`, `export/convert_legacy.py`): an uploaded model from its checkpoint in `pytorch_models/`, a promoted one from the checkpoint of the run behind its live promotion; a converted model goes back into the list. Deleting a model of the list, or the project that promoted it, is refused (409 `model_in_start_list`) until it is out of the list. `tests/installer/test_legacy_models.py`, `tests/export/test_convert_legacy.py`, `tests/models/test_upgrade_in_place.py`, `tests/promote/test_promoted_artifact_key.py` | None, unless the install summary names a model whose source file is gone: upload it again with `POST /models/upload`, or promote the run again with `POST /curation/projects/{project}/train/promote/{job_id}` and `"overwrite": true`; `./setup-openprocessor.sh --repair` retries |
| Old engine files (`model.plan`) stay in `models/` | A (not read) | none | Optional: delete them to free disk |

## Models and cards

| Change | Class | Step and test | Your action |
|---|---|---|---|
| The default detector is `yolo26_small_trt`; the old default stays installed and loads when a profile names it | A, C for a script that relies on the model of a default `/detect` | an upgraded install follows the new default unless a person chose another detector | Name the detector if you need the old one |
| `OP_MODEL_ON_DEMAND` is retired: every model loads on first use, and models load by task | A | the upgrade removes the line; `OP_MODEL_PRELOAD` only says what is warm at start | None |
| Plate finding needs a plate detector you supply; none is published | A | an upgraded install that holds a supplied plate detector keeps reading plates, unless the privacy setting of the library or project turns them off (`settings_import_keep_plate_models`; `tests/installer/test_settings_import_run.py`) | None |
| The two plate models are turned off by default and are turned on under Models | A | an upgrade that holds a supplied plate detector keeps them on; any other install has them off | None; after supplying a detector later, turn it on under Models |
| Every model has an on/off switch on the Models screen (Settings, Administration); a call that names a model that is off answers 409 `model_disabled` | A | every model but the plate models starts on | None |
| A 12 GB card (11,264 MiB free or more) gets the `small` profile | A | the installer plans the profile again | None |
| On a card that cannot hold every model at once, an idle model is unloaded to make room | A | the next task that needs it loads it again | Expect a pause of a few seconds when tasks alternate |
| The upgrade builds every engine once for your card: about an hour for the full set on first upgrade; a later repair or reinstall reuses them | A | the upgrade's engines step | Allow about an hour for the first upgrade |
| The installer writes `.install/timings-<utc>.tsv`, one row per step | A | — | None |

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
| The columns and the settings key that held the old server name are renamed (`served_name`, `served_version`, `image_model`, `text_model`, `model_residency`), with the same keys in stored job records | A | revision `0110_served_names`. `tests/db/test_migration_0110_served_names.py` (pending the wave run) | None |
| A person remembers the person a regroup gave its faces to (`entities.successor_key`, empty at first) | A | revision `0111_person_successor`, a nullable column and a partial index | None |
| Uploads through a share link are counted on the link when they are stored; one in progress holds its places in a new table | A | revision `0115_share_upload_reservations`, an empty table; stored counts are kept. `tests/db/test_upgrade_from_release.py` | None; a link that reads full after a crash in 0.7.0 needs a higher limit |
| Models gain the columns `purpose` and `source_sha256` | A | revision `0107_model_purpose`; the upgrade moves the data | None |
| A restore point taken by 0.7.0 | A by design | the restore checks the dump's revision is in the chain, restores it and runs the revisions up to the head (`src/services/backup/dump_restore.py`); no test restores a 0.7.0 dump yet (proposed) | None |
| Revisions `0098_drop_unused_schema` and `0099_drop_unbuilt_research` drop `upgrade_runs`, unused columns and the research tables and columns no feature was built on (calibrations, backend validations, evaluation runs, cluster naming and loop preset columns, `cluster_memberships.state`) | A | applied by `db-migrate`; the downgrade adds the columns back empty | None |

### Classes renamed in 0.7.0

In 0.7.0 a label held the class name, and a rename changed only the class. After the upgrade a rename records the old
name, and the upgrade repairs renames made before it: it reads the stored labels, records each old name they prove
and recomputes each repaired project. There is nothing for you to run. `db-migrate` reads the labels once, for two
minutes at most. The background scheduler then reads what is left, reads them a second time one hour later (a 0.7.0
process still running could rename a class after the first reading) and queues each recompute. A recompute run by a
0.7.0 worker that was still up does not count: it is queued again in a later hour. An error is logged and does not
stop the upgrade. `tests/db/test_class_rename_repair.py` (pending the wave run). The release round's upgrade renames a
class on 0.7.0 and checks it after the upgrade (`upgrade_seed`, `upgrade_carry`).

| Your case | After the upgrade |
|---|---|
| You renamed a class and at least one label, or one answer of the vision model, holds the old name | Recovered for every item, frozen test items included |
| You then added a new class under the old name, and labels moved to it | **Labels move back** to the renamed class. What you labeled in the new class stays there. A new class made to get the labels back is left with only its own |
| You renamed a class and nothing holds the old name | Nothing is lost. A detector that still says the old name creates a new class at the next ingest: merge that class into the renamed one |
| A class known only from the combined replies of the vision model on region boxes | Not repaired: run the vision model again for those items |
| An old frozen test item whose name has since been given to a second class | No class, marked `class_unresolved`, unless its own records say which class it was. Label it again, or merge the two classes if they are the same thing: a merge computes such items again |
| Any rename the repair did not find, with the old name not reused | Rename the class back: the labels show the old name again, and an item left without a class gets it when it is next computed. Renaming it forward again is then safe |

The recompute counts the items left without a class in its job result (`class_unresolved`). No screen shows why an
item has none. A merge is refused while the class merged away holds frozen test items: merge the other way round,
or label the items again.

Limits of the repair:

- A recompute that fails or is stopped is queued again 24 hours later, until one finishes; there is no limit on
  the number of tries. Its error is on the job (`GET /curation/projects/{project}/jobs`). A large project is
  recomputed in several turns of ten minutes, and each goes on where the last one ended.
- A project that is archived or paused is recomputed when it is active and running again.
- A 0.7.0 process left running for more than an hour after the upgrade can rename a class that the second reading
  has passed, and that rename is not repaired: leave none up.
- A detection that said `car` before a new class `car` was added is judged, in the accuracy audit, against the new
  class when it is computed again.
- A reviewed negative stores names only. Once a name has been given to a second class, a negative that names it is
  left out of an export and counted as `negative_frames_skipped_partial`.

Known limit, unchanged from 0.7.0: if a class of a source project is renamed while a combine of it is running, the
combine skips the remaining items of that class. Do not rename classes of a source during a combine.

## API, command line and clients

| Change | Class | Step and test | Your action |
|---|---|---|---|
| Cropwright, the web app | A | ships in the same release | Reload the browser tab after the upgrade |
| Names that carried the old model server's name: request fields `triton_name` and `triton_model` are `served_name` and `served_model`; response fields `triton_status`, `triton_loaded`, `triton_unloaded`, `unloaded_from_triton` are `frame_engine_status`, `frame_engine_loaded`, `frame_engine_unloaded`, `unloaded_from_frame_engine`; the health key and the backend value `triton` are `frame_engine` | C | an old request field or backend value answers 422 naming the new one (`tests/test_renamed_request_fields.py`) | A script or monitor of your own uses the new names |
| Error codes `triton_name_invalid`, `triton_name_reserved_separator`, `triton_unreachable`, `triton_deadline_exceeded`, `triton_unavailable` are `served_name_invalid`, `served_name_reserved_separator`, `frame_engine_unreachable`, `frame_engine_deadline_exceeded`, `engine_unavailable` | C | | A client that branches on a code uses the new one |
| The bake-off flag `--triton-model` is `--served-model`; a profile key `triton_model` is `served_model` | C | | Rename it in your own commands and profiles |
| The engine metric `op_frame_engine_triton_call_errors_total` is `op_frame_engine_model_call_errors_total` (same labels) | C | | A dashboard or alert of your own reads the new name |
| Identity text is plate text on the wire: routes under `/plate_text/` and `/library/photos/{image_id}/plate_text`, fields `plate_text*`, error codes `plate_text_*`, export option `include_plate_text`, job kinds `library_plates` and `plate_text_purge` | C | the old routes answer 404 and the old fields 422 | A script or client of your own uses the new names |
| Request fields that are gone answer 422: `formats` of model upload and export, `embedded_nms` of a model test, `fp16` of promote, `output` of an ingest detector, `clustering` of the ingest policy, `run_on_ingest` of an open-vocabulary set, `embedding.mode` `lazy` and `none` | C | refused with the field named | Drop the field (the processing choice replaces the policy switches) |
| `GET /models/status` loses `triton_trt` and `triton_trt_end2end` and gains `served` | C | — | A monitor that read the old fields reads `served` |
| Three lists page by cursor: bulk ingest failures, cluster representatives, dataset import entries (`next_cursor` replaces `offset` or `page`) | C | — | Follow `next_cursor` |
| Command line: the command `identity-text purge` is `plate-text purge`; the command `download status` and the make targets `download-face-models` and `download-paddleocr` are gone | C | — | Update scripts that call them |
| The `/v1` twins of the core API and the core `/clusters` routes are gone (`/v1/detect` is `/detect`); `GET /health` is gone | C | a `/v1` path answers 404 | Call the unversioned path; call `/ready` in place of `/health` (`/curation/health` stays) |
| `/ingest`, `/ingest/batch`, `/ingest/directory` take one `stages` object in place of `enable_detection`, `enable_clip`, `enable_faces`, `enable_ocr`, `detect_near_duplicates`, `defer_heavy_ops`; `/analyze` and `/analyze/batch` take a `plan` in place of their flags | C | a removed flag answers 422 naming its replacement | Send `stages` or `plan` (examples in `CHANGELOG.md`, Changed) |
| The evaluations route of an embedding space and the promote request body are gone | C | — | Promote with no body |
| Five routes nothing called are gone (the connection-pool diagnostic, the legacy crop-label delete, the batch regions write, the UMAP rebuild and the source-object presign; the replacements are in `CHANGELOG.md`, Removed) and the `max_workers` parameter of `POST /ocr/batch` | C | — | Use the replacement the changelog names |

## Phones

| Change | Class | Step and test | Your action |
|---|---|---|---|
| A phone app of 0.7.0 against a 0.8.0 server | C | the 0.7.0 app refuses an answer with a field it does not know, and 0.8.0 adds fields to three answers it reads: the phone config (`hint_kinds`), the verify answer (`reason`, `recheck_after_s`, the result `processing`) and the answer to its device report. It cannot connect and it backs up nothing; what it stored on the phone and in the library stays | Update the app on every phone after the server; the phone stays connected |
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
- **Update the phone apps right after the server.** A 0.7.0 phone app backs up nothing to a 0.8.0 server, and a 0.8.0
  phone app cannot report to a 0.7.0 server. The phones stay connected and the next backup sends what is missing.
- **Models.** The default detector is YOLO26, every model loads when a task needs it (a small card pauses a few
  seconds when tasks alternate), plate reading is off unless your install already holds a plate detector, and the
  upgrade builds every engine once for your card: about an hour for the full set, and a later repair or reinstall
  reuses them.
- **Breaking API changes**: `GET /health`, the core `/clusters` routes and every `/v1` twin are gone; the legacy request
  flags of the ingest and analyze routes are replaced by `stages` and `plan`; the embedding-space evaluations route
  and the promote body are gone; the API prefix is fixed at `/curation`.
- **Classes you renamed**: the upgrade repairs them and recomputes those projects. Labels that had moved to a new
  class with the old name **move back** to the renamed class.
- **`.env` is short now**: moved settings are imported into the app by the upgrade, four secrets become files under
  `secrets/`, and the old file is kept as `.env.pre-0.8.0`.
- **The image engine asks for a sign-in.** The upgrade makes `secrets/engine/` and the product's own client; a script
  of yours that called the engine's gRPC port needs a client of its own (`./openprocessor engine-clients add`).
- **Scripts and clients of the API**: identity text is plate text in routes, fields and error codes; removed request
  fields answer 422; three lists page by cursor; `--gpu-plan triton=N` is `engine=N`; the command
  `identity-text purge` is `plate-text purge`.

The full list, with what the upgrade does for each change: `docs/releases/upgrade_0.7.0_to_0.8.0.md`.
