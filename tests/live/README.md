# Live suite: what each module needs

The live suite (`tests/live/`, harness in `docker/test/README.md`) runs against one stack. Which
modules may run beside others is recorded in `_classes.py` and checked offline by
`tests/test_live_classification.py` (a module in no set fails; an isolated module that uses a
stack-acting helper fails). A module not in `ISOLATED` gets the `live_serial` marker.

Run it in two parts (pytest-xdist 3.8.0; `--dist loadfile` keeps every file on one worker, so a
module-scoped project fixture is built once and a file's tests keep their order; see
https://pytest-xdist.readthedocs.io/en/stable/distribution.html):

```bash
.venv/bin/python -m pytest tests/live -q --no-cov -m 'live and not live_serial' -n 3 --dist loadfile
.venv/bin/python -m pytest tests/live -q --no-cov -m 'live and live_serial'
```

The session fixture `seeded` wipes and reseeds the stack; under xdist the first worker does it and
the others wait on a `fcntl` lock (the recipe of the pytest-xdist how-to, "Making session-scoped
fixtures execute only once"). The other session fixtures only read, or reset a mode no isolated
module sets.

## Reading the record

The harness reads the record (PostgreSQL), not the search service, for its set-up. `seeded` waits
until the `default` project holds at least 400 `items` rows; a test counts a project's rows with
`_ingest_support.count_rows(slug, table)` and waits with `wait_for_rows(slug, table, at_least,
timeout_s)` (also methods of the `ingest_project` handle). Both go through `_compose.psql`: `psql` as
the superuser inside the postgres container, so no port is published and no password is read, and
the statement filters on the project's `project_id`. The table must have a `project_id` column.

A test reads an item as `GET /crops/{id}` serves it (`_record.item_doc`), its decisions as
`GET /crops/{id}/history`, and a seeded cohort's members by `_record.cohort_crop_ids(prefix)` (the seed
names each object by cohort and member number). The few facts no route serves are read with `psql`:
the serving partition's placement of an item (`_record.placement`, `box_placements`, `placements`), a
claim's payload (`newest_claim_payload`), the photo rows of a project (`photo_rows`) and row counts
with a condition (`count_rows(slug, table, where)`). No project owns a search index.

## Stack guard (return code 4)

Around every test of a stack-acting module (`_classes.STACK_ACTING`) the autouse fixture
`stack_healthy_around_stack_acting_tests` (`conftest.py`, logic in `_heal.py`) checks that `api`,
`jobs-worker`, `periodic-worker` and `jobs-beat` run and are healthy. If not, it heals once
(unpause, `up -d`, wait for health; every step is tried even when an earlier one times out) within
about 6 minutes, and otherwise ends the session with `pytest.exit(..., returncode=4)` and a table of
each service's State, Health and ExitCode. Preflight refusals stay code 3. Stack-acting modules run
without xdist (second command above); in an xdist worker the guard fails the test instead of
exiting, because the xdist docs do not say what `pytest.exit` does in a worker.

When you see code 4: check the Docker daemon first (`docker info`; a stalled daemon makes compose
calls hit their timeout), then the service the message names (`docker compose -p <project> ps -a`,
its logs). A job wait that times out while the job is `queued` prints the same service table.

## Classes

(a) isolated: its own project only, data read by its project or a unique id.
(b) stack-acting: stops, restarts, kills or reconfigures a service, switches a fake's mode, or
asserts stack-wide state.
(c) unsure: works on the seeded `default` project (shared cohorts, class registry, settings) or
starts a container of its own; stays serial until each test is shown to touch only what it creates.

| Module | Class | Line that decides it |
|---|---|---|
| test_class_registry_live | a | module `ingest_project('classrace')`; `compose('exec', ...)` starts eight processes in the api container that write only that project's registry |
| test_live_bucket_media | a | `ingest_project('s3media', kind='library')`; reads only its `projects/<key>/` prefix of the store bucket and its own video routes; needs both S3 overlays (marked `live_s3` or `live_direct`, run by tier `py-live-s3` and deselected from `py-live`) |
| test_live_bucket_store | a | `ingest_project('bucket')` and a library project of its own; reads only their `projects/<key>/` prefixes of the bucket and a `probe/` key; needs both S3 overlays (`compose.s3.yml` and `compose.store-s3.yml`, named in `VERIFY_COMPOSE_OVERLAYS`): marked `live_s3` or `live_direct`, run by tier `py-live-s3` and deselected from `py-live` |
| test_live_combine | a | `ingest_project` x2 plus a combine target; the project list is filtered to the target |
| test_live_crop_space | a | `ingest_project('cropspace')` |
| test_live_derived_files | a | `ingest_project('derived')`; reads its own project's folder of the store; `compose('exec', ...)` only removes that folder's files |
| test_live_detector_catalogue | a | `ingest_project('catws')` and `ingest_project('catlib', kind='library')`; the `default` project promotes one model it shares with nobody (its own train and promote routes, as `test_live_train_promote` does) and the test reads only its own projects' vocabulary and video choice |
| test_live_detector_class | a | module `ingest_project('detcls')` |
| test_live_direct_upload | a | `ingest_project('direct')` and `ingest_project('directcap')`; reads only their `projects/<key>/` and `incoming/<slug>/` prefixes of the bucket; needs both S3 overlays and `OP_UPLOAD_DIRECT=true` with a public S3 address the test host reaches (marked `live_s3` or `live_direct`, run by tier `py-live-s3` and deselected from `py-live`) |
| test_live_ingest | a | module `ingest_project('ingest')`; the events stream is the project's own (`{project.prefix}/events`) |
| test_live_ingest_profiles_list | a | creates and deletes its own project with a unique slug; lists only that project's ingest profiles, through the front and on the Python API's port (`compose.py-api.yml`) |
| test_live_preset_documents | a | `ingest_project('preset')`; the one deployment-wide kind uses a unique name |
| test_live_region_drain_narrowed | a | `ingest_project('narrow')`; `/ingest/region_drain` of its project |
| test_live_s3_combine | a | `ingest_project('s3cmbsrc')` plus its own combine target; objects live in its own bucket prefix; needs the S3 overlay (`_classes.NEEDS_S3_OVERLAY`) |
| test_live_s3_library | a | `ingest_project('s3lib', kind='library')`; objects live in its own bucket prefix; needs the S3 overlay (`_classes.NEEDS_S3_OVERLAY`) |
| test_live_s3_sources | a | `ingest_project('s3src')`; objects live in its own bucket prefix; needs the S3 overlay (`_classes.NEEDS_S3_OVERLAY`): marked `live_s3`, run by tier `py-live-s3` |
| test_live_storage_move | a | a temporary folder moved into its own `storage-move-<id>/` key prefix of the harness bucket, removed at the end; needs the S3 overlay (`_classes.NEEDS_S3_OVERLAY`): marked `live_s3`, run by tier `py-live-s3` |
| test_live_search | a | module `ingest_project('search')` |
| test_live_training_set_export | a | `ingest_project('tsexport')`; the export and its status are the project's own |
| test_queue_delivery | a | own jobs and unique task ids; `compose logs` and `psql` are read-only (the filter is the id) |
| test_control_plane_smoke | b | `_compose.kill('jobs-worker')` (l.149), Postgres and broker restarts |
| test_job_load | b | `start_burst` of jobs and replica-count compose calls (l.85) |
| test_job_recovery_real_handlers | b | `_compose.kill('jobs-worker')` (l.176), pause, `restart api` (l.282) |
| test_live_assist_loop | b | `fake_vlm.post('/__control', ...)` (l.371) |
| test_live_bulk_restart | b | `_compose.compose('restart', 'api')` (l.68) |
| test_live_engine_unavailable | b | `engine_refuses(...)` (l.59, l.106) |
| test_live_models_promote | b | asserts the whole `/models/exports` list is unchanged (l.59-66) |
| test_live_restore | b | a restore swaps the stack's database for the kept one and back (`/curation/backup/restore`, undo, discard) |
| test_live_train | b | `docker_ps_snapshot()` of the whole project (l.71) |
| test_live_train_promote | b | deployment-wide `/models/` list (l.45) and a train on `default` |
| test_live_training_set | b | `_compose.compose('restart', 'api', ...)` (l.49) |
| test_live_upload_store | b | `_compose.compose('restart', 'front', 'api')` (l.155) |
| test_live_vlm | b | `compose('up', '--force-recreate', 'api')` (l.273), `fake_vlm` mode |
| test_one_vs_n | b | `reconfigure(...)`; leaves the stack scaled for the next one, both run last (`_classes.ON_SCALE_OVERLAY`), the session restores it |
| test_sse_across_replicas | b | `ensure_scaled(...)`: keeps the scaled stack, or builds it when run alone |
| test_live_annotation, test_live_capture_map, test_live_classes, test_live_clusters, test_live_concurrent_claims, test_live_embedding_state, test_live_export, test_live_generic_detector, test_live_images, test_live_labels, test_live_ocr, test_live_open_vocab, test_live_paging, test_live_regions, test_live_seed_from_detector, test_live_served_facts | c | `api_client` / `INDEXES` / `PROJECT_PREFIX`: the seeded `default` project, which they read and several change (classes, labels, regions, holdout) |
| test_video_burn_fallbacks, test_video_burn_packets, test_video_burn_pixels, test_video_burn_resume, test_video_burn_sync | c | ffmpeg in `media-transcode-worker` on its card, one report cache per session; marked `live_burn` (`_classes.NEEDS_MEDIA_GPU`), run by tier `py-live-burn` on the GPU stack with `compose.media-gpu.yml` and `VIDEO_SET_V_ROOT`, deselected from `py-live` and `py-live-serial` |
| test_vision_large_page, test_vision_masks, test_vision_route_parity | c | the shared service on the real engine: loads and unloads its models, reads its memory gauges and times its calls, one card (`test_vision_masks` also the real segmenter on another, `compose.real-segmenter.yml`); marked `live_engine` (`_classes.NEEDS_REAL_ENGINE`), run by tier `py-gpu` on the GPU stack (`compose.real-engine.yml` publishes the engine's ports on loopback), deselected from every other run |
| test_live_region_text | c | own project, but `compose('run', ...)` starts a detection worker container (l.55) |
