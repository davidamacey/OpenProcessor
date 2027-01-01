# OpenProcessor `/curation` API contract

Reference for the `/curation` HTTP API as it is on this branch (0.6.0 plus the `[Unreleased]` changes). The generated
OpenAPI document `contracts/openapi/curation.json` is the source of truth for
routes and schemas. The JSON/TypeScript helpers in `contracts/json/` and
`contracts/ts/` are generated from the same code. This document adds the
semantics that a schema cannot carry: ordering, locking, error codes,
concurrency tokens and which route to call for which job.

The API is generic. Cropwright is one consumer. Nothing here is specific to a
domain, a model vendor or a frontend.

- [Conventions](#conventions)
- [Error model](#error-model)
- [Projects and lifecycle](#projects-and-lifecycle)
- [Settings, config store and capability discovery](#settings-config-store-and-capability-discovery)
- [Keymap](#keymap)
- [Prompt packs](#prompt-packs)
- [Region profiles](#region-profiles)
- [VLM endpoints, catalog and activation](#vlm-endpoints-catalog-and-activation)
- [Items and the item wire format](#items-and-the-item-wire-format)
- [Crops: browse, label, undo](#crops-browse-label-undo)
- [Regions: multi-box edits and queues](#regions-multi-box-edits-and-queues)
- [Review queues](#review-queues)
- [Classes](#classes)
- [Clusters](#clusters)
- [VLM labeling and the auto-label pipeline](#vlm-labeling-and-the-auto-label-pipeline)
- [Ingest](#ingest)
- [Ingest profiles, ingest sources and other route families](#ingest-profiles-ingest-sources-and-other-route-families)
- [Dataset import](#dataset-import)
- [Reprocess](#reprocess)
- [Export](#export)
- [Training, promote and models](#training-promote-and-models)
- [Bake-off](#bake-off)
- [Scores, selection, projection, probe, search, stats](#scores-selection-projection-probe-search-stats)
- [Images](#images)
- [Events](#events)
- [The lock rule](#the-lock-rule)
- [Class identity](#class-identity)
- [Breaking wire changes](#breaking-wire-changes)

## Conventions

### Prefix and project scoping

- Every path starts with the fixed prefix `/curation` (`CURATION_PREFIX`, in
  `src/config/curation.py`); it is not a setting.
- Data and per-project configuration live under
  `/curation/projects/{project}/...`. In the tables below these paths are
  written without that prefix. For example `/crops` means
  `/curation/projects/{project}/crops`.
- Deployment-wide routes are written in full: `/curation/health`,
  `/curation/events`, `/curation/projects`, `/curation/projects/combine*`,
  `/curation/vlm/*`.
- There is no unscoped alias of a project route and no vendor-named alias.
- `{project}` is a slug (see [Projects and lifecycle](#projects-and-lifecycle)).
  A slug that does not name a project is `404 project_not_found`, never
  `422`.
- A project is bound before the handler runs. A project that is `building`,
  `deleting` or `failed` cannot be bound (`409`). An `archived` project, or a
  project bound while the project registry is stale, is bound read-only: every
  non-GET method answers `409 project_archived` or `409 project_read_only`.

### Concurrency tokens

Writes that replace a stored document carry the revision that the client
loaded. A stale token is `409`.

| Token | Where | Stale answer |
|---|---|---|
| `expected_revision` (int) | project PATCH/archive/unarchive/clone_settings, pack/profile/VLM-endpoint PUT, `DELETE ...?expected_revision=`, keymap PUT/reset (also `If-Match: "keymap:N"`), model sharing | `409 revision_conflict` (`current_revision` in the body) |
| `expected_active` (`{name, revision}`) | activate, rollback, deactivate of a pack, profile or VLM endpoint | `409 active_conflict` (`current` in the body) |
| `expected_region_revision` (int) | per-item box writes (`PUT /crops/{crop_id}/regions`, `PATCH /crops/{crop_id}/regions/{box_id}`, `POST /regions/batch_box_state` via `expected_region_revisions`) | `409 region_conflict` (`current_region_revision`, `current_box_ids`, `item`) |
| `expected_preview_sha` | `POST /curation/projects/combine` | `409 preview_stale` |
| `expected_import_key` | `POST /datasets/imports` | `409 dataset_changed` |

Every stored document also serves an `etag`. Single-document `GET` routes
send it as the `ETag` header.

### Revisioned documents

Prompt packs, region profiles and VLM endpoints are immutable revisions:
every save is a new revision number, numbers are never reused, and
`GET .../{name}/revisions[/{revision}]` reads history. Documents have a
`source`: `builtin`, `file`, `template`, `env`, `registered` or `stored`. Only
`stored` documents can be saved or deleted; the others are `read_only`
(`403 read_only`). Clone one to get an editable copy.

### Paging and ordering

- `GET /crops`, `GET /review/{tab}`, `GET /regions`, `GET /regions/training_candidates`,
  `GET /classes/{class_id}/crops` page with `cursor` and `limit`. A page
  carries `total`, `limit` and `next_cursor` (`null` on the last page). Pass `next_cursor` back
  as `cursor` to read the next page, as deep as the list goes. A cursor belongs to the sort that
  served it: another sort refuses it with `400 cursor_invalid`. The `outliers` and `diverse`
  orders of `GET /crops` rank in memory and serve one bounded page with `next_cursor: null`.
- Every queue ends in a `crop_id` ascending tie-break, so pages are stable.
- Read endpoints fail closed: a backend outage is `503`, never an empty or
  zero answer.

### Write conventions

- Request models that write region state use `extra='forbid'`: an unknown key
  is `422`.
- A human class or region write never takes its provenance from the client
  beyond the documented `label_source` / `region_label_source` values. The
  server stamps `class_source: "human"` itself.
- Class names, slugs and pack/profile names follow the patterns served by the
  relevant `schema`/`limits` field; the pattern is part of the response, not a
  client constant.

## Error model

Routes of the project, config-store, dataset, reprocess, combine, VLM and test
surfaces raise a typed body:

```json
{"detail": {"error": "revision_conflict", "message": "...", "current_revision": 4}}
```

`error` is one of the codes below. Extra fields depend on the code (`project`,
`current_revision`, `current`, `report`, `issues`, `unmapped`, `valid_ids`,
`projects`, `jobs`, `crop_ids`, `endpoint`, `activate_via`, `limit`,
`requested`). `report` is a `ValidationReport` (`ok`, `errors[]`, `warnings[]`,
`force_allowed`; an issue has `code`, `severity`, `message`, `field`, `detail`,
`bypassable`).

Error bodies carry no exception class name: a 500 and the frame-engine-unavailable 503 hold
`detail` and `request_id` only (the server log records the class). `/curation` JSON bodies
carry no `total_time_ms` or `request_id`; the `X-Request-ID` response header remains, and `X-Process-Time`
(sent to a signed-in person or key only, never to a stranger or a link visitor, so an answer's time
tells nothing about a share link), and core inference routes keep the body keys.

A singleton job that is already running answers `409` with the family's busy code
(`reprocess_busy`, `import_busy`, `assist_busy`, `assist_loop_busy`, `label_op_busy`, or a
plain 409 for scores, selection and projection). If the database cannot be reached to take the
job lease the start answers `503`. `POST /search/object` (a core route) answers
`422 object_class_not_indexed` for a box whose class is neither a vehicle nor a person.

Older routes (crops, classes, review, export, training, clusters) raise
`{"detail": "<string>"}` or `{"detail": {"error": "<code>", ...}}`. Validation
failures of a request body are the standard FastAPI `422` list.

| Status | Codes |
|---|---|
| `404` | `project_not_found`, `not_found`, `ingest_source_not_found`, `unknown_revision`, `model_not_found`, `crop_not_found`, `image_not_found`, `import_not_found`, `combine_not_found`, an export artifact that is not whitelisted or not present, `unknown_box_id` |
| `403` | `read_only` (a non-stored pack, profile or endpoint), region-detector models in `DELETE /models/{model_name}` |
| `409` | `crop_not_embedded`, `box_not_embedded` (`GET /search/similar`), `project_archived`, `project_read_only`, `project_building`, `project_deleting`, `project_failed`, `project_busy`, `model_in_start_list`, `project_protected`, `slug_taken`, `slug_deleting`, `slug_retired`, `last_active_project`, `shard_budget_exceeded`, `invalid_transition`, `target_not_empty`, `clone_source_not_ready`, `in_use`, `name_conflict`, `revision_conflict`, `active_conflict`, `no_previous`, `previous_deleted`, `no_active_profile`, `preview_stale`, `assist_loop_running`, `audit_no_candidates`, `detector_in_use`, `project_owned_model`, `webhook_disabled`, `combine_not_resumable`, `import_busy`, `import_resumable`, `import_not_resumable`, `import_not_undoable`, `protected_by_model`, `dataset_changed`, `reprocess_busy`, `class_hotkey_conflict`, `hotkey_taken`, `region_conflict`, `vlm_not_configured`, `vlm_endpoint_unavailable`, `no_local_vlm`, `finish_in_progress`, `no_classes`, `model_disabled` |
| `413` | `upload_too_large` (also `POST /search/image`: over `OP_SEARCH_IMAGE_MAX_BYTES`, or too many pixels for the engine), an upload or batch over its per-request limit |
| `422` | `validation_failed`, `slug_invalid`, `confirm_mismatch`, `combine_invalid`, `class_mapping_incomplete`, `class_mapping_invalid`, `import_blocked`, `format_undetected`, `dataset_path_not_allowed`, `archive_invalid`, `reprocess_targets_invalid`, `region_profile_required`, `unknown_pack`, `unknown_profile`, `unknown_detector_names`, `ingest_source_invalid`, `too_few_items`, `unknown_vlm`, `vlm_external_not_acknowledged`, `unknown_catalog_id`, `vlm_catalog_does_not_fit`, `export_not_found`, `pack_invalid`, `profile_invalid`, `no_box_to_verify`, `too_many_crops`, `too_many_crop_ids`, `too_many_boxes`, `region_text_disabled`, `box_id_in_batch`, `box_id_required`, `purpose_invalid` |
| `429` | `probe_busy` (VLM endpoint probe), `test_busy` (test-on-crop) |
| `500` | `internal_isolation_error` (a cross-project access was refused), `path_escape` |
| `502` | `vlm_transport_error`, `segmenter_error`, `detector_error`, a model load refusal on promote |
| `503` | `config_store_unavailable`, `detector_unavailable` (`POST /classes/seed_from_detector`), `vlm_unreachable` (`POST /vlm/label_batch`: no crop got an answer, nothing was written), a database outage on a read, ingest unavailable before the encoder has loaded, `engine_unavailable` (an ingest request while the image engine is not ready or when it took none of the new photos: nothing was stored, `Retry-After: 5`), `database_busy` (no database connection in time, or a lock wait past the role's `lock_timeout`; nothing stored), `model_memory_full` (the card cannot hold a model the call needs, `Retry-After`) |
| `504` | `test_timeout` |

**An uploaded `.pt` is checked twice.** `POST /models/upload` and `POST /models/{model_name}/export` answer
`400` for a file that is too small or too large or is not a zip archive with one `data.pkl` member (the standard
library check, in the API). The restricted load (`torch.load(weights_only=True)` and the Ultralytics class
allow-list) is the first step of the `model_export` job in the export image: a file that is not a YOLO detection model,
or that names a class outside the allow-list, answers as a failed job (`error_code` `model_refused`, the reason in
`error_message`), not as a `400`. An upload stays under a `.upload-*.pt` name until the job accepted it, so a refused
upload leaves the earlier weights of that name in place and the job removes only its own staged file.

**An upload says what the model is for, never what it is.** `POST /models/upload` takes a `purpose` of 1 to 256
characters (`422` `purpose_invalid` otherwise). The job reads the task from the model's head and fails with
`error_code` `task_not_served`, naming the task it found, for anything but a detector.

The full code enumeration is `ConfigErrorDetail.error` in the OpenAPI
document. The validation issue codes are `ValidationIssue.code`.

## Projects and lifecycle

A project is an isolated dataset: its own class
registry, files, config documents, jobs and promoted models. Nothing is
shared between projects except the deployment-wide VLM endpoint registry and
models a project explicitly shares. The `default` project always exists and
cannot be deleted.

### Slugs

Pattern `^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$`, 2 to 32 characters. Reserved:
`combine`, `new`, `all`, `none`, `projects`, `global`, `settings`, `vlm`,
`health`. A deleted project's slug is retired and cannot be reused
(`409 slug_retired`). `GET /curation/projects` serves the pattern, the
bounds, the reserved and retired slugs and the cloneable axes under `limits`.

### Status

| `status` | Meaning | `writable` | `selectable` |
|---|---|---|---|
| `building` | being created or filled (a combine target) | no | no |
| `active` | normal | yes | yes |
| `archived` | read-only | no | yes |
| `deleting` | removal running in the background | no | no |
| `failed` | creation failed, `error` has `code` and `message`; delete it | no | no |
| `deleted` | tombstone, not served | no | no |

`GET /curation/projects` lists `active`, `building`, `failed` and `deleting`
projects, plus `archived` ones with `include_archived=true`.

### Routes

| Method | Path | Body or query | Response | Errors |
|---|---|---|---|---|
| GET | `/curation/projects` | `include_archived`, `q`, `selectable`, `status` (repeatable; `archived` lists the archived ones), `sort`, `cursor`, `limit` | `ProjectsResponse` (`default_slug`, `projects[]` of `ProjectSummary`, `total`, `next_cursor`, `sort_options`, `status_options`, `capacity`, `limits`, `labels`) | `422 invalid_status`, `400 cursor_invalid` |
| POST | `/curation/projects` | `CreateProjectRequest` (`slug`, `display_name`, `description`, `clone_settings_from`, `clone_axes`, `kind`: `workspace` or `library`, default `workspace`) | `202 ProjectLifecycleResponse` (the `building` record plus the create `job_id`; poll `GET /curation/jobs/{job_id}`) | `422 slug_invalid`, `409 slug_taken`, `409 slug_deleting` (the slug's project is still being deleted), `409 slug_retired`, `409 shard_budget_exceeded`, `409 clone_source_not_ready`, `422 validation_failed` |
| GET | `/curation/projects/{project}` | | `ProjectRecordResponse` (summary plus `resources`, `error`) | `404 project_not_found` |
| PATCH | `/curation/projects/{project}` | `PatchProjectRequest` (`display_name`, `description`, `expected_revision`). The slug is immutable | `ProjectLifecycleResponse` | `409 revision_conflict` |
| POST | `/curation/projects/{project}/archive` | `{expected_revision}` | `ProjectLifecycleResponse` | `409 invalid_transition`, `409 project_busy`, `409 revision_conflict` |
| POST | `/curation/projects/{project}/unarchive` | `{expected_revision}` | `ProjectLifecycleResponse` | `409 invalid_transition`, `409 revision_conflict` |
| DELETE | `/curation/projects/{project}` | `dry_run`, `confirm`, `force` | `200 DeleteDryRunResponse` for a dry run, otherwise `202 ProjectLifecycleResponse` (the `deleting` record and the `project_delete` job; the finish runs in a worker as the system, and `op.periodic.project_delete_sweep` restarts one that never started or failed) | `422 confirm_mismatch`, `409 project_protected`, `409 project_busy`, `409 last_active_project`, `409 in_use` |
| POST | `/curation/projects/{project}/clone_settings` | `CloneSettingsRequest` (`from`, `axes`, `expected_revision`) | `ProjectLifecycleResponse` | `409 target_not_empty`, `409 clone_source_not_ready`, `422 validation_failed` |
| GET | `/stats` | | `ProjectStatsResponse` (`counts`, `disk`, `jobs`, `last_ingest_at`) | |
| GET | `/pause` | | `PipelinePauseState` (`paused`, `paused_by`, `reason`) | |
| POST | `/pause` | | `PipelinePauseState` | |
| POST | `/resume` | | `PipelinePauseState` | |

The `ProjectSummary` carries `slug`, `display_name`, `description`, `prefix`
(the project's API base), `status`, `writable`, `selectable`, `is_default`,
`deletable`, `archivable`, `unarchivable`, `revision`, `created_at`,
`updated_at`, `counts` (`images`, `items`, `validated`), `origin` (set for a
combine target), `paused` and `encoder_mismatch`. A client enables buttons from the boolean flags
and does not recompute them from `status`.

`encoder_mismatch` is null for a project whose item and box spaces are the
deployment's encoders' (`pe_crop_encoder` for both). For a project made before the
crop encoder it is `{message, spaces[]}` with one `{target, space_key,
registered_model, encoder_model, message}` per space of the other model, derived
at read time from the registered spaces and never stored. That project's writers
refuse with the same `message`: every ingest route (`/ingest/image`, `/ingest/batch`,
`/ingest/upload`, `/ingest/objects`) answers `409` with
`{"detail": {"error": "embedding_model_unavailable", "message": ...}}` and stores nothing, and a job that
writes vectors (reprocess, re-index, dataset import) ends `failed` with `error_code`
`embedding_model_unavailable` and the same text as its `error_message`, once, with no retry; a drawn or
moved box is kept and served `embedding_state: deferred` with it) and the
detection worker writes no box vectors for it. There is no migration: the
remedy is a new project.

A library is not refused this way: it chose an encoder its spaces are not of yet, so its writers
are held. Every ingest route answers `503` with `Retry-After` and
`{"detail": {"error": "library_encoder_switching", "message": ...}}` (the message names the re-embed
route) and stores nothing, until the re-embed finishes and the spaces flip; a bulk run waits and
sends the batch again, and a photo it could not send in time stays queued as `busy`, never `failed`.
A process whose cached spaces predate the flip reads them again before it answers this.

Lifecycle responses carry `warnings[]` (for example `shard_budget_high`) and
`keymap_clone_conflicts[]` (keymap actions whose combo collides with a class
hotkey of the target; any conflict makes a `keymap` clone skip the whole keymap
axis and leave the target's keymap unchanged).

### Create and clone

Creation runs: validate, check shard capacity, write the record as
`building`, create vector tables and directories, optionally clone, then flip to
`active`. A failure leaves the record `failed`. Every refusal that can be
known up front (unknown axis, clone into itself, source not ready) is raised
before the first write, so a refused clone burns no slug.

`clone_settings_from` / `POST .../clone_settings` copy configuration, never
data. The cloneable axes (`limits.cloneable_axes`) are `settings_defaults`,
`classes`, `activations`, `keymap`, `prompt_packs` and `vlm_activation`. A
clone never copies an external-endpoint acknowledgement; an external source
endpoint refuses the clone (`422 vlm_external_not_acknowledged`). `409 target_not_empty` when the target already has items (`classes`), stored
packs (`prompt_packs`) or an activation or pack name that the clone would
overwrite.

### Delete

`DELETE ...?dry_run=true` writes nothing and reports `dirs[]`,
`promoted_models[]`, `mlflow_experiment`, `running_jobs[]`, `referenced_by[]`
and `blocking[]` with `blocking_detail[]` (a shared model trained in the project
is an `in_use` entry, a promoted model the engine loads at start a `model_in_start_list` one). A real delete needs
`confirm=<slug>` and answers `202` with the `deleting` record. File and
directory removal, promoted-model unload and the tombstone run in the
background. Follow the `project.deleted` event on `/curation/events`, or poll
`GET /curation/projects/{project}` until it answers `404`.

A delete is refused while the project has running jobs (`project_busy`; the body
names each job, and the caller cancels or waits for them, then repeats the `DELETE`, which does
not wait for a job to finish), is
the last active project, or has promoted models shared with other projects
(`in_use`; `force=true` bypasses only this check, and not for a model trained in
the project: it is refused with `force` too until the share is removed). A project that promoted a model of
`OP_MODEL_PRELOAD` is refused with `model_in_start_list`, `force` or not, because the engine does not start without
that model's files. The `in_use` body names the
shared models in `message`, the projects whose active detection profile uses them
in `projects[]` and `used_by[]` (`{project, profile}`); the dry run lists the
same rows in `referenced_by[]`. A project that cannot be read makes the real
delete `503 config_store_unavailable` (`force=true` bypasses). Repeating a `DELETE` for a
project that is already `deleting` retries the background work. The background work also removes
the project's crop-cache directory (`<OP_CROP_CACHE_DIR>/<slug>`), and no other project's.

### Pause

`POST /pause` writes a per-project pipeline pause flag. Workers stop picking
up new work for that project at their next quiesce point. `paused_by` lists
`project` and `gpu_training` (a training run holds the GPU for the whole
deployment). `POST /resume` clears the project flag and is idempotent.

### Combine projects

A combine builds a new project from 1 to 8 source projects. Sources are only
read. The target is `building` while it fills, then `active` (or `failed`).
Deleting the target undoes the combine. A running combine marks its sources
and its target busy (`project_busy`).

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| POST | `/curation/projects/combine/preview` | `CombineRequest` | `CombinePreview` | |
| POST | `/curation/projects/combine` | `CombineStartRequest` (`CombineRequest` plus `expected_preview_sha`) | `202 {job_id, target}` | `409 preview_stale`, `422 combine_invalid` (with `report`), `409 slug_taken` |
| GET | `/curation/projects/combine/{job_id}` | | `CombineJobResponse` | `404 combine_not_found` |
| POST | `/curation/projects/combine/{job_id}/cancel` | | `CombineJobResponse` | `404 combine_not_found` |
| POST | `/curation/projects/combine/{job_id}/resume` | | `CombineJobResponse` | `409 combine_not_resumable` (only `interrupted` or `cancelled`), `404 combine_not_found` |

`CombineRequest`:

| Field | Meaning |
|---|---|
| `target` | `{slug, display_name, description}` of the new project |
| `sources[]` | `{project, include: {label_states: all or validated_only}}`. Order is priority: the first source wins ties |
| `class_mapping` | `{<source project>: [ClassMappingEntry]}`, one row per source class (see [Class identity](#class-identity)) |
| `target_classes` | optional explicit target class names |
| `dedup_iou` | Overlap (default 0.9) at which two boxes of a byte-identical image are one box. A byte-identical image is always copied once, from the first-listed source; boxes of the duplicate merge by IoU and target class, with human over import over VLM over model. There is no `dedup` field: a request that sends it is `422` |
| `holdout` | `preserve_union` (default), `recompute` (warns), `none` |
| `settings_from` | optional source project to copy settings from |

`CombinePreview` writes nothing and returns `ok`, `errors[]`, `warnings[]`
(`CombineIssue`: `code`, `severity`, `message`, `project`, `detail`),
`suggested_mapping`, `sources[]`, `target`, `dedup`, `bytes` and
`preview_sha`. Starting with a different body than the one previewed is
`409 preview_stale`. Warning codes: `shard_budget_high`, `label_conflicts`,
`holdout_recompute_contamination`, `embedding_model_mismatch` (a source's
stored vector dimension differs from the target encoder's; those vectors are
not copied and the items are deferred for re-embedding) and
`region_profiles_differ` (sources have different active region profiles).

`CombineJobResponse`: `job_id`, `status` (`queued`, `running`, `completed`,
`failed`, `cancelled`, `interrupted`), `phase`, `done`, `total`, `report`,
`next_steps[]`, `error`, `target`, `sources`, `started_at`, `finished_at`.
A job copies one page of photos per transaction and keeps a checkpoint after
every page; it is marked `interrupted` after a restart and resumes from its
last page. It copies photos, objects, labels, boxes, machine results, scores,
dismissals, audit flags, splits and the test holdout; a person's decision in a
source stays a person's decision in the target. Original files go into the
target's own storage (a source's dataset-import files under
`uploads/combined/<target>/`), so deleting a source never breaks the target.

Combined items carry `origin_project` (the source of the item's oldest copied
decision; for an object nobody labelled, the first source that brought its
photo), `origin_item_id` (the item's own id: a copy keeps its source id),
`origin_image_id` and `origin_split` (the photo's row of that source),
`import_ids` (the job), `combine_conflict`, `combine_conflict_origins` and
`combine_merged_origins` (`<source>:<item id>`; the union of the item's live
conflict and merge records). An item no combine touched serves null and empty
lists. A box that disagrees on class keeps the priority label and is flagged
`combine_conflict`; review those with the `combine_conflict` filter. Nothing
numbered in a source (class ids, cluster ids, class history) crosses into the
target.

### Health

| Method | Path | Response |
|---|---|---|
| GET | `/curation/health` | `GlobalHealthResponse`: `status` (`ok`, `degraded`, `down`), `frame_engine`, `vlm` (the active endpoint), `mlflow_public_url`, `version`, `api_version` |
| GET | `/health` | `HealthResponse`: the same facts plus `project`, `registry` and `region_profile` (`name`, `display_name`, `display_name_singular`, `region_class_name`, `text_reader`, `reads_text`, `text_hint_enabled`, `limits.max_boxes_per_write`; `null` when no profile is active) |

`mlflow_public_url` (`OP_MLFLOW_PUBLIC_URL`) is the browser-reachable MLflow
base to build run links from.

## Settings, config store and capability discovery

Per-project configuration is stored as documents in the project's config
index. Three axes are activated through the config store: the prompt pack
(`prompt_pack`), the region profile (`detection_profile`) and the VLM
endpoint (`vlm`). Activations are served to workers and applied at their next
quiesce point. A worker reports what it applies as `applied[]` on the
activation response. Each `applied[]` row always carries `profile` and `pack`
(`{name, revision}`); `vlm` is `null` when the worker never reported a VLM axis
and `{name: null, revision: null}` when it reported no VLM configured.

### Project settings

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/settings` | | `CurationSettingsResponse`: `defaults` (map axis id to id), `updated_at`, `updated_by` (always `null`) |
| PUT | `/settings` | `{defaults: {<axis>: <id or null>}, expected_revision}`, partial; `409 revision_conflict` on a stale revision | the updated `CurationSettingsResponse` |

`defaults` is an open map. A missing key means no override for the axis.
A project with no settings document answers `200` with `defaults: {}`.

Settable axes: `cluster`, `sort`, `prompt_pack`, `detection_profile`, `vlm`.
An unknown axis or an id that `GET /methods` does not advertise is `422`.
`null` clears an override. A `sort` default that orders by a field no item
has is refused (`422`).

`prompt_pack`, `detection_profile` and `vlm` are not stored in the settings
document. A `PUT` activates them through the config store, in one call with
the same activation gate as the `/activate` routes. `detection_profile`
accepts `off`. `vlm` accepts an endpoint name, `off`, or `null` (the
deployment's `env` endpoint). The server resolves and gates every axis of one
request against the pending values of the others before writing any of them,
so a combined request cannot leave a half-applied pairing. Errors:
`422 unknown_pack`, `422 unknown_profile`, `422 unknown_vlm`,
`422 validation_failed` (with `report`), `409 active_conflict`.

`GET /methods` derives each axis's `default` flag from the same resolver that
the endpoints use when a request omits the axis parameter. Setting a default
changes server behavior, not only the display.

Each `/methods` entry that names a `requires_field` carries `field_coverage` and
`field_coverage_total`, read from the Postgres record on every request (no cache,
so every worker agrees). `field_coverage` is `0` when no item of the project
carries the field and `null` otherwise ("some items carry it, or the record does
not count it": no index serves "has a value" for the region score or the VLM
confidence); a client hides an entry only on `0`. `field_coverage_total` is the
exact item total. `GET /review/{tab}`, `GET /review/{tab}/locate` and
`PUT /settings` judge a sort the same way: a default whose field is confirmed
empty falls back (with `sort_fallback_reason`) or is refused with `422`.

### Processing choice for videos

A library chooses which tasks run on its videos, the way every project chooses the stages that run on its photos
(`GET`/`PUT /processing`, `POST /processing/preview`). The choice is stored in the project settings under the same
`revision`. A workspace holds no videos: all three routes answer `409 project_not_library` there.

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/processing/video` | | `VideoChoiceView`; `409 processing_invalid` (with `current_revision`) when the stored choice breaks the rules |
| PUT | `/processing/video` | `VideoChoiceUpdate`: exactly one of `preset` and `stages`, plus `detector`, `classes`, `sample_every_s`, `keep_stills`, `expected_revision` | `VideoChoiceView` with `backfill` for each stage the write turned on; `422 processing_invalid`; `409 revision_conflict` |
| POST | `/processing/video/preview` | `VideoChoiceBody` | `VideoChoiceView` of the proposal, nothing written; `422 processing_invalid` |

The stages are `detect`, `faces`, `embed_frame`, `ocr`, `pose` and `open_vocab`; the presets `full` (the default,
what runs on a video today) and `find_in_videos` (no object detector); `custom` is the name of any other set, never
a set to pick. A stage whose model is turned off is refused as `stage_not_built` (see Model catalog and switches).
`faces` is on only
while the library's `faces_enabled` and the server's switch both are, is never stored in this document, and a stage
set that names it past either is `422 faces_disabled`; a preset leaves it out instead. `detector` is an installed
object model (null: the server default, `OP_VIDEO_OBJECT_MODEL`) offered in the view's `detectors`, and `classes`
are class names of that detector; both are ignored while `detect` is off. `classes` narrow what is stored, not what the
detector runs. `sample_every_s` is one of the view's `intervals` (1, 2, 5 or 10 seconds). Refusals are
`422 processing_invalid` with `reason` (`preset_not_supported`, `stage_not_supported`, `stage_not_built`,
`faces_disabled`, `missing_dependency`, `bad_interval`, `model_missing`, `detector_not_detect`, `unknown_class`), the
`stage` at fault and the `sentence`. Nothing is added or dropped to make a choice valid, and the choice affects videos
analyzed from now on: stored results are never changed. `backfill` (the answer of a write only) has a step for each
stage the write turned on, `{stage, sentence, action: "videos_reanalyse", request: {missing_stage}}`; its `request` is a
body of `POST /library/videos/analyse`. `waiting` counts the videos refused, by reason, and a stage row carries
`engine_note` when no answering video engine runs the choice. `POST /library/videos/analyse` takes
`{selection | missing_stage, choice?, confirm_losses}` and answers `VideoAnalyseStarted` (`videos`, `skipped`);
`POST /library/videos/analyse/preview` answers `VideoAnalysePreview` (`videos`, `losses`); `409 reanalysis_drops_outputs`
lists the losses (`kind`, `stage`, `sentence`, `videos`). `VideoDetail.analysed_with` says what the stored analysis ran. A detector name is 1 to 64 characters, a class name 1 to 128, and a choice
names at most 5,000 classes (`422` past a bound). `409 model_manifest_unreadable` (with `model`) when the manifest of an
offered detector exists and cannot be read.

### Config vocabulary

`GET /config/vocabulary` (`include_other_projects` optional) is the one place
that serves every model choice a form needs:

| Field | Content |
|---|---|
| `detectors[]` | detector models of the frame engine (`name`, `source`, `ready`, `state`, `versions`, `job_id`, `promoted_at`, `choice`) |
| `segmenters[]` | segmenter services (`name`, `endpoint`, `status`, `masks`, `default_min_score`, `max_candidates`) |
| `ocr` | `available`, `det_models[]`, `rec_models[]`, `line_reader_models[]` (the models of the opt-in `plate_text` install group; `state` says whether the frame engine has it) |
| `vlm` | `active` and `endpoints[]` from the registry |
| `text_reader_modes[]` | `none`, `vlm`, `ocr`, `vlm_then_ocr`, `both`, each with `reads_text`, `needs_vlm`, `needs_ocr` |
| `text_recognizers[]` | `ocr` (the text detector and recogniser) and `line_reader` (one model reads the whole region cut as one line), each with `needs_line_reader_model` |
| `registry_classes[]` | the project's classes |
| `prompt_pack_calls[]` | the VLM calls a pack defines |
| `model_choices[]` | fixed roles with `role`, `label`, `scope` (`per_request`, `per_run`, `region_profile`, `config_store`, `deployment`), `current`, `choices[]`, `settable`, `settable_via`, `reason`, `dims` |
| `labels` | display copy for served enums |

### Capability discovery

`GET /methods` returns `{axes[], strategies[], flags}`. Gate optional UI on
it instead of probing a write endpoint. `strategies[]` rows have `axis`
(`cluster`, `score`, `sort`, `overlay`, `export`, `prompt_pack`,
`detection_profile`, `vlm`), `id`, `label`, `status` (`stable`,
`experimental`, `shadow`, `disabled`), `default`, `settable`,
`requires_field`, `field_coverage` and `field_coverage_total`. A client shows
`stable` and `experimental` rows and hides a row whose `field_coverage` is
exactly `0`.

The `export` axis lists the kinds `POST /export/yolo` and
`POST /export/single_class` can produce. The `vlm` axis lists every endpoint
plus `off`. Each `vlm` row adds `endpoint_status` (`ready`, `unprobed`,
`probe_failed`, `unreachable`), `endpoint_status_label`,
`sends_images_externally`, `warning`, `default_ack_recorded` and
`per_run_ack_required` (what a run enforces; see
[VLM endpoints](#vlm-endpoints-catalog-and-activation)).

## Keymap

Per-project, configurable keyboard map. Action ids, contexts, the key grammar
and the locked and browser-reserved keys are served; a client does not
hardcode them. `contracts/json/keymap_actions.json` is the generated action
catalog.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/keymap` | | `KeymapGetResponse`: `project`, `revision`, `etag` (`keymap:N`), `is_default`, `updated_at`, `grammar`, `contexts[]`, `actions[]`, `overrides`, `reserved_hotkeys`, `issues[]` | |
| PUT | `/keymap` | `KeymapPutRequest`: `overrides` (action id to combos), `expected_revision`, `unbind_conflicting_class_hotkeys` | `KeymapPutResponse` (`KeymapGetResponse` plus `unbound_class_hotkeys[]`) | `409 revision_conflict`, `409 class_hotkey_conflict`, `422 validation_failed` |
| POST | `/keymap/validate` | `{overrides}` | `KeymapValidateResponse`: `ok`, `errors[]`, `warnings[]`, `force_allowed`, `resolved`, `reserved_hotkeys`, `class_conflicts[]` | |
| POST | `/keymap/reset` | `KeymapResetRequest`: `action_ids` (all when omitted), `expected_revision`, `unbind_conflicting_class_hotkeys` | `KeymapPutResponse` | `409 revision_conflict`, `409 class_hotkey_conflict` |

- `PUT` replaces the whole override map. An action absent from `overrides`
  takes its default.
- The revision comes from `expected_revision` or an `If-Match: "keymap:N"`
  header. If both are given they must agree. If neither is given the request
  is `422`.
- A combo that collides with a class hotkey of the project is
  `409 class_hotkey_conflict` with `class_conflicts[]`. With
  `unbind_conflicting_class_hotkeys: true` the server unbinds those class
  hotkeys and saves the keymap in one step, and rolls the registry back if
  the save fails. `unbound_class_hotkeys[]` reports what was unbound.
- A write publishes `config.changed` with `axis: "keymap"` on the project's
  event stream.

## Prompt packs

A prompt pack holds the prompts and reply contracts of every VLM call:
classification, open-vocabulary classification, combined classify and verify,
region verification, region visibility, per-class descriptions and synonyms.
The built-in generic pack is read-only. Packs are per project.

| Method | Path | Body or query | Response | Errors |
|---|---|---|---|---|
| GET | `/prompt_packs` | | `PromptPackList`: `packs[]`, `templates[]`, `active`, `config_revision`, `stale` | |
| POST | `/prompt_packs` | `{name, body, description}` | `201 PromptPackDoc` | `409 name_conflict`, `422 validation_failed` |
| GET | `/prompt_packs/schema` | | `PromptPackSchema`: `calls[]`, `fields[]` (placeholders, expected reply keys), `placeholders[]`, `reply_key_contract` | |
| POST | `/prompt_packs/validate` | `{body, name}`, query `profile` | `ValidationReport` | |
| POST | `/prompt_packs/test` | `PackTestRequest` | `PackTestResponse` | see [Test on crops](#test-on-crops) |
| GET | `/prompt_packs/active` | | `ActiveConfigResponse`: `axis`, `active`, `source` (`stored`, `env`, `off`; with `env`, `active.name` is the env/file default in effect), `activated_at`, `previous`, `applied[]`, `config_revision`, `stale` | |
| POST | `/prompt_packs/active/rollback` | `{expected_active}` | `ActiveConfigResponse` | `409 no_previous`, `409 previous_deleted`, `409 active_conflict` |
| GET | `/prompt_packs/{name}` | | `PromptPackDoc` (`name`, `body`, `description`, `revision`, `source`, `read_only`, `active`, `cloned_from`, `etag`) | `404 not_found` |
| PUT | `/prompt_packs/{name}` | `{body, description, expected_revision}` | `PromptPackDoc` (a new revision) | `403 read_only`, `409 revision_conflict`, `422 validation_failed` |
| DELETE | `/prompt_packs/{name}` | query `expected_revision` (required) | `204` | `403 read_only`, `409 in_use` (the active pack), `409 revision_conflict` |
| POST | `/prompt_packs/{name}/activate` | `{revision, expected_active, force}` | `ActiveConfigResponse` plus `validation` | `404 not_found`, `409 active_conflict`, `422 validation_failed` |
| POST | `/prompt_packs/{name}/clone` | `{new_name, source, revision, from_project, description}` | `201 PromptPackDoc` | `409 name_conflict`, `404 not_found` |
| GET | `/prompt_packs/{name}/revisions` | | `{name, revisions[]}` | `404 not_found` |
| GET | `/prompt_packs/{name}/revisions/{revision}` | | `PromptPackDoc` | `404 unknown_revision` |

- `clone` copies from the built-in pack, a template file, a stored pack
  (`source`), or a stored pack of another project (`from_project`, read-only).
- Validation checks names, required fields, placeholders, reply keys,
  synonym and description targets, and example values. A pack that asks for
  text with a text-free profile, or a single-box pack with a multi-box
  profile (`max_regions_per_item > 1`), is reported. Pairing errors that make
  the combination unusable are refused at activation and cannot be bypassed;
  `force` bypasses only the bypassable ones.
- Activating a pack validates it against the active region profile and VLM
  endpoint. A per-run override is available as `?prompt_pack=<name>` or
  `<name>@<revision>` on the labeling routes.

## Region profiles

A region profile describes how the sub-regions of an item are found and read:
the optional detector leg, the optional segmenter leg (a text prompt), the
OCR and text reader, the parent classes it applies to, and
`max_regions_per_item` (1 to 64; `1` is the default and a single box).

`text_recognizer` picks what reads a region cut: `ocr` (the default: the text detector and
recogniser, `ocr_rec_model`) or `line_reader`, where `text_line_reader_model` and
`text_line_reader_version` (both required then, empty otherwise) name one model that reads the whole
cut as one line. The line reader is built by `./openprocessor models install --only plate_text`
(opt in; see `ATTRIBUTION.md` for its licence). A profile that does not name it reads as before.

| Method | Path | Body or query | Response | Errors |
|---|---|---|---|---|
| GET | `/region_profiles` | `include_templates` | `RegionProfileList`: `profiles[]`, `templates[]`, `active`, `config_revision`, `stale` | |
| POST | `/region_profiles` | `{name, body, description}` | `201 RegionProfileDoc` | `409 name_conflict`, `422 validation_failed` |
| GET | `/region_profiles/schema` | | `RegionProfileSchema`: `fields[]`, `groups[]`. A field `type` is one of `string`, `int`, `float`, `bool`, `enum`, `string_list`, `int_list`, `float_pair`, `rgb`. For `type: enum` the choices are in the sibling `enum[]` (static list); a dynamic list names its source in `choices_from` instead (`detectors`, `segmenters`, `ocr_rec_models`, `ocr_line_reader_models`, `text_recognizers`, `registry_classes`, `text_reader_modes`) | |
| POST | `/region_profiles/validate` | `{body, name}`, query `for_activation` | `ValidationReport` | |
| POST | `/region_profiles/validate_segmenter_prompt` | `{text_prompt, sole_leg}` | `ValidationReport` | |
| POST | `/region_profiles/test` | `RegionTestRequest` | `RegionTestResponse` | see [Test on crops](#test-on-crops) |
| GET | `/region_profiles/active` | | `ActiveConfigResponse` (`axis: detection_profile`) | |
| GET | `/region_profiles/active/impact` | | `ActivationImpact` | |
| POST | `/region_profiles/active/rollback` | `{expected_active}` | `ActiveConfigResponse` | `409 no_previous`, `409 previous_deleted`, `409 active_conflict` |
| POST | `/region_profiles/deactivate` | `{expected_active}` | `ActiveConfigResponse` (`source: off`) | `409 active_conflict` |
| GET | `/region_profiles/{name}` | | `RegionProfileDoc` (`body`, `effective`, `source`, `read_only`, `revision`, `active`, `etag`) | `404 not_found` |
| PUT | `/region_profiles/{name}` | `{body, description, expected_revision}` | `RegionProfileDoc` | `403 read_only`, `404 not_found`, `409 revision_conflict`, `422 validation_failed` |
| DELETE | `/region_profiles/{name}` | query `expected_revision` (required) | `204` | `403 read_only`, `409 in_use` (the active profile), `409 revision_conflict` |
| POST | `/region_profiles/{name}/activate` | `{revision, expected_active, force}` | `ActiveConfigResponse` plus `impact` and `validation` | `404 not_found`, `409 active_conflict`, `422 validation_failed` |
| POST | `/region_profiles/{name}/clone` | `{new_name, ...}` | `201 RegionProfileDoc` | `409 name_conflict`, `404 not_found` |
| GET | `/region_profiles/{name}/revisions` | | `{name, revisions[]}` | `404 not_found` |
| GET | `/region_profiles/{name}/revisions/{revision}` | | `RegionProfileDoc` | `404 unknown_revision` |

`RegionProfileDoc.effective` reports what the profile actually does:
`legs[]`, `reads_text`, `segmenter_enabled`, `text_hint_active`.

### Activation impact and rollback

Activating a profile does not rewrite any item. `ActivationImpact` (returned
by `/activate` and by `GET /region_profiles/active/impact`) reports how many
items exist per profile and revision (`by_profile[]`), `items_total`,
`validated_items`, `unseeded_items`, `pending_items`, `pending_not_matching`
and `stale_items`. `suggested_reprocess` is a dry-run `ReprocessRequest`
that selects every unlocked, machine-written item that the active
profile and revision did not produce. Post it to `POST /reprocess` as is, or
change `dry_run` to apply it.

`POST /region_profiles/active/rollback` re-activates the previous activation.
The previous target must still exist (`previous_deleted` otherwise).
`/region_profiles/deactivate` turns the profile axis off. Rollback and
deactivate are activations, so they publish the same events and are subject
to `expected_active`.

Validation covers the detector model (it must exist, be ready, be owned by or
shared with this project, and its classes must map by name), the segmenter
prompt, OCR models and the text reader, `parent_classes` (known classes) and
the pairing with the active pack and endpoint.

### Test on crops

`POST /prompt_packs/test` and `POST /region_profiles/test` run a draft or a
saved pack, profile or VLM endpoint against crops already in the project and
return what the worker would decide. They write nothing: no index update and no
enqueue.

| | `POST /prompt_packs/test` | `POST /region_profiles/test` |
|---|---|---|
| Subject | `pack_name`, `pack_revision` or `draft`; `call` (`combined`, `classify`, `open_classify`, `region_verify`, `region_visible`, `assist`, `attributes`); `crop_ids[]`; `use_region_box`; `class_names`; `profile_name` | one `crop_id`; `profile_name`, `profile_revision` or `draft`; `segmenter_text_prompt`; `verify`; `prompt_pack_name`, `prompt_pack_revision` or `prompt_pack_draft` |
| VLM source | `vlm_name`, `vlm_revision` or `vlm_draft`; `acknowledge_external` | the same |
| Response | `call`, `pack`, `vlm`, `prompt` (exact request text), `raw_reply`, `reasoning`, `latency_ms`, `parse_ok`, `parse_error`, `results[]` (`crop_id`, `box_id`, `parsed`, `preview_item`, `skipped`), `validation` | `crop_id`, `profile`, `item_eligible`, `legs[]` (`leg`: `detector` or `segmenter`; `status`; `candidates[]`), optional `verify`, `preview_basis`, `preview_item`, `validation` |

A test candidate (`RegionTestCandidate`) is a box wire plus `candidate_index`,
`selected`, `drop_reason` (`below_min_score`, `nms`, `over_max`), `mask_iou`,
`bbox_in_parent`, `mask_polygon` and `mask_polygon_in_parent` (at most 256
points). `preview_basis` is `selection_accepted` without a verify leg (every
selected box is shown as accepted) and `vlm_verdicts` with one.

The profile test does not run the OCR text-hint leg or text reading: a
profile that reads text previews boxes only.

Limits: a crop id from another project is `404 crop_not_found`; at most 4
concurrent segmenter calls and 2 concurrent VLM runs (`429 test_busy`); a 60
second bound (`504 test_timeout`); a crop cap (`422 too_many_crops`,
`422 too_many_crop_ids`); `422 no_box_to_verify`; `422 pack_declares_no_attributes` (`assist` or `attributes` on a pack with no item attributes); `422 pack_invalid` and
`422 profile_invalid` carry `report`; upstream failures are
`502 vlm_transport_error`, `502 segmenter_error` and `502 detector_error`.

## VLM endpoints, catalog and activation

A VLM endpoint is an OpenAI-compatible chat endpoint with vision. The
endpoint registry is deployment-wide: an endpoint created in one project is
visible in all of them. Which endpoint a project uses is that project's
activation. The built-in `env` endpoint (`OP_VLM_URL`, `OP_VLM_MODEL`) is
listed first and is read-only. Clone it to get an editable copy. A project with no
activation calls no VLM (`GET .../vlm/endpoints/active` answers `source: "off"`); a
project opts into `env` by activating it like any endpoint.

### Registry (global routes)

| Method | Path | Body or query | Response | Errors |
|---|---|---|---|---|
| GET | `/curation/vlm/endpoints` | | `VlmEndpointList`: `endpoints[]` (`VlmEndpointSummary`), `external_policy` (`ack` or `deny`), `secret_refs[]`, `labels`, `config_revision`, `stale` | |
| POST | `/curation/vlm/endpoints` | `{name, body, description}` | `201 VlmEndpointDoc` | `409 name_conflict`, `422 validation_failed` |
| GET | `/curation/vlm/endpoints/schema` | | `VlmEndpointSchema`: form `fields[]` and `groups[]` (`choices_from`: `secret_refs` or `vlm_catalog`) | |
| POST | `/curation/vlm/endpoints/validate` | `{body, name}`, query `probe` | `VlmValidateResponse`: `validation`, `locality`, `sends_images_externally`, optional `probe`. Always `200` | |
| GET | `/curation/vlm/endpoints/{name}` | | `VlmEndpointDoc` | `404 not_found` |
| PUT | `/curation/vlm/endpoints/{name}` | `{body, description, expected_revision}` | `VlmEndpointDoc` (a new revision) | `403 read_only`, `409 revision_conflict`, `422 validation_failed` |
| DELETE | `/curation/vlm/endpoints/{name}` | query `expected_revision` (required) | `204` | `403 read_only`, `409 in_use` (`projects[]`), `409 revision_conflict` |
| POST | `/curation/vlm/endpoints/{name}/clone` | `{new_name, revision, description}` | `201 VlmEndpointDoc` | `409 name_conflict` |
| POST | `/curation/vlm/endpoints/{name}/probe` | | `VlmProbeResult` | `429 probe_busy` (more than 2 concurrent probes) |
| GET | `/curation/vlm/endpoints/{name}/revisions` | | `{name, revisions[]}` | `404 not_found` |
| GET | `/curation/vlm/endpoints/{name}/revisions/{revision}` | | `VlmEndpointDoc` | `404 unknown_revision` |

Names match `^[a-z0-9][a-z0-9_.-]{1,63}$`. Reserved: `env`, `off`, `none`,
`default`, `local`, `active`, `schema`, `validate`, `deactivate`.

`VlmEndpointBody`: `base_url`, `model`, `api_key_ref` (`secret:<slug>`),
`timeout_s`, `requests_per_second`, `max_images_per_call`,
`open_images_per_call`, `json_mode` (`auto`, `on`, `off`), `allow_external`,
`catalog_id`.

- Keys are references only. The API serves `api_key_ref` and
  `api_key_present`, never a key. Write a key on the host with
  `openprocessor vlm key set <slug>`.
- A probe sends synthetic images only. It records the served model root,
  context length, image token cost, the server's image cap and JSON mode
  support. A probe belongs to the revision and body it tested. A new revision
  is `unprobed` until probed.
- URL policy: the stack's own services, link-local, metadata and unspecified
  addresses (in any notation, for the literal host and every resolved
  address) are refused. No request to an endpoint follows a redirect.
- `locality` is `compose`, `host`, `private`, `external` or `unknown`. An
  endpoint outside this deployment (`sends_images_externally`) needs an
  acknowledgement. `OP_VLM_EXTERNAL_POLICY=deny` refuses such endpoints
  outright. An acknowledgement is recorded per project and per
  `name@revision`.
- Every registry write publishes the global event `vlm.changed`.

### Activation (project routes)

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/vlm/endpoints/active` | | `VlmActiveResponse` (`axis: vlm`, `active`, `source`: `stored`, `env` or `off`, `previous`, `applied[]`, `config_revision`, `stale`) | |
| POST | `/vlm/endpoints/{name}/activate` | `{revision, expected_active, force, acknowledge_external}` | `VlmActiveResponse` plus `validation` | `404 not_found`, `409 active_conflict`, `422 validation_failed`, `422 vlm_external_not_acknowledged` (`endpoint`, `activate_via`) |
| POST | `/vlm/endpoints/active/rollback` | `{expected_active}` | `VlmActiveResponse` | `409 no_previous`, `409 previous_deleted`, `409 active_conflict` |
| POST | `/vlm/endpoints/deactivate` | `{expected_active}` | `VlmActiveResponse` (`source: off`) | `409 active_conflict` |

`PUT /settings` with `defaults.vlm` activates through the same gate. The
detection worker follows a project's VLM at its quiesce points. An
activation, a re-probe or a rollback swaps the labeler. A new revision of the
active endpoint changes nothing until it is activated.

### One gate, every path

Every path that selects or switches an endpoint calls one gate: activate,
rollback, `PUT /settings`, a clone's activation copy, a per-run `?vlm=`, and
the draft tests. The gate checks:

- endpoint validation (URL, secret reference, external policy, and for an
  activation that a probe exists and did not fail);
- the external-images acknowledgement. Activation needs
  `acknowledge_external` or a recorded acknowledgement of that exact
  `name@revision`. Rollback, settings and clone need the recorded one. A
  one-off run needs `acknowledge_external` unless the endpoint is the
  project's acknowledged default;
- pairing of endpoint, prompt pack and region profile: an estimate of the
  context size of a labeler call, the server's own image cap, multi-box and
  text-reading verification, JSON mode.

`force` applies to `activate` only and bypasses only `vlm_not_probed`,
`vlm_probe_failed` and `vlm_context_too_small`. `vlm_max_images_exceeds_server`
is never bypassable.

### Per-run selection

The routes below take `?vlm=<name>` or `?vlm=<name>@<revision>` and
`?acknowledge_external=true`: `POST /vlm/label_batch`, `POST /assist/runs`,
`POST /pipeline/auto_label` and `POST /pipeline/auto_label/start`. An unknown
endpoint is `422 unknown_vlm` (`valid_ids`). A project whose VLM is off is
`409 vlm_not_configured`. An endpoint that cannot be used is
`409 vlm_endpoint_unavailable`. `/pipeline/auto_label/start` pins the
resolved `(name, revision)` into the job.

Items record which endpoint answered: `vlm_endpoint` (`name@revision`),
`vlm_model` (the resolved model) and `vlm_prompt_pack`. `region_verifier`,
`text_reader_version` and the class `detector`/`labeler` provenance carry the
resolved model, not the configured name.

### Local model catalog (global routes)

The catalog (`examples/vlm/catalog.tsv`) lists models that the in-compose
vLLM service can serve, with license, VRAM and disk needs, context and image
limits, and whether each is `tested` or `to_verify`.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/curation/vlm/catalog` | | `VlmCatalogResponse`: `entries[]` (`fits`, `serving`, `desired`, `vram_gb`, `disk_gb`, `max_model_len`, `max_images`, `license`, `gated`, `status`), `labels`, `local` | |
| GET | `/curation/vlm/local` | | `VlmLocalStatus`: `configured`, `served`, `desired`, `restart_required`, `can_restart_from_api`, `gpu_total_gb`, `reason`, `poll_after_s` | |
| POST | `/curation/vlm/local/select` | `{catalog_id, force}` | `202 VlmLocalStatus` | `409 no_local_vlm`, `422 unknown_catalog_id`, `422 vlm_catalog_does_not_fit` |
| DELETE | `/curation/vlm/local/select` | | `VlmLocalStatus` | |

The API never restarts the VLM service. `POST /curation/vlm/local/select`
records the desired model and returns `restart_required` with the host
command. `served` changes only after that command ran and a probe recorded
the new model.

Host CLI: `openprocessor vlm list`, `openprocessor vlm status`,
`openprocessor vlm use <id> [--force] [--yes]`, `openprocessor vlm apply`,
`openprocessor vlm probe` and `openprocessor vlm key set <slug>`. `use` checks
fit, handles the training lock and pause, rewrites the `.env` file (restoring
it on failure), waits for the new model, probes and unpauses.

## Items and the item wire format

An item is one detected object (a crop) in a source image. Every route that
returns an item returns the same shape, built by one serializer
(`serialize_item` in `src/services/curation/wire.py`). The wire names are
fixed, and so are the stored names they map to.
`contracts/json/item_wire.json` lists the exact key set (123 keys, all always
present, nullable where the schema says so) and `contracts/ts/itemWire.ts` is
the TypeScript form. `tests/curation/test_wire_contract.py` pins the key set.

### Item keys by group

| Group | Keys |
|---|---|
| Identity and geometry | `id`, `crop_id`, `image_id`, `bbox_norm` (`[x1, y1, x2, y2]` normalized to the source frame), `thumbnail_url`, `source`, `updated_at`, `crop_rank_in_image`, `crop_area_norm`, `blur_lap_ratio` |
| Class | `class_id`, `class_name`, `class_source`, `confidence`, `class_confidence`, `class_confidence_source`, `label_source`, `label_validated`, `class_validated`, `class_detector`, `class_detector_version`, `class_labeled_at`, `class_labeler`, `label_locked`, `test_holdout`, `proposal_name`, `proposal_chain` |
| Exclusion and review | `class_excluded`, `excluded_reason`, `excluded_at`, `review_dismissed_at`, `needs_new_class`, `needs_new_class_note` |
| VLM | `vlm_confidence`, `vlm_prompt_pack`, `vlm_endpoint`, `vlm_model`, `vlm_class_attempted_at`, `vlm_class_empty_reason`, `vlm_raw_class`, `vlm_proposed_class_id`, `vlm_proposed_class_name`, `proposed_class_id`, `proposed_class_name` |
| Cluster | `cluster` (`ClusterRef`: `uid`, `partition_id`, `state` (`assigned`, `review`, `unassigned`), `score`, `margin`, `display_no`; `null` when the serving partition has not placed the item) |
| Near-duplicates | `near_dup_group_id`, `near_dup_group_size`, `near_dup_is_representative` |
| Probe and scores | `probe_pred_class`, `probe_pred_class_id`, `probe_pred_entropy`, `probe_disagreement`, `probe_in_scope`, `probe_model_version`, `probe_actionable`, `mistakenness_score`, `mistakenness_method`, `mistakenness_version`, `mistakenness_scored_at`, `uniqueness_score`, `dup_group_id`, `dup_group_size`, `dup_is_representative` |
| Region (item level) | `region_status`, `region_reason`, `region_rejection_reason`, `region_validated`, `region_auto_confirmed`, `region_verified`, `region_verified_at`, `region_verifier`, `region_verifier_version`, `region_visible`, `region_detector_chain`, `region_detected_at`, `region_profile`, `region_profile_revision`, `region_class_id`, `region_label_source`, `region_pairing`, `region_skip_verify` |
| Region boxes | `region_boxes`, `region_count`, `region_rejected_count`, `region_max_score`, `region_set_complete`, `region_revision` |
| Import and combine | `import_ids`, `dataset_split`, `imported_at`, `proposed_by_import`, `on_negative_frame`, `import_standalone_region`, `origin_project`, `origin_item_id`, `origin_image_id`, `origin_split`, `combine_conflict`, `combine_conflict_origins`, `combine_merged_origins` |
| Accuracy audit | `audit_sample`, `audit_batch_id`, `audit_sampled_at`, `audit_label_name`, `audit_label_source`, `audit_outcome`, `audit_human_name` (all null on an item never drawn into an audit) |
| Text | `item_text_lines` |

Endpoint-specific extra keys on top of the item:

| Endpoint | Items at | Extra keys |
|---|---|---|
| `GET /crops`, `GET /classes/{class_id}/crops` | `crops[]` | none |
| `GET /crops/{crop_id}` | body | none |
| `GET /review/{tab}` | `items[]` | `reason` |
| `GET /regions` | `items[]` | `region_box_id` |
| `GET /regions/training_candidates` | `items[]` | `region_box_id`, `selection_reason` |
| `GET /regions/suspected_false_positives` | `items[]` | `region_box_id`, `suspected_fp_distance`, `nearest_fp_subid` |
| `GET /search/text` | `items[]` | `semantic_score` |
| `GET /search/similar` | `items[]` | `semantic_score` |

### Derived and special keys

- `label_validated` is `class_validated` or `region_validated`.
- `label_locked` is the server's evaluation of [the lock rule](#the-lock-rule)
  for the whole item. A client disables nothing on its own reading of
  provenance fields; it reads this flag.
- `confidence` is the detector or classifier score stored at ingest,
  whatever wrote the current label. `class_confidence` and
  `class_confidence_source` are the confidence of the writer that set the
  label. For a VLM source the VLM category (`vlm_confidence`) maps high
  `0.92`, medium `0.70`, low `0.40` with source `vlm`. For a classifier
  source it is the stored score with source `model`. Human, move, merge,
  import, cluster-vote and unclassified-proposal labels have `null`.
- `cluster` is the served cluster placement of the item (see [Clusters](#clusters)).
  (see [Clusters](#clusters)). `cluster_similarity` is `1 - cluster_distance`.
  `cluster_is_core` is similarity at or above `core_similarity_min` (served
  on `GET /clusters`, default `0.75`). When the distance was measured against
  a cluster the item has since left, the three distance keys are `null`.
- `proposed_class_id` and `proposed_class_name` are the class a one-key
  confirm applies, on every item endpoint: the VLM suggestion when there is
  one, else `class_id` and `vlm_raw_class` or `class_name` or `""`.
- `probe_actionable` is the server's accept decision for the probe's top-1
  class. It is `true` only when `probe_in_scope` and `probe_disagreement` are
  `true` and the probe's confidence is at least
  the project's `probe_actionable_min_confidence` feature (default 0.5, echoed as
  `actionable_min_confidence` on `GET /probe/status`). Offer "accept model
  class" only when it is `true`. `probe_disagreement` is `null` when the
  item's class is outside the probe's class set.
- `region_validated` is human validation only. The detection worker's
  auto-confirm sets `region_auto_confirmed` instead: the region is accepted
  but unreviewed and stays in the `regions` review tab.
- `thumbnail_url` and each box's `thumbnail_url` are built from the
  fixed `/curation` prefix, so a frontend proxy must keep it.
- `item_text_lines` is every OCR line read on the item crop
  (`{text, box_norm, confidence, rel_height}`), `[]` when none. It is
  filled only when the active region profile has `item_text_enabled` (lines below
  its `item_text_min_confidence` are not stored). The normalized search tokens
  are storage-only and back the `item_text` filter of `GET /crops`.

### VLM class suggestion

`vlm_proposed_class_id` and `vlm_proposed_class_name` are derived from the
stored document:

| Stored state | `vlm_proposed_class_id` | `vlm_proposed_class_name` |
|---|---|---|
| `class_source` is `vlm` or `vlm_reclassified`, `class_validated` false, `class_id` set | `class_id` | `class_name` |
| `class_source` is `vlm_new_class_pending`, `class_validated` false | `null` | the proposed new class name (`null` if absent) |
| anything else, including `vlm_unmatched` and every validated class | `null` | `null` |

`vlm_class_attempted_at` and `vlm_class_empty_reason` record when a VLM was
last asked and why it gave no class: `no_answer`, `no_match`, `invalid_index`,
`unparseable` or `refused` (the provider refused the picture); `null` when it
answered. An empty answer leaves every class
field as it was. It is not `vlm_unmatched`, which means the VLM named a label
outside the registry (carried in `vlm_raw_class`). Such items stay out of the
VLM selectors for 24 hours.

Accepting a suggestion has no dedicated route:

- a registry class: `PUT /crops/{crop_id}/label` or `PUT /crops/batch_label`
  with `class_id` set to `vlm_proposed_class_id` (`label_source:
  "human_confirmed"` marks an accepted suggestion);
- a new class: `POST /classes` with `{name}` set to
  `vlm_proposed_class_name` (`409` if it exists), then label with the new
  `class_id`. To resolve every item that proposes one name at once, use
  `POST /review/new_class_proposals/resolve`.

### `class_source` and `label_source`

`GET /class_sources` returns `{class_sources: [{id, label, role,
short_label}]}`, every `class_source` value this deployment can write.
Ingest values come first and derive from the configured ingest profiles
(`OP_INGEST_PRIMARY_*`, `OP_INGEST_SECONDARY_*`). `role` is one of
`proposal`, `low_conf`, `model`, `vlm`, `vlm_unmatched`,
`vlm_new_class_pending`, `vlm_reclassified`, `cluster`, `human`, `merge`,
`label_import`. Label routes take a caller-chosen `label_source`, so a
client renders an id it does not know verbatim. `contracts/ts/classSources.ts`
is generated from the catalog.

Fixed ids include `vlm`, `vlm_unmatched`, `vlm_new_class_pending`,
`vlm_reclassified`, `human`, `human_move`,
`class_merge` and `external_label` (a validated dataset import).

### `region_boxes`

Regions are a list per item. One region is a list of one; there is no
separate single-box shape. Each element:

| Key | Meaning |
|---|---|
| `box_id` | `b<N>`, stable within the item and never reused after a delete |
| `bbox_norm` | `[x1, y1, x2, y2]` in the source-image frame, always |
| `state` | `proposed`, `accepted`, `rejected` or `false_positive` |
| `score`, `detector`, `detector_version`, `source`, `detected_at` | provenance. A box a human draws or moves has `detector` set to the profile's human detector name, `score` 1.0 and `source` `human` |
| `bbox_correct`, `confidence` | the verifier's verdict on the geometry and its category; `bbox_correct` is `null` when no verdict was given |
| `rejection_reason` | why the box is `rejected` (see below) |
| `text`, `text_raw`, `text_source`, `text_frame`, `text_reader`, `text_reader_version`, `text_confidence`, `text_conf_char_min`, `text_vlm`, `text_ocr`, `text_choice`, `text_vlm_invalid`, `text_disagreement` | per-box text, only when the region profile reads text |
| `cluster` | per-box served cluster placement (the `ClusterRef` of an item) |
| `locked` | server-derived: [the lock rule](#the-lock-rule) for this box |
| `bbox_in_parent` | server-derived: the box in the item-crop frame, clamped to `[0, 1]`; `null` when the item has no usable `bbox_norm`. Draw it on the item thumbnail as is |
| `thumbnail_url` | server-derived: `GET /crops/{crop_id}/region_thumbnail?box_id=<box_id>` |
| `display_name` | server-derived: the box's `text` when read, else the active region profile's name for one region (`Region` when it names none) and the box's 1-based place in the list, for example `Plate 2` |

Item-level summaries: `region_count` counts `accepted` boxes,
`region_rejected_count` counts `rejected` ones, `region_max_score` is the best
score, `region_set_complete` says the worker finished the set, and
`region_revision` is the token for `expected_region_revision`. It advances on
every write that changes what an editor sees.

Embeddings per box live in a separate nested field (`region_box_embeddings`)
that is not on the wire. A box a human moved is recognized as stale and
re-embedded.

The item `region_status` is derived from the boxes in a fixed order:
`detected` if any box is `accepted`, else `false_positive` if any box is
`false_positive`, else `pending_verification` if any is `proposed`, else
`verify_rejected` if any is `rejected`, else the empty status. The item-level
`region_rejection_reason` mirrors the best rejected box only when the item
has no `accepted` or `false_positive` box.

A verifier-rejected box is kept with `state: rejected`. Its
`rejection_reason` is `region_visible_elsewhere` (the verifier says the
region is elsewhere), `sanity_reject:<gate reason>` (the geometry gate),
`verifier_no_verdict` (no verdict after the allowed attempts), or the
human reason. `GET /regions/vocabulary` serves these as `rejection_reasons[]`
(`id`, `label`, `kind` of `model_verdict`, `automatic`, `needs_human` or
`human`, `match` of `exact` or `prefix`, `label_template`). A rejected box is
never an accepted region: browse, clustering and export ignore it. A human
reverses a rejection with a confirm write; region undo restores it.

### Text reading

A box's `text` is the chosen reading. Which reader fills it is the region
profile's `text_reader`:

| `text_reader` | Region OCR runs | `text` |
|---|---|---|
| `none` | never | no text on the box |
| `vlm` | only when no VLM is configured | the VLM's reading |
| `ocr` | always | the OCR reading (the VLM's if OCR read nothing) |
| `vlm_then_ocr` (default) | when the VLM read nothing | the VLM's, else the OCR's |
| `both` | always | the VLM's, else the OCR's |

- `text_source` is `vlm`, `ocr` or `human`. `text_reader` and
  `text_reader_version` name the model that read it: `vlm` and the VLM model id, or the OCR
  recognizer and its version. `text_conf_char_min` is the lowest single-character probability of
  the kept OCR lines, absent when the pipeline did not report it. `text_confidence` is the
  VLM category mapped to 0.92, 0.70 or 0.40, or the minimum recognition score
  of the kept OCR lines. `text_raw` is every OCR line, unfiltered. `text_vlm`
  and `text_ocr` are each reader's own reading. `text_disagreement` is
  `true` or `false` when both valid readings exist, else `null`.
- `text_choice` is why the chosen reading won: `readers_agree`,
  `vlm_preferred`, `vlm_only`, `ocr_only`, `ocr_mode`, `vlm_invalid`,
  `no_valid_reading` (`text` is `null`), `vote` (a vote over the frames of one object won) or
  `human`.
- `text_vlm_invalid` says why a VLM reading is not text: `placeholder`,
  `no_reading`, `sequence`, `charset`, `too_short`, `too_long`, `format`.
- The rules and the choice values are served as `text_rules` and
  `text_choices` on `GET /regions/vocabulary` (`null` rules without a
  profile). A reading that is a "no reading" word, a placeholder from the
  active pack, a repeated or ascending sequence (when the profile rejects
  them), or outside the profile's charset, length or format is not text.
- With no VLM configured the worker calls no VLM. Detector regions are
  written `detected` with `region_verified` false (chain entry
  `<src>:accepted_unverified`) and their text comes from OCR.
- The VLM's reply keys `region_bbox_correct`, `region_confidence` and
  `region_text` are a fixed protocol of the prompt packs. They are stored as
  the box's `bbox_correct`, `confidence` and `text`.
- The chosen text of a box is derived from its stored readings when the item is
  folded, so a change of the rules is applied by the `fold_rebuild` job.

### `region_detector_chain`

A list of strings, oldest first, each `<actor>:<event>` with no version or
timestamp, unique per document and capped at 16. `<det>` is the profile's
detector, `<seg>` its segmenter, `<ocr>` its OCR recognizer and `<src>`
whichever produced the candidate.

| Entry | Meaning |
|---|---|
| `<det>:hit`, `<det>:miss` | the detector found, or found no, candidate |
| `<seg>:hit`, `<seg>:miss` | the segmenter found, or found no, candidate |
| `vlm_visible:yes`, `vlm_visible:no` | the VLM pre-filter saw, or did not see, a region |
| `vlm_visible:no_verdict` | no verdict after the allowed attempts; the item goes on to detection |
| `<src>:combined_verify_ok` | the VLM confirmed the candidate (written `detected`) |
| `<src>:combined_verify_reject`, `...:region_visible_elsewhere`, `...:verifier_no_verdict` | the VLM rejected the candidate, with the reason |
| `<src>:vlm_reject:verifier_no_verdict` | the same, from the per-crop cascade |
| `<src>:combined_no_region_visible` | the VLM sees no region at all |
| `<src>:sanity_reject:<reason>` | the geometry gate refused the box |
| `<seg>:skip_vlm_verify` | a high-score segmenter box written without a VLM call |
| `<src>:accepted_unverified` | no VLM configured |
| `<ocr>:text_hint:hit`, `:miss`, `:no_region_shape`, `<seg>:text_hint:miss` | the OCR-hinted segmenter re-pass |

A VLM reply that sees a region but gives no box verdict is not a reject.
Nothing is written and the item stays pending for a retry. Retries are
bounded per item and stage by `OP_REGION_WORKER_MAX_NO_VERDICT_ATTEMPTS`
(default 3). At the cap the combined stage writes `verify_rejected` with
`verifier_no_verdict` and keeps the box rejected so a human can confirm it.
A transport failure (no reply) is retried and never counted.

Readers match whole entries with `term` queries. For example
`GET /regions/training_candidates?mode=detector_blind_spots` requires
`<det>:miss`.

### Region lifecycle vocabulary

`GET /regions/statuses` serves the lifecycle. The source is
`src/config/region_state.py`, also emitted to `contracts/ts/regionStatus.ts`.

```json
{"statuses": [{"value": "no_region_visible", "label": "no region visible", "role": "absent",
               "terminal": true, "human_writable": true, "clears_box": true, "wants_reason": true}],
 "confirm_status": "detected", "reject_status": "no_region_visible",
 "false_positive_status": "false_positive",
 "box_states": [{"value": "accepted", "label": "accepted", "role": "accepted", "tone": "accepted",
                 "human_writable": true, "exported": true, "dashed": false, "dim": false, "badge": null}],
 "box_state_routes": [{"route": "PUT /crops/{crop_id}/regions",
                       "states": ["proposed", "accepted", "rejected", "false_positive"],
                       "new_box_default": "accepted"}]}
```

Item statuses: `pending_detection`, `pending_verification`, `detected`,
`verify_rejected`, `no_region_box`, `no_region_visible`, `detection_failed`,
`false_positive`. `role` is `pending`, `positive`, `rejected`, `absent`,
`false_positive` or `failed`. `tone` is a semantic meaning, not a color.
`box_state_routes` lists which box states each write route accepts and the
default state of a new box.

## Crops: browse, label, undo

### Browse

| Method | Path | Response |
|---|---|---|
| GET | `/crops` | `CropsPageResponse`: `crops[]`, `total` (exact when a summary answers it, else at most 10,000), `total_capped` (more items than `total`), `total_unknown` (the count did not finish in time: show "many"), `hidden` (`test_holdout`, `excluded`, `capped`), `limit`, `next_cursor`, `sort_applied`, `sort_options[]`, `empty_reason`, `empty_message`, `method`, `version`, `n_pool` |
| GET | `/crops/locate` | `CropLocate`: where one item sits in the list `GET /crops` would serve for the same query. `crop_id` required; the other parameters are those of `GET /crops` except `cursor`, `limit` and `ids`. `{crop_id, in_view, index, index_capped, total, total_capped, total_unknown, cursor_before, cursor_after, reason, reason_message}`: `index` is 0-based (`index_capped`: more than 10,000 items come before it), `cursor_before` starts a page at the item (`null` for the first), `cursor_after` resumes right after it. Outside the list `index` is `null` and `reason` is `not_found` or `filtered_out`. Not available under a computed `order` (`400`) |
| GET | `/images/locate` | `ImageLocate`: where one image sits in the list `GET /images` would serve for the same query. `target_image_id` required (`image_id` is the item filter's own parameter); the other parameters are those of `GET /images` except `cursor` and `limit`. `{image_id, in_view, index, total, cursor_before, cursor_after, reason, reason_message}` as `CropLocate` |
| GET | `/table/columns` | `TableColumns`: `rows` (`detections` or `images`), `columns[]` (`id`, `label`, `sortable`, `align`, `kind`) and the `default` ids |
| GET | `/table` | `TablePage`: `rows`, the requested `columns[]`, `items[]` (`crop_id`, `image_id`, `thumbnail_url`, `cells{column: {text, value, tone}}`), `total`, `total_capped`, `total_unknown`, `limit`, `next_cursor`, `sort_applied`, `sort_options[]` (`<column>:<asc\|desc>`), `hidden`, `empty_reason`, `empty_message`. Takes the shared item filter, `rows`, `columns` (comma list; an unknown id is `422 unknown_column`), `sort`, `cursor`, `limit` (1 to 200); `rows=images` also takes the image-only filters of `GET /images` |
| GET | `/crops/{crop_id}` | item (`404` when unknown) |
| GET | `/crops/{crop_id}/history` | `{crop_id, entries[]}`: `class_id_history` oldest first |
| GET | `/classes/{class_id}/crops` | `CropsPageResponse` (`cursor`, `limit`, `include_test`) |

`GET /crops` query parameters:

| Parameter | Meaning |
|---|---|
| `cursor`, `limit` (1 to 500, default 50) | paging, see Paging and ordering |
| `sort` | `<field>[:asc\|desc]`, default `updated_at:desc`. The response's `sort_options` lists every id with its label: `updated_at`, `created_at`, `confidence`, `detector_confidence`, `crop_rank_in_image`, `crop_area_norm`, `blur_lap_ratio`, `cluster_score`, `mistakenness_score`, `uniqueness_score`, `class_name`, `detector_class_name`, `validated`, each `:asc` or `:desc`. Anything else is `400`. Ignored by `order=outliers` and `order=diverse` |
| `cluster_uid`, `label_source`, `class_source`, `label_validated`, `source` | exact filters. A class is filtered by name (`class_name`, repeatable; the shared item filter): `class_id` is not a query parameter. `GET /classes/{class_id}/crops` is the by-id listing |
| `needs_new_class`, `review_dismissed` | boolean filters |
| `ids` | comma-separated, at most 500. Returns exactly those items in that order, drops missing ids and ignores every other filter |
| `include_test`, `include_excluded` | include frozen test-holdout and excluded items |
| `max_rank`, `min_blur_ratio`, `classifier_conf_lt`, `conf_min`, `conf_max` | numeric bands (`400` if `conf_min` is above `conf_max`) |
| `order` | `default`, `outliers`, `core_first`, `diverse`. `outliers` and `core_first` need `cluster_uid` and order by distance to the live centroid of the matched members. `method` reports the order that ran |
| `k` | 1 to 10000, `order=diverse` only: the first `k` k-center-greedy picks; `total` is then `k` |
| `item_text` | at most 200 characters. Every letter or digit word must be a case-insensitive prefix of one of the item's text tokens. A query with no letter or digit is `400` |
| `import_id` | items whose label or proposal came from that dataset import |
| `dataset_split` | `train`, `val` or `test` as imported |
| `on_negative_frame` | `true` keeps only items on a reviewed-negative frame, `false` hides them |
| `proposed_by_import` | `true` keeps items an import proposed, `false` hides them |
| `taken_from`, `taken_to` | inclusive ISO days on the capture time: `capture_taken_utc`, else `capture_taken_local` (floating wall-clock time read as UTC). Items with no capture time never match. `400` when `taken_from` is after `taken_to`. Part of the shared item filter, so every route that takes it accepts them |
| `cluster_uid` | repeatable, at most 200: items in any of these clusters of the serving partition |
| `geo_bbox`, `geo_polygon`, `has_location` | `west,south,east,north` (`west > east` crosses the antimeridian), `lon,lat;lon,lat;...` (3 to 64 vertices) and a boolean, on the stored position of the item's image, snapped to the location policy (`store_coarse` rounds the area to the stored precision, `drop` matches nothing). `400` for a malformed area |
| `near_dup_group` | items on the images of one near-duplicate group |
| `image_id` | repeatable, at most 200: only items on these images (the map opens the list on one cell's photos) |

### Human class writes

Every write below is a recorded human write: it snapshots the item's
pre-write class state into `class_id_history`, so the undo routes can restore
it. Human writes are not blocked by [the lock rule](#the-lock-rule). The lock
applies to automated writers.

| Method | Path | Body | Response | Notes |
|---|---|---|---|---|
| PUT | `/crops/{crop_id}/label` | `CropLabelRequest`: `class_id`, `label_source` (`human` default, `human_confirmed`, `new_class_proposal`) | `{crop_id, class_id, class_name, op_id}` | the write is synchronous and recorded as a [label operation](#label-operations) in the same request (`op_id`); `POST /label_ops/{op_id}/undo` restores the previous class. `400` for an unknown `class_id`, `404` for an unknown crop. The server always writes `class_source: "human"` and `class_validated: true` |
| PUT | `/crops/batch_label` | `CropBatchLabelRequest`: `crop_ids`, `class_id`, `label_source` | `202 {op_id, job_id, status}`; the job's `result` (`GET /jobs/{job_id}`) is `{op_id, updated, conflicts, complete}`, `conflicts` the count of crops not written | `op_id` names the recorded [label operation](#label-operations) (`null` with `job_id` when nothing was selected; a dry run answers `200 {dry_run, selected}`) |
| POST | `/crops/move` | `CropMoveRequest`: `cluster_uid`, `crop_ids` or a `selection`, `dry_run` | `202` with `{op_id, job_id}`; follow `GET /curation/projects/{project}/jobs/{job_id}` | placement only: the crops join a cluster of the serving partition (`cluster_assigned_by: edit`), a human-owned class is cleared, a machine suggestion is kept, nothing is validated. `400` when `cluster_uid` is not a cluster of the serving partition; nothing is written |
| POST | `/crops/flag_new_class` | `{crop_ids, note}` | `{flagged, errors}` | sets `needs_new_class` |
| POST | `/crops/batch_exclude` | `{crop_ids, reason}` or a `selection`; `dry_run` | `{excluded, updated_ids, errors}` (dry run: `{dry_run, selected}`) | sets `class_excluded`, clears `class_validated` and records the prior validation (`excluded_prior_class_validated`); the item keeps its place in the serving partition and every cluster reader skips it |
| POST | `/crops/batch_unexclude` | `{crop_ids}` or a `selection`; `dry_run` | `{unexcluded, updated_ids, errors}` | `updated_ids` are the items actually restored (an item that was not excluded is in neither the count nor the ids). Restores the recorded validation (`class_validated`); the item never left its cluster. An item excluded before the prior state was recorded is validated again only when its class is human-sourced. Items that are not excluded are untouched |
| POST | `/crops/{crop_id}/discard` | `{clear_class: true, dismiss_from_review: false}`, `422` if both false | the item | clears class, provenance and validation and drops the item to the residual pool, and/or hides it from every review tab. Recorded and undoable |
| POST | `/crops/discard_batch` | `{crop_ids, clear_class, dismiss_from_review}` | `{items[], discarded, not_found}` | one operation of claims; the undo is `POST /crops/label/undo_batch` on the discarded ids |
| POST | `/crops/{crop_id}/review_dismiss` | | `{crop_id, dismissed}` | one-way review hide, not recorded. Prefer `discard` with `clear_class: false` and `dismiss_from_review: true` |
| POST | `/crops/{crop_id}/review_undismiss` | | the item | clears `review_dismissed_at` |
| POST | `/crops/{crop_id}/vlm_dismiss` | | the item | rejects the VLM's class suggestion. While the VLM's suggestion is that one the suggestion keys are `null`. A different later suggestion shows again. `409` when there is no suggestion |

### Undo

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| POST | `/crops/{crop_id}/label/undo` | | the restored item | `404` unknown crop, `409` nothing to undo |
| POST | `/crops/label/undo_batch` | `{crop_ids}` (at most 5,000) | `CropUndoBatchResponse`: `{items[], undone, nothing_to_undo, not_found}` | `409` when no crop had anything to undo. Each crop's newest label, move, resolve or discard operation is withdrawn whole (a bulk accept is not stepped back over); a crop with none has its class cleared unless the operation is a region write. A step-back is itself an operation and is never withdrawn. To undo a whole bulk label or move use `POST /label_ops/{op_id}/undo` |
| POST | `/crops/{crop_id}/region/undo` | | the restored item | `404`, `409` nothing to undo |
| POST | `/crops/region/undo_batch` | `{crop_ids}` | `{items[], undone, nothing_to_undo, not_found}` | `409` when no crop had anything to undo. More than `OP_BATCH_SYNC_MAX` crops answer `202` with a job (pages of 1,000). A move that dropped boxes is not a region write: the crop answers `nothing_to_undo` and the move is undone by `POST /crops/{crop_id}/geometry/undo` |
| POST | `/crops/{crop_id}/vlm_dismiss/undo` | | the restored item | `409` no dismissal to undo |
| POST | `/crops/{crop_id}/geometry/undo` | `{expected_geometry_revision}` | `GeometryWritten` | `404`, `409 geometry_conflict` (the item moved since the editor looked; carries the current item), `409 nothing_to_undo`, `409 regions_changed` (the edit dropped region boxes and a region write came since). An undo of an undo is not restorable; undoing a move that dropped region boxes puts them back |

### Annotation writes: draw, move, delete

A person's drawn, moved or deleted box is locked: re-detect, open-vocabulary runs, dataset-import reconcile and re-ingest never move, delete or re-create it (`is_locked_geometry`). The item wire serves `geometry_revision`, `geometry_source` (`detector`, `human`, `import`), `geometry_locked` (the editor's lock: an import's box, the test holdout or a person's deletion; a person's own box stays editable) and `lock_label`; `geometry_revision` counts only what changes the box (a draw, a move, their undo, a machine box write), not a label, a freeze or a region edit; `thumbnail_url` ends `?v=<digest of the item box>`, so a re-detect that moves an unpinned box changes it too.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| POST | `/images/{image_id}/items` | `{bbox_norm, class_name, request_id}` | `ItemCreated`: `{item, created, image_boxes[], image_counts, embedding_state, embedding_message}`. `201`, or `200` with `created: false` when `request_id` was already used | `404 image_not_found`; `409 request_id_reused` (same `request_id`, other box or class; carries the stored item; a repeat is answered before the class is checked again); `422 unknown_class` (unknown or deprecated name), `box_out_of_image`, `degenerate_box`, `box_too_small` (with `min_side`) |
| PATCH | `/crops/{crop_id}/geometry` | `{bbox_norm, expected_geometry_revision, drop_region_box_ids[]}` | `GeometryWritten`: `{item, image_boxes[], embedding_state, embedding_message}` | `404`; `409 geometry_conflict` with `current_geometry_revision` and the current `item`; `422 regions_outside_item` with `box_ids` until they are listed in `drop_region_box_ids`; the box refusals above |
| GET | `/exclude_reasons` | | `{reasons: [{id, label}]}` | |

- The drawn item has a human class, `geometry_source: human`, `geometry_revision: 1`, and is held out (with the image's `dataset_split`) when the image's items are. It is embedded in the request; when that fails the write stands and `embedding_state` is `deferred` with a served `embedding_message`.
- A move keeps the machine's box once in `detector_bbox_norm`, clears the vector, evicts the cached crop picture and re-ranks the image. The `crop_id` never changes.
- Delete is `POST /crops/batch_exclude` with `reason: not_an_object`; `POST /crops/batch_unexclude` restores it. The item stays a document, so its box keeps blocking a re-detect.

- A geometry snapshot holds `bbox_norm`, `crop_area_norm`, `geometry_source`, `detector_bbox_norm` and `crop_rank_in_image`; the restore moves `geometry_revision` forward, drops the vector and re-embeds.
- A class snapshot holds `class_id`, `class_name`, `class_source`,
  `label_source`, `confidence`, `class_detector`, `class_detector_version`,
  `class_labeler`, `class_labeled_at` and `class_validated`. Repeated undo steps back
  through successive human writes.
  A restore returns `class_validated` and the class fields as recorded; the item's place in the serving partition (`cluster_uid` and the rest of `cluster_*`) is not touched by a label undo. Undo on an excluded item
  keeps it excluded.
- A region snapshot holds `region_boxes` with its summaries,
  `region_status`, `region_verified*`, `region_verifier*`,
  `region_validated`, `region_label_source`, `region_detected_at` and
  `region_rejection_reason`. Class fields are untouched.
- A snapshot also holds `label_op_id` (the operation tag before the write), and, for an item drawn into the accuracy audit, the audit verdict (`audit_outcome`, `audit_human_name`); an undo puts both back, so the item returns to the audit queue.
- History entries (`GET /crops/{crop_id}/history`) add `op_id` (the label operation that made the write, or whose write an undo entry cancelled), `writer` (for example
  `human:label_crop`, `human:discard_crop`, `class_merge`, `vlm_pipeline`) and
  `at`. Keys that were not recorded are `null`.
- Which route to call: label or confirm with `PUT /crops/{crop_id}/label`;
  hide or clear with `POST /crops/{crop_id}/discard`; revert with the undo
  routes.

### Label operations

`PUT /crops/batch_label` and `POST /crops/move` (explicit ids or a `selection`) are recorded as
operations: a record under the project's state dir (the newest 200 kept; a pruned one answers
`404`), a `label_op_id` tag on each written item and an `op_id` on its class history entry. Undoing
an operation restores each item that still carries its label and nothing else; a later edit always
wins.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/label_ops` | query `limit` (1 to 50, default 20), `undoable`, `cursor` (the previous page's `next_cursor`; an opaque token) | `LabelOpList`: `{items[], limit, retention, next_cursor}`, newest first by `op_id`; `next_cursor` is the token of the page's last `op_id` while an older operation exists, else `null`. Each `LabelOp`: `op_id`, `kind` (`label` or `move`), `at`, `finished_at`, `class_name` (the name written; class ids are never served), `target_cluster_id`, `target_kind` (`class` or `candidate`), `label_source`, `target` (`crop_ids` or `selection`), `selected`, `count`, `current` (items still carrying the label), `status`, `undone`, `undoable`, `last_undo` | `422` for `limit` above 50; `400 cursor_invalid` for a cursor this list did not serve |
| POST | `/label_ops/{op_id}/undo` | `{dry_run}` (default `true`) | `LabelOpUndoResponse`: `{op_id, dry_run, status, matched, restored, already_undone, kept_changed, kept_holdout, kept_stale_class}` | `404 label_op_not_found`; `409 already_undone`, `label_op_busy` (another undo is running in the project), `label_op_in_progress` (the operation is still being written) |

- `status` is `writing`, `interrupted` (the writer died; its items are found through the tag),
  `written`, `undoing`, `undo_interrupted` (re-send the undo to resume) or `undone`. `undoable` is
  true while `current` is above zero and the operation is not being written or undone, so an
  operation stays undoable after some of its items were edited, and again after undoing a later
  operation hands items back.
- Per item, the outcome is one of: `restored`; `already_undone` (undone by an earlier pass or one by
  one); `kept_changed` (relabelled, moved, excluded after the operation, class merged, deleted, or a
  later operation sits on top); `kept_holdout` (frozen in the test holdout, never touched by a bulk
  undo); `kept_stale_class` (the class to restore was renamed since). `matched` equals the sum of
  the six counts. `conflict_ids` lists at most 100 items a concurrent write kept from restoring.
- The undo runs inside the request, one paged conditional bulk (500 documents) at a time, and takes
  no ids: it works from the stored operation, so an operation larger than 5,000 items is undoable.
  A dry run reads the same pages and writes nothing.

## Regions: multi-box edits and queues

The region write routes, `GET /regions`, `GET /regions/training_candidates`, `GET /regions/suspected_false_positives`, `POST /regions/fp_centroids/build`, the region undo routes and the region
cluster cards need an active region profile. Without one they
answer `409` `{detail: {error: "no_active_profile", message: "no region profile is configured"}}` (published as `RegionProfileUnavailableResponse` on every such route).

### Per-box edits

These are the only human routes that write box geometry or per-box state.
Every one builds its update through the same code, snapshots the pre-write
region state for [region undo](#undo), and returns the post-write item so a
client adopts it instead of re-deriving it.

| Method | Path | Body | Response |
|---|---|---|---|
| PUT | `/crops/{crop_id}/regions` | `ItemRegionsRequest` | `{crop_id, item, vector_refresh}` |
| PATCH | `/crops/{crop_id}/regions/{box_id}` | `BoxPatchRequest` | `{crop_id, box_id, item, vector_refresh}` |
| POST | `/regions/batch_box_state` | `BatchBoxStateRequest` | `{updated, conflicts[], invalid[], items[], vector_refresh}` (rows: one per targeted box, with `region_box_id`) |
| PATCH | `/crops/{crop_id}/region_meta` | `ItemRegionMetaRequest` | `{crop_id, updated_fields[], item, vector_refresh}` |
| POST | `/regions/batch_status` | `CropBatchStatusRequest` | `{updated, conflicts[], invalid[], items[], vector_refresh}` |

Every edit is a person's claim, appended in one transaction under the item lock (the human-act
service): the person's box, state, text and verdict beat any later worker write, and the edit is
undone as a claim. `expected_region_revision` is compared under that lock. After the commit the
boxes that have no vector at their item's revision are embedded and the vectors of boxes the edit
dropped are deleted; `vector_refresh` is `{embedded, pending}` (`pending`: no engine, an unreadable
photo, or the box moved again; the `embed` reprocess scope picks them up). A failure there never
fails the edit. A box a person draws is minted above every id the item's claim log ever named, so an
id is never reused.

`PUT /crops/{crop_id}/regions` sets the full box list, in display order.
An element (`BoxWriteElement`: `box_id`, `bbox_norm`, `state`, `text`; extra
keys are `422`) is:

| Element | Effect |
|---|---|
| `{box_id}` alone | the stored box is untouched |
| `{box_id, bbox_norm}` | a moved box. Within `1e-4` per coordinate of the stored box it is a confirmation: the stored coordinates and provenance are kept. A different box is human geometry: `detector` is the human detector, `score` is 1.0, `source` is `human`, the verdict keys are cleared. State and text stay |
| `{box_id, state}` or `{box_id, bbox_norm, state}` | also changes the state |
| `{box_id: null, bbox_norm, state?}` | a new box. The server assigns the next `b<N>`. The default state is `accepted` |
| a stored box that is omitted | deleted |

Other fields: `frame` (`source` default; `parent` is the item crop's own
frame, projected through the item's stored `bbox_norm`, `422` if the item has
none), `region_status` (a whole-set status applied to the built list in the
same write), `region_label_source` (default `human`) and
`expected_region_revision`. An empty list is the human "no region visible".

`PATCH /crops/{crop_id}/regions/{box_id}` takes `state`, `text`,
`region_label_source` and `expected_region_revision`. At least one of `state`
and `text` is required (`400`). Siblings are untouched. Reversing a rejection
of one box is `{"state": "accepted"}`, which keeps the box's provenance and
clears its rejection reason.

`POST /regions/batch_box_state` flips one state on named boxes across items
(`targets: [{crop_id, box_id}]`, `state`, `region_label_source`,
`expected_region_revisions` keyed by crop id). Only the named boxes change.

`PATCH /crops/{crop_id}/region_meta` takes `region_status`,
`region_rejection_reason` and `region_label_source`; only provided fields are
written. `POST /regions/batch_status` takes `crop_ids`, `region_status` and
`region_label_source` and flips every box of each item. The deprecated
`region_verified` key is accepted and ignored: the server derives it.

Errors for the box routes:

| Status | Cause |
|---|---|
| `400` | `PATCH` with neither `state` nor `text`; a `region_status` that is not human-writable on `region_meta` and `batch_status` |
| `404` | unknown crop |
| `409 region_conflict` | stale `expected_region_revision`; the body carries `current_region_revision`, `current_box_ids` and the current `item` |
| `409` | no region profile is active |
| `422 too_many_boxes` | more elements than `limits.max_boxes_per_write` (`OP_REGION_MAX_BOXES_PER_WRITE`, default and ceiling 74, lowered to 49 or 37 when the project has a second or third box space; served on `GET /health` and `GET /regions/vocabulary`) |
| `422 region_text_disabled` | a `text` element on a profile whose `text_reader` is `none` |
| `422` | a `state` not allowed on that route, an out-of-range or degenerate box, a new box without `bbox_norm`, a duplicate or unknown `box_id`, `no_region_visible` together with boxes, `detected` with no accepted or confirmable box |

In the batch routes a per-crop refusal is reported in `invalid[]` (`{crop_id,
detail}`) and a stale revision in `conflicts[]`. The rest are written.

### Lifecycle rules

Every human region writer enforces, server-side:

- a status with `clears_box` (`no_region_visible`) empties `region_boxes`,
  whichever writer set it. An empty list written by `PUT` is that same
  status;
- `region_verified` is `true` exactly when `region_status` is `detected`. It
  is never taken from the request;
- `detected` on an item with no accepted or confirmable box is refused. A
  whole-set confirm settles the `proposed` boxes and never overrides a
  per-box decision. When nothing is `proposed` or `accepted` it reopens only
  the boxes the verifier rejected. A human's own reject and a sanity-gate
  reject are never reopened by it;
- human writes set `region_validated`. A box write that leaves a `proposed`
  box is a partial review and leaves it as stored;
- a box that becomes `false_positive` keeps its cluster placement until the next clustering run,
  which clusters only `proposed` and `accepted` boxes;
- a write that re-asserts the stored status re-derives nothing: cluster
  placement stays;
- a human reject stamps the box as human-owned; a human-typed text sets
  `text_source` to `human`.

Writable item statuses are the `human_writable` rows of
`GET /regions/statuses`: `detected`, `verify_rejected`, `no_region_visible`
and `false_positive`.

### Region browse, clusters and false positives

| Method | Path | Notes |
|---|---|---|
| GET | `/regions` | `RegionRowPage`. Filters: `cursor`, `limit` (max 200), `cluster_uid` (the item cluster), `max_rank`, `min_score`, `max_score`, `verified`, `detector`, `text`, `box_state`, `status`, `include_test` |
| GET | `/regions/statuses` | the lifecycle vocabulary (see above) |
| GET | `/regions/vocabulary` | `RegionVocabularyResponse`: `detectors[]` (`id`, `label`, `role`, `filterable`), `region_sources[]`, `chain_actors[]`, `rejection_reasons[]`, `text_rules`, `text_choices`, `region_profile` summary. Built from the active profile, the ingest profiles and the VLM registry, never from a fixed model id |
| GET | `/regions/training_candidates` | `RegionRowPage`, `mode` required |
| GET | `/regions/suspected_false_positives` | `RegionRowPage`. `threshold` (0 to 2) is optional; omitted, the server applies `default_threshold` (0.35) and serves both |
| GET | `/regions/clusters` | cluster cards (`max_clusters`, `per_cluster`, `max_rank`) |
| POST | `/regions/fp_centroids/build` | 202 job: rebuild the false-positive sub-centroids from FP boxes |
| GET | `/crops/{crop_id}/region_thumbnail` | `box_id` is required (`422 box_id_required`, `404 unknown_box_id`), `size` 32 to 512 (the longest edge: a copy the engine writes once and keeps; without it, the crop at its own size). Renders that box, also a rejected one |

Rows. `GET /regions`, `/regions/training_candidates`,
`/regions/suspected_false_positives`, the representatives of
`/regions/clusters` and the items of the batch box routes are rows: the full
wire item plus `region_box_id` (`null` for an item-level row). `total` counts
items (`hasMore = page * page_size < total`), `total_rows` counts rows, and a
page returns every row of its items. Pages come newest item first (`item_key` descending). Each count
says what it is: `total` and `total_rows` stop at 10,000 (`total_capped`, `total_rows_capped`), and
when a count did not finish in its time budget (or a fuzzy `text` search read its candidate limit)
`total_unknown` / `total_rows_unknown` is `true` and the number means nothing: show "many". A count
that did not finish is never served as a number. `rows_truncated` is gone: every matching box of a
page item is a row.

`GET /regions` filters. The box filters (`detector`, `min_score`,
`max_score`, `text`, `box_state`) all apply to the same box, and each matching box is its own row.
With no box filter and no `status` the rows are the accepted and
`false_positive` boxes. The item filters (`status`, `cluster_uid`,
`verified`, `max_rank`) select items. `status` is any value from
`GET /regions/statuses` (`400` otherwise) and lists every item in that status
as item rows. `box_state` is `proposed`, `accepted`, `rejected` or
`false_positive` (`400` otherwise).

`text` with no `text_match` is a fragment of 3 or more characters (shorter: `400 text_too_short`).
`cluster_uid` on `GET /regions` answers `400` ("not available yet") until the cluster reads move to
the record store (lane S6a).

`training_candidates` modes:

| Mode | Unit | Selects |
|---|---|---|
| `detector_blind_spots` | box | the detector missed and the segmenter found it (`<det>:miss` in the chain) |
| `low_conf_correct` | box | accepted boxes with a low score |
| `false_positives` | box | boxes a human marked false positive |
| `disagreement` | item | detector and segmenter both fired (`<det>:hit` and `<seg>:hit`) |
| `human_corrected` | item | a human moved or drew the box over a machine proposal |

An unknown mode is `400`. Each row's `selection_reason` states why it was
selected. `GET /training_cohorts` serves the same cohorts as links.

`GET /regions/suspected_false_positives` scores boxes: an accepted box with a
vector, of an item that is not test-holdout and not human-decided, and not
itself a human's or an import's box. Each row is one box with
`suspected_fp_distance` and `nearest_fp_subid`. It pages rows directly, so
`total == total_rows`. The matcher is double-layered: the build sub-types the
false-positive boxes into `k` sub-clusters and keeps one centroid per
sub-type. A candidate matches the nearest of them. Re-run the build after
marking a batch of false positives.

Region clustering is over boxes and is a cluster run with target `region_box`
(`POST /clusters/runs`, see [Clusters](#clusters)). A card's `size` is the number of items with
at least one box in the cluster and `box_count` is the number of boxes.
`representatives` are rows for the boxes nearest the centroid, next to
`representative_crop_ids`, `representative_box_ids` and
`representative_thumb_urls`. The permanent false-positive cluster (`-100`)
pins first. The count fields name their unit: the centroid build has `n_boxes`.

Automated region writers (worker, clustering, reprocess) never touch a locked
box or a human-final item (see [the lock rule](#the-lock-rule)).

### Cohorts

`GET /training_cohorts?class_id=` returns `{cohorts: [{id, label,
description, cutoffs, endpoint, params, row_kind}]}`. Fetch a cohort's rows
with `GET {endpoint}` and `params`. Core cohorts are `validated`,
`needs_labeling`, `low_confidence` (`cutoffs.classifier_conf_lt`, the
backend's review band) and `model_disagreements` (`row_kind: crop`). With a
region profile active, the `/regions/training_candidates` modes follow
(`row_kind: region`).

### Per-class thresholds

One definition (`src/services/curation/dataset_thresholds.py`) serves both
training preflight and every count display:

```json
"thresholds": {"block_below": 20, "warn_below": 500, "min_test_per_class": 5,
               "min_train_per_class": 1, "min_val_per_class": 1,
               "aug_target_min": 500, "aug_target_max": 3000}
```

`adequacy` is `block` below `block_below` validated items, `warn` below
`warn_below`, else `ok`. `aug_target` is the validated count clamped to
`[aug_target_min, aug_target_max]`; `aug_gap` is `aug_target` minus the
validated count. `trainable` is validated minus test-holdout minus excluded;
`trainable_gap` is `max(0, block_below - trainable)`. These appear on
`GET /classes` (`thresholds`, per-class `adequacy`, `trainable`,
`trainable_gap`), `GET /stats/classes` (also `aug_target`, `aug_gap`),
`POST /train/preflight` and `GET /test_holdout/stats`
(`min_test_per_class` and per-class `deficient`).

## Review queues

`GET /review/tabs` serves the queues, in order: `to_label` (no class yet), `check_machine` (a
machine class nobody confirmed), `disagreements` (the VLM answer matched no class, the VLM and the
detector name different classes, or the new model disagrees with a validated label),
`new_class_proposals`, `audit` (only while a drawn audit sample is pending) and `regions` (only
while a region profile is active). A queue that cannot fill is not listed; `GET /next_steps` says
what to do. The route takes the same filter as `GET /review/{queue}`, and `count` is the queue's
items under that filter. The other tab ids (`all`, `mismatches`, `vlm_low_conf`,
`detector_disagreements`, `outliers`, `uncertainty`, `model_disagreements`, `primary_low_conf`,
`classifier_blind_spots`, `imported`) are `review_tab` filter values on every list route and are
`404 not_a_queue` as `/review/{tab}` paths.

`{tabs: [{id, label, description, filters, filter_defaults, filter_specs, count, count_capped,
count_unknown, available, unavailable_reason}], default_tab, empty_state}`. `count` is exact when a
summary answers it; `count_capped` says it stopped at the cap (read "10,000+") and `count_unknown`
that the count did not finish in time (read "many"). A queue whose rows cannot be read yet is
listed with `available` false, `count` 0 and the sentence in `unavailable_reason` (a client shows
the tab disabled with that sentence as help text); the rail never fails whole and never drops a tab
silently. `default_tab` is the first available queue with work (an unknown count counts as work),
`null` when every queue is empty.
`filters` is the list of query parameters a queue honors (a parameter that is
not listed is accepted and ignored). `filter_defaults` is the value applied
when a parameter is omitted. `filter_specs` self-describes EVERY filter in
`filters` (`{param, kind, label, options: [{value, label}], min, max,
description}`) so a client renders it generically. `kind` is `enum` (pick
one of `options`), `multi_enum` (repeatable parameter, any of `options`:
`origin`, `embedding_state`, `review_status`), `class_names` (repeatable
class NAME, no fixed options: the names come from `GET /classes` and the
detector labels of `GET /ingest/config`), `bool`, `number` / `integer`
(`min`, `max`) or `text`. `empty_state` is `{has_probe_predictions,
has_item_scores, has_unembedded_items,
suggested_reprocess}`: `suggested_reprocess` is the dry-run embed
`ReprocessRequest` exactly when `has_unembedded_items` is true, so an empty queue
can offer the embed action. `has_unembedded_items` is `null`, and `suggested_reprocess` `null`,
until the vector state is on the record (lane S3): unknown, never false.

| Method | Path | Notes |
|---|---|---|
| GET | `/review/tabs` | `ReviewTabsResponse` |
| GET | `/review/{queue}` | `ReviewQueuePage` (`404 not_a_queue` for any other id): `items[]` (item plus `reason`), `total` (with `total_capped`, `total_unknown`), `limit`, `next_cursor`, `sort_applied`, `sort_fallback_reason`, `empty_reason` |
| GET | `/review/{queue}/locate` | `ReviewLocateResponse`: where one item sits in a queue. `crop_id` required. Same filters and `sort` as the queue |
| GET | `/review/new_class_proposals/summary` | `size`, `samples`. Counts and terms behind the `new_class_proposals` tab |
| POST | `/review/new_class_proposals/resolve` | bulk-resolve every item proposing one name. `dry_run` query |
| GET | `/review/raw_label_clusters` | `size`, `samples_per_cluster`. Groups of raw VLM answers, one `raw_label_clusters` row per label |
| GET | `/review/unmatched_terms` | `size`. Most common unmatched answers |

Tabs:

| Tab | Selects |
|---|---|
| `all` | the unified queue, most uncertain first. Includes `combine_conflict` items |
| `mismatches` | the VLM's reply did not match any registry class. `reason` says why: no match, a named registry class at low confidence that was not applied, or no class answer |
| `vlm_low_conf` | a VLM-sourced label whose `vlm_confidence` is `medium` or `low` |
| `detector_disagreements` | unvalidated items whose VLM class differs from the class the detector gave them (`detector_class_name`); sorted by `vlm_confidence` from least to most confident (no recorded confidence first), then detector `confidence` high to low |
| `outliers` | far from the cluster centroid |
| `uncertainty` | high probe entropy |
| `model_disagreements` | validated items where the probe disagrees with the human label |
| `regions` | items with an accepted but unvalidated box, plus verifier-rejected items (see `region_status`) |
| `primary_low_conf`, `classifier_blind_spots` | low-confidence and blind-spot items of the primary subject. `max_rank` defaults to 2 |
| `new_class_proposals` | items flagged `needs_new_class` by a human, or `class_source: vlm_new_class_pending`. Excludes items whose last VLM attempt had no answer and items that already have a class |
| `imported` | validated labels a dataset import wrote (`import_id`, `dataset_split`) |

Common filters: `include_test`, `max_rank`, `min_blur_ratio`,
`min_mistakenness`, `hide_near_duplicates`, `class_name` and
`exclude_class_name` (repeatable), `source`, `conf_min`, `conf_max`, `min_area`, `max_area`,
`origin`, `embedding_state`, `review_status` (`400` if `conf_min` is above `conf_max`),
`detector_class_name` (repeatable), `detector_conf_min`, `detector_conf_max` and `review_tab`
(see the shared filter below),
`combine_conflict`, `on_negative_frame`, `sort`, `page`, `page_size` (max
200). Tab-only filters: `text` and `region_status` on `regions`; `import_id`
and `dataset_split` on `imported`.

`region_status` on the `regions` tab:

| Value | Items served |
|---|---|
| `all` (default) | an accepted but unvalidated box, plus `verify_rejected` items with at least one rejected box |
| `detected` | an accepted box only |
| `verify_rejected` | items with only rejected boxes |
| `has_rejected_box` | any rejected box, whatever the item status (`region_rejected_count >= 1`) |

`false_positive` and `no_region_visible` items never appear in the default
mode. Any other value is `400`. A rejected candidate's `reason` names the
rejection (`needs human review: ...` for `needs_human` reasons, `rejected:
...` otherwise).

Sort. An explicit `sort` is honored even when its field has no coverage.
When omitted or `default`, the tab's own default applies (a deployment `sort`
default from `PUT /settings` applies only to a tab without one). If that
default orders by a field no item has, the queue falls back to the tab's next
covered sort, ending at `recent`. `sort_applied` names the sort that ran and
`sort_fallback_reason` says why the default was skipped. `PUT /settings`
refuses a `sort` default whose field has no coverage. A zero-result page
carries `empty_reason`, worded from live index state.

`GET /review/{tab}/locate` returns `{crop_id, in_queue, index, total,
cursor_before, cursor_after, reason, sort_applied, sort_fallback_reason}`. `index` is
0-based. `cursor_before` starts a page at the crop and `cursor_after` resumes right
after it. Outside the queue `index` and the cursors are `null` and `reason`
is `not_found` or `filtered_out`. It counts items sorting before the crop,
so it works at any queue depth. Use it for deep links.

`GET /review/new_class_proposals/summary` returns `{total_pending,
without_term, top_terms, flagged_terms, term_rules}`. The summary, the queue
and the resolve route share one selection, so counts agree. Each term is
`{label, count, sample_crop_ids, flag, class_id}`. `flag` is:

| `flag` | Rule | Action |
|---|---|---|
| `null` | worth creating | create a class |
| `existing_class` | the normalized name is an active class (`class_id` set) | resolve with `class_id` |
| `generic_parent` | the whole name is in the project's `generic_terms` feature, or is a registry group name | assign a specific class |
| `non_object` | the name or one of its `_` tokens matches the project's `non_object_terms` feature (supports `prefix_*` and `*_suffix`) | discard or exclude |

Both term lists are empty by default. `term_rules` serves the active rules.

A bulk write is one operation of claims appended in chunks of 1,000, so there is no per-item conflict
or failure list: a person's or import's validated class, a test-holdout item and an item that no longer
exists are skipped and counted (`skipped`, `not_found`), and the rest are written. A job that reports
counts only (label operations, the assist loop) fails when a chunk cannot be written.

`POST /review/new_class_proposals/resolve` takes `{label, class_id | create:
{class_name, group, notes}, label_source}`. Exactly one of `class_id` and
`create` (`422` otherwise). An unknown `class_id` is `400`; a duplicate
`create.class_name` is `409` with no item writes. It matches every pending
item proposing `label` (never a validated, review-dismissed, excluded or
test-holdout item), writes them as one operation of claims (an item that became
validated, excluded or held out meanwhile is in `skipped`). Response: `{class_id, class_name,
created, label, matched, matched_ids, updated, updated_ids, skipped}`. `dry_run=true` reports the match
without writing or creating anything. The step-back undo,
`POST /crops/label/undo_batch` on `updated_ids`, withdraws each item's resolve claims. A resolve over more pending
items than its safety cap is `422`.

## Classes

A class has an integer id and a name inside one project. Names are unique
among active classes of a project. See [Class identity](#class-identity).

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/classes` | | `ClassListResponse`: `classes[]`, `thresholds`, `reserved_hotkeys` | `503` |
| POST | `/classes` | `ClassCreateRequest`: `name`, `group`, `notes`, `hotkey_letter` | `201` registry entry | `422` bad name, `409` name or hotkey taken, `400`/`422` hotkey rules |
| GET | `/classes/{class_id}` | | `ClassEntry` | `404` |
| PUT | `/classes/{class_id}` | `ClassUpdateRequest`: `name`, `group`, `hotkey_letter` | registry entry | `404`, `409`, `422` |
| POST | `/classes/merge` | `{source_id, target_id}`, query `dry_run` | `202` the `class_merge` job (poll `GET /jobs/{job_id}`); `dry_run` answers `200` with the report | `400`, `409` |
| POST | `/classes/{class_id}/deprecate` | | registry entry | `404`, `409 class_still_referenced` |
| POST | `/classes/{class_id}/restore` | | registry entry | `404`, `409`, `409 class_merged` |
| GET | `/class_sources` | | `{class_sources[]}` | |

- `ClassEntry`: `class_id`, `class_name`, `group`, `sample_count`,
  `validated_count`, `cluster_size`, `deprecated`, `merged_into`,
  `hotkey_letter`, `adequacy`, `kind` (`item` or `region`), `trainable`,
  `trainable_gap`, `added_at`. A class named like the active profile's
  `region_class_name` has `kind: region`. The active region profile's class
  is seeded into the registry at project creation and API start, and it never
  labels a whole item.
- Names match `^[a-z0-9_]+$` on create and rename (`422`).
- Hotkeys, on create and update: one character (`400`), not reserved
  (`422 hotkey_reserved`), not bound to another active class (`409
  hotkey_taken`). `""` on update clears. `reserved_hotkeys` are the single
  keys bound in contexts where class hotkeys are live in the project's
  effective keymap. A create that fails a hotkey rule writes nothing.
- Merge writes `merged_into` on the source class, then a `class_merge` job
  re-folds the items of the source in chunks of 1,000 through the record. It
  adds no claim, so `class_source`, `label_source` and `class_validated` of
  an item stay what its claims say. The counts of the dry run and of the
  deprecate guard come from the summary tables. `dry_run=true` returns
  `{dry_run, source_id, target_id, would_relabel, validations_carried_over,
  holdout_blocking, blocked}` and writes nothing. `blocked` means the real
  merge would be `409` because of frozen test-holdout items. A self-merge or
  an unknown id is `400`. A merged class cannot be restored
  (`409 class_merged`); relabel manually.
- Deprecate retires a class that has no items and no confirmed labels. While
  items reference it, it is `409 class_still_referenced` with
  `item_count` and `confirmed_label_count`. It is idempotent and clears the
  hotkey.
- Restore is `409` if an active class already holds the name.

## Clusters

A cluster is a member of a **partition**: a versioned, immutable result of one clustering run
over one target (`item`, `region_box`, `face`, `image`) and level (`class`, `identity`, `scene`).
One partition per target and level is *serving*; the cluster fields of an item or box are its
placement in the serving partition. A cluster has a stable `cluster_uid` that a later run keeps
when its members mostly stay together; an integer cluster id, `cluster_kind` and sub-cluster ids
no longer exist.

| Method | Path | Notes |
|---|---|---|
| GET | `/clusters/{cluster_uid}` | the served card of one cluster (the item shape of `/clusters` with its `representatives`; query `per_cluster`); `404 cluster_not_found` when the serving partition has no such cluster or none of its members is workable; `409 partition_filling` while the serving partition's summaries are being written |
| GET | `/clusters` | cluster cards, typed (`ClusterListResponse`). Query: `per_cluster`, `max_clusters`, `max_rank`, `min_blur_ratio`, `class_source`, `offset`, `limit`, and the server-side order and filters `sort`, `dominant_class` (repeatable), `detector_class`, `min_size`, `max_size`, `validation_state`, `flag` (repeatable) and `needs_review`, plus the shared item filter |
| GET | `/clusters/{cluster_uid}/facets` | counts of one cluster's members for filter chips, typed `ClusterFacets`: `detector_classes` (top 20), `class_sources`, `validation`, `review_tabs`, `detector_confidence` (ten bins of 0.1, the last open-ended) and `detector_confidence_missing`; a review tab the store cannot count yet has no entry in `review_tabs` |
| GET | `/clusters/representatives` | `per_cluster`, `max_clusters` (max 1000), `class_id`, `cursor` (the previous page's `next_cursor`; `400 cursor_invalid` for one this route did not serve); the clusters of the serving partition by live size, largest first, empty while the partition is being filled |
| POST | `/clusters/runs` | `ClusterRunRequest` (`target`, optional `level`); `202` `{job_id}`. Writes a new partition with the active `cluster_profile`; the serving partition keeps serving |
| PUT | `/clusters/activation` | `ClusterActivationRequest` (`target`, `partition_id`, optional `level`, `expected_serving_partition_id`, `expected_revision`); `202` `{job_id, pending_partition_id, revision}`. `409 partition_conflict` when the caller did not see the current serving partition |
| GET | `/clusters/partitions` | `ClusterPartitionList`; query `target`, `limit`. Method, backend, counts, metrics and stage durations of each run; `serving` and, for the serving partition, `serving_revision`: the `expected_revision` the next activation sends (a first activation sends none) |
| GET | `/clusters/partitions/{partition_id}` | one partition with its calibration and lineage |

Cards. `ClusterCard` has `cluster_uid`, `display_no` (a short number for the screen), `size`,
`labelled_count`, `labelled_share`, `validated_count`, `dominant_class_name`, `dominant_count`,
`display_name` and `display_name_kind` (`class`, `detector` or `none`: the dominant class, else the
detector's most common class, as an item's `display_name` is chosen), `near_dup_group_count` (the near-duplicate groups its
members belong to), `label_agreement`, `is_unlabeled`, the quality fields below, `representatives` and `updated_at`.
`label_agreement` is the top class's share of the labelled members (`null` with none labelled).
Frozen test-holdout and excluded items are never counted in any card number.

Quality fields, all from the one aggregation: `detector_top_class` (the detector's most common
class among the members), `detector_top_share` (that class as a share of the members that have a
detector class), `detector_conf_mean`, `validation_state` (`none`, `partial` or `complete`),
`review_counts` (members each of `all`, `detector_disagreements`, `outliers`, `vlm_low_conf` and
`mismatches` would show, built from the same clauses as `GET /review/{tab}`),
`needs_review_count` (the live objects no person confirmed yet, not validated; an import-validated label counts as confirmed; never null. A tab that is not counted is left out of `review_counts`, never served as 0) and `flags`. The
response serves `flag_vocabulary`
(`id`, `label`, `description`).

`sort` is one of `needs_review_desc`, `size_desc` (default), `size_asc`, `label_agreement_asc`,
`detector_conf_asc`, `unvalidated_desc`, `updated_desc`, `dominant_class`; the response serves the
applied `sort` and `sort_options` (`id`, `label`). A card with no value for the sort key comes after
every card that has one, and ties break on `cluster_uid`. The filters apply to the aggregated
cards; `total` counts the cards left. `truncated` is true when the aggregation returned
`max_clusters` buckets, so the list may be incomplete: raise `max_clusters` or narrow the filters.

The shared item filter (every route that takes it, such as `GET /crops`, `GET /review/{tab}` and
`GET /clusters`) also takes the detector's view of an item: `detector_class_name` (repeatable,
matched by name like `class_name`), `detector_conf_min` (inclusive) and `detector_conf_max`
(exclusive, so adjacent bands never overlap), and `review_tab`, which keeps only the items that review
tab would show (any tab id except `regions`; the clauses are the ones `GET /review/{tab}` runs, with
the test holdout hidden). `GET /crops` `sort` accepts `detector_confidence`. On `GET /clusters` these
narrow the members every card counts, whereas `detector_class` (without `_name`) keeps the cards whose
detector top class matches.

Representatives are paged. Every card is returned with `size` and the rest, but `representatives`
is filled only for cards in the `[offset, offset + limit)` window of the served list (after the
filters and the `sort`) (`limit` default 50, max 500). Other cards carry `representatives: []`.
`per_cluster=0` skips representatives. `GET /clusters/representatives` pages the same way by
`offset` and `max_clusters`.

## Jobs

Work that outlives a request is a job row run by a Celery worker. The routes that start one answer
`202` with a job id (and where a record is also created, its id: `op_id`, `run_id`, `import_id`). A
start that finds the same kind already active for its scope answers `409 job_busy` naming the active
job; the `Idempotency-Key` header makes a repeated start return the first job (`422
idempotency_key_reused` when the same key is sent with different parameters; a repeated project
create whose project was deleted since answers `409 idempotency_key_spent`).

Every route that starts a job takes the `Idempotency-Key` header (8 to 190 characters), and
`tests/jobs/test_job_start_routes_idempotent.py` fails for one that does not. A route that starts
one job binds the key to its first job (`JobStartKey`, `src/core/job_start_key.py`); the re-embed,
which starts several, builds its own keys from it. The kinds without a one-active-per-scope rule
(edits of a chosen set of photos, an interactive question) are listed in that test with a reason; a
training run is exclusive per model (family, size, profile), a bake-off and a VLM label batch per
project.

| Method | Path | Notes |
|---|---|---|
| GET | `/jobs` | a project's jobs, newest first. Query `kind`, `status`, `cursor`, `limit`. Keyset pages |
| GET | `/jobs/{job_id}` | one job: `status` (`queued`, `running`, `paused`, `cancelling`, `completed`, `completed_with_errors`, `failed`, `cancelled`, `interrupted`), `progress`, `result`, `error`. `404 job_not_found` for another project's job |
| GET | `/curation/jobs/{job_id}` | a deployment job by id (project create runs before the project is usable) |
| GET | `/pause` | the project pause flag; `POST /pause` and `POST /resume` write it |

Routes that answer `202` on this branch: project create, delete and combine; `PUT /crops/batch_label`,
`POST /crops/move`, `POST /label_ops/{op_id}/undo`; `POST /crops/region/undo_batch` and
`POST /review/new_class_proposals/resolve` above `OP_BATCH_SYNC_MAX` matching items (default 500; at
or below it they answer `200`); `POST /datasets/uploads`, `POST /datasets/imports` and its resume;
`POST /ingest/bulk` and the source run and events routes; `POST /assist/runs` (when not a dry run);
`POST /pipeline/auto_label/start`; `POST /scores/compute`, `POST /probe/run`,
`POST /viz/projection/rebuild`, `POST /regions/fp_centroids/build`; `POST /vlm/label_batch`; `POST /train/promote/{job_id}`; cluster runs and activation;
embedding space create, build and retire; `POST /near_duplicates/runs`; `POST /source_backfill/runs`.

## Embedding spaces

| Method | Path | Notes |
|---|---|---|
| GET | `/curation/embedding/models` | the encoder versions the deployment can serve |
| GET | `/embedding/spaces` | the project's spaces (`target` filter): `space_key`, target, dimension, role (`primary`, `optional`, `candidate`), status, the model version, `vector_field` |
| POST | `/embedding/spaces` | `EmbeddingSpaceRegisterRequest` (`model_key`, `model_version`, `target`, optional `dim`); `202` with `space_key`, `bytes_estimate`, `job_id`, `run_id`. `409 embedding_space_exists`, `409 embedding_model_unavailable`, `409 embedding_capacity_unknown`, `503 embedding_model_loading` (the frame engine is still loading the model; `Retry-After`) |
| POST | `/embedding/spaces/{space_key}/build` | fill the space (`202`, a reindex run) |
| POST | `/embedding/spaces/{space_key}/promote` | make it the primary of its target (one fenced transaction; the old primary becomes optional; starts a cluster run and a near-duplicate score on the new primary). `409 embedding_space_not_ready`. It takes no body |
| POST | `/embedding/spaces/{space_key}/retire` | `202`; removes the space and its field |
| GET | `/embedding/reindex-runs/{run_id}` | the run's progress |
| POST | `/embedding/reindex-runs/{run_id}/cancel` | abandon the build; `404 embedding_run_not_found` |

The search routes take `space` and `fuse`, and echo the `space` they ranked in; an item reports
`embedding_states` per space.

## Near-duplicates

| Method | Path | Notes |
|---|---|---|
| GET | `/near_duplicates/status` | `NearDupStatus`: per level (`image`, `item`) the current run, whether the groups are stale and why (`pending`, `rebuild_required`, `no_run`), and the active profile |
| POST | `/near_duplicates/runs` | `NearDupRunRequest` (`level`, `mode` `full` or `incremental`); `202` `{job_id, kind}`; 409 `job_busy`, or `no_image_run` for an item run with no current image run |
| GET | `/near_duplicates/runs` | runs, newest first; query `level`, `limit` |
| GET | `/near_duplicates/runs/{run_id}` | one run: space, algorithm version, profile revision, parameters, members scored, group counts |
| GET | `/near_duplicates/groups` | groups, each with `representative_thumbnail_url`; query `level`, `purpose` (`dedup` or `leak`), `min_size`, `has_holdout`, `cursor`, `limit`; an empty first page carries `empty_reason` (the cut and the number scored) |
| GET | `/near_duplicates/groups/{group_id}` | one group; each member carries `thumbnail_url`, `image_id`, `crop_id`, `class_name`, `in_holdout`, `decision` (the pin to the representative: `{id, kind}`), `similarity` (`{band, words, percent}` against the cut the run grouped at; null for the representative) and, at the image level, `photo` (file name and format, resolution, size, capture time, edited marker; null for an item) |
| GET | `/near_duplicates/decisions` | the pinned pairs, newest first; query `level`, `member_id`, `cursor`, `limit`; each with both members' thumbnail URLs |
| POST | `/near_duplicates/decisions` | `same` or `different` for a pair; `201` |
| DELETE | `/near_duplicates/decisions/{decision_id}` | `204` |

On a library project the groups and decisions leave out its trashed and hidden photos: a group counts and lists
only its shown members (a hidden representative gives way to the shown member closest to it), a group left
with fewer than two shown members is not listed (its detail is `404 group_not_found`), and a pin on a hidden
photo is not listed. A groups page reads on past the groups this leaves empty until it holds `limit` groups or the run ends, at most five extra reads; after those it returns what it has (possibly none) with the `next_cursor` that goes on. The run and
status counts are of the stored run.

`409 near_dup_stale` (with `detail.code`) answers a freeze or an export when a holdout is already
frozen and the groups are stale; before the first freeze an export is never refused, and the first
freeze needs a current item-level run. The freeze response counts `moved_by_near_dup`. Both exports
take `collapse_near_duplicates` (keep one representative per group).

## Profiles

Revisioned documents like the prompt packs, each with list, `active`, get, put (create or new
revision), delete and `activate`: `/curation/serving_profiles` (deployment-wide),
`/cluster_profiles`, `/near_dup_profiles` and `/assist_loop_presets` (per project). The ingest and
open-vocabulary profiles add `clone`, `revisions`, `revisions/{revision}` and `active/rollback`.

## VLM labeling and the auto-label pipeline

| Method | Path | Body or query | Response |
|---|---|---|---|
| POST | `/vlm/label_batch` | `{crop_ids}` (at most 64), `vlm`, `acknowledge_external` | `202 {job_id, status}`; the label results (`predicted`, `updated`, `new_class_proposals`) are the job's `result` at `GET /jobs/{job_id}` |
| POST | `/pipeline/auto_label` | query parameters | runs the pipeline in the request and returns each stage's counts. Idempotent |
| POST | `/pipeline/auto_label/start` | query parameters | starts a background job and returns at once; poll the status routes. One job at a time (`409` otherwise) |
| GET | `/pipeline/auto_label/status` | | the current job |
| GET | `/pipeline/auto_label/status/{job_id}` | | a job by id; `404` for an unknown id |
| POST | `/pipeline/auto_label/cancel` | | |
| GET | `/pipeline/events` | | SSE stream for a dashboard: `snapshot` on connect, then `state` on job changes and `stats` every 15 s |

- The VLM labeling routes honor the lock rule: an item whose class is locked
  is never overwritten. A project with no classes is `409 no_classes`. A call
  over 64 ids is `400`.
- A crop the VLM gave no usable verdict for is omitted from a batch
  response, or left untouched by a single-crop call. It is never written as a
  reject.
- `/pipeline/auto_label` and `/start` take: `vlm_batch_size`,
  `vlm_concurrency`, `max_vlm_crops`, `classifier_confidence_skip_vlm`,
  `run_vlm`,
  `class_id`, `cluster_uid`, `prompt_pack` (`<name>` or `<name>@<revision>`),
  `vlm`, `acknowledge_external` and `vlm_attributes` (with `run_vlm`, store the pack's item
  attributes in each item's `assist` slot through the combined `assist` call; `422
  pack_declares_no_attributes` when the pack cannot serve it). A `detection_profile` parameter is `422`:
  no stage runs region detection. Region detection runs in the detection
  worker on the active profile.
- Job state: `job_id`, `status` (`queued`, `running`, `completed`, `failed`,
  `cancelled`, `interrupted`), `stage`, `processed`, `total`, `started_at`,
  `finished_at`, `error`, `result`, `args`, backend and VRAM telemetry,
  `stage_durations`, `eta_seconds`, `elapsed_seconds`. The newest 50 jobs are
  kept. A start while a job runs is `409`.
- `?cluster_uid=` on `/pipeline/auto_label[/start]` scopes the whole job to one
  cluster: it runs only the VLM stage over every member whose class is not locked
  (not validated, not held out, not excluded) and applies no
  cap. A sampled or per-selection run is an assist run.

## Assist runs

One request shape sends a scope to the VLM: a crop, a selection of crops, a
cluster or an item filter. The run writes the VLM's suggestions
and never a label: a class goes through the same guarded writer as the
auto-label VLM stage (a human- or import-locked, validated or holdout item keeps
its class), and the answers, including a locked item's, are kept in the item's
`assist` object.

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/assist/runs` | `AssistRunRequest` | `202 AssistRunState`; `dry_run` (the default) plans and writes nothing |
| GET | `/assist/runs` | `cluster_uid`, `limit` (1 to 100, default 20) | `{runs: AssistRunState[]}`, newest first: the runs whose target or context names that cluster; all runs without `cluster_uid` |
| GET | `/assist/runs/{run_id}` | | `AssistRunState`; `404 not_found` for an unknown id |
| POST | `/assist/runs/{run_id}/cancel` | | `AssistRunState`; the run stops after its current chunk |
| POST | `/assist/runs/{run_id}/apply` | `AssistApplyRequest` | `AssistApplyResponse` |

`AssistRunRequest` (unknown keys are `422`):

| Field | Meaning |
|---|---|
| `target` | exactly one kind. `{kind: "crops", crop_ids: [1..5000], context?: {cluster_uid}}` is a single crop (one id) or a user selection. `{kind: "boxes", boxes: [{crop_id, box_id}, 1..1000]}` is chosen boxes (a single box is one pair); it takes `verify` and `attributes` only. `{kind: "cluster", cluster_uid}` is a cluster of the serving partition. `{kind: "filter", filter}` is a non-empty item filter |
| `sample` | what the VLM sees. `mode`: `all` (every visible member; a `crops` target must use it) or `representative` (a seeded sample). `size` (1 to 256) overrides the default of `max(8, min(64, ceil(2*sqrt(n))))`; `seed` (default 0) |
| `actions` | a non-empty subset of `classify`, `attributes` and `verify`. With `classify` and `attributes`, and a pack that declares item attributes, one `assist` call answers both. `attributes` on a `boxes` target reports the pack's `box` attributes for each box close-up. `verify` (crops and boxes targets) has the VLM judge each stored box that is still open to a machine verdict (`proposed` or `accepted`, never a human- or import-owned box) and writes the verdict onto the box; a box the VLM gave no usable answer for is left for a retry. Order inside a run: `verify`, then `classify` / `attributes` |
| `vlm`, `prompt_pack`, `acknowledge_external` | the endpoint and pack for this run only (`name` or `name@revision`); omitted, the project's active endpoint and effective default pack. The run pins both |
| `min_agreement` | 0.5 to 1.0, default 0.6 |
| `dry_run` | default `true` |

`segment` (present exactly when `actions` has `segment`) is `{verify: "vlm" | "none"}`: how the
region worker verifies the boxes the re-segmentation makes (`vlm`: the project's active VLM,
so the run's endpoint must be that one, else `409 verify_endpoint_mismatch`; `none`: accepted
without a VLM). With the `verify` action `segment.verify` must be `none` and the run then judges
the new boxes with its own endpoint (a `crops` target). `segment` takes a `crops`, `cluster` or
`filter` target and re-queues the resolved items for the region worker (a human-validated
region set is skipped). Refusals: `409 region_profile_required`, `409 no_segmenter_leg` (the
active profile has no `segmenter_text_prompt`), `409 region_stage_paused`.

`AssistRunState`: `run_id` (null on a dry run), `status` (`dry_run`, `queued`,
`running`, `waiting_region`, `completed`, `completed_with_errors`, `failed`, `cancelled`,
`interrupted`), `created_at`, `finished_at`, `error`, `request` (as normalised),
`resolved`, `progress` (`processed`, `total`) and `result`. `resolved` has
`scope_count` (members after the visibility rules), `scope_digest` (`sha256:`
over the sorted ids), `sampled`, `sample_seed`, `strata` (`key`, `size`,
`sampled`; empty when not stratified), `skipped` (`holdout`, `excluded`,
`not_found`, `box_not_found` and `box_locked` for a `boxes` target, and `class_locked`: sampled members that are sent anyway and whose
class is never written), `vlm` (`name`, `revision`, `model`), `prompt_pack`
(`name`, `revision`) and `estimated_vlm_calls`. `result` has `classify`
(`predicted`, `updated`, `failed`, `unreadable`, `locked_suggest_only`) and
`attributes` (`items_written`, `invalid_values`), `segment` (`queued`, `done`, `pending`, `failed`), `verify` (`boxes` judged, `accepted`,
`rejected`, `locked_skipped`) for the actions that ran, and the `proposal`.

**Proposal and scope check.** `result.proposal` reads the sampled answers as a
label for the scope: `class_name` (the top class, or null), `in_registry` (checked
against the registry on every read), `agreement` (top votes over `answered`),
`answered`, `min_agreement`, `passes_gate`, `distribution` (`class_name`, `votes`),
`new_class_proposals` (`name`, `votes`: the slugs the VLM proposed when nothing fit,
counted by name and not votes for a class) and `attribute_summary` (per key the top
10 values with counts). The gate passes with at least 3 answers and `agreement >=
min_agreement`; a locked item's answer counts as a vote, its class is never written.
A run with a cluster target, or a `crops` target with a `context`, keeps the members
of that cluster, and every read carries `scope_now`: `count` (members now),
`overlap`, `jaccard` and `changed`. The assist layer reads only the stored
`cluster_uid` and the member ids, so activating a new partition shows as a changed
scope and never as a silently different proposal.

`POST /assist/runs/{run_id}/apply` (`AssistApplyRequest`: `class_name`,
`label_source: "human"`, `allow_changed_scope` default `false`, `dry_run` default
`true`) is the only path from a proposal to labels. It labels the scope's **current**
members as a person would (validated, trainable): one recorded label operation of
`class_set` claims, the writer behind `PUT /crops/batch_label`, so the label wins over every
opinion and the operation can be undone by id. It leaves alone every member whose class a person or
a validated import set and the holdout ones. The response has `selected` (members the
class may be applied to), `skipped_locked`, `updated`, `updated_ids` and `scope_now`. Refusals:
`409 scope_changed` (under 90% of the scope is what the run saw; `allow_changed_scope` overrides), `409 class_not_in_registry` (`class_name` is matched by
name; create the class first), `409 run_has_no_scope` (a bare selection or a filter run).

- The frozen test holdout and human-ignored items are never sent. A scope
  larger than 5000 items with `sample.mode: "all"` is `422 assist_too_large`
  (sample it, narrow it, or use the auto-label job).
- Refusals: `409 vlm_not_configured` (the project's VLM is off and `vlm` names
  none), `409 assist_busy` (one run per project; `run_id` names the live one),
  `404 not_found` (a cluster with no items), `422 invalid_request` (a `crops`
  or `boxes` target with a representative sample, `classify` on a `boxes` target, `verify`
  on a cluster or filter target, an empty filter, a repeated action),
  `422 pack_declares_no_attributes`, `422 no_class_names` (classify with no item
  classes in the registry), `422 unknown_vlm`.
- The item's `assist` object (see the item wire): `run_id`, `run_created_at`,
  `vlm_endpoint`, `vlm_model`, `prompt_pack`, `prompt_pack_revision`,
  `class_name`, `class_confidence`, `attributes[]` (`key`, `value`,
  `confidence`) and `boxes[]` (`box_id`, `attributes[]`: the box attributes, never part of the box itself; a
  box id the item no longer has is not served). One slot per item; the newest run wins, and an
  older run never replaces a newer slot. A restart ends a live run as
  `interrupted`; run it again.

## Auto-label loops

A loop labels whole clusters from a small VLM sample: for each cluster it draws a seeded
sample of the members the lock rule leaves free, asks the VLM, and when the answers show the
cluster is homogeneous (a one-sided exact bound, not "3 of 3 agree") it writes the top class
to the cluster's other free members. A cluster that fails is split by embedding and each
part is tried again, down to `max_depth`; what is still unlabeled is left for review with its
vote distribution. Its record is in PostgreSQL and it runs as a job in the `curation-assist-loop-worker` service in time slices, survives API
restarts, and is pausable, resumable and reversible. Propagated labels are a **machine** kind
(`class_source: "assist_propagated"`, not validated): they are not locked against later
fixes and stay out of the training export until reviewed. The loop never overwrites a
human-, import-validated, validated, excluded or holdout item (the lock rule), and never
writes a cluster field.

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/assist/loops` | `AssistLoopRequest` | `AssistLoopState`; `dry_run` (the default) sizes the loop and writes nothing |
| GET | `/assist/loops` | `active` (bool, default false), `limit` (1 to 100, default 20) | `{loops: AssistLoopState[]}`, newest first; `active=true` keeps `queued` and `running` |
| GET | `/assist/loops/{loop_id}` | | `AssistLoopState`; `404 not_found` for an unknown id |
| GET | `/assist/loops/{loop_id}/nodes` | `level`, `decision`, `cursor`, `limit` (1 to 500, default 100) | `{nodes: LoopNode[], next_cursor}` by level then path |
| GET | `/assist/loops/{loop_id}/nodes/{node_path}/members` | `cursor`, `limit` (1 to 5000, default 500) | `{crop_ids, next_cursor}` in id order |
| POST | `/assist/loops/{loop_id}/pause` | | `AssistLoopState`; the loop yields at the next slice boundary (`pausing`, then `paused`) |
| PATCH | `/assist/loops/{loop_id}/budget` | `AssistLoopBudgetEdit` (`limits[]`) | `AssistLoopState`; raises or lowers live budget limits |
| POST | `/assist/loops/{loop_id}/cancel` | | `AssistLoopState`; the loop stops after the requests in flight, what it wrote stays |
| POST | `/assist/loops/{loop_id}/resume` | | `AssistLoopState` (`queued`); for an `interrupted`, `paused` or `cancelled` loop, or a `failed` one with `stop_reason` `vlm_failed` |
| POST | `/assist/loops/{loop_id}/rollback` | `{node_paths: string[] \| null, dry_run: true}` | `{dry_run, matched, restored, kept_changed}` |

`AssistLoopRequest` (unknown keys are `422`; the defaults are the ones shown):

```json
{
  "scope": {"cluster_uids": null, "min_root_size": 40},
  "vlm": null, "prompt_pack": null, "acknowledge_external": false,
  "seed": 0,
  "gate": {"theta": 0.9, "alpha": 0.05, "max_dissent": 1},
  "recursion": {"max_depth": 3, "branching": 4, "min_node_size": 40},
  "budget": {"max_vlm_crops": 30000, "max_vlm_requests": null, "max_wall_s": null},
  "audit": {"vlm": null, "acknowledge_external": false, "rate": 0.01, "min_per_batch": 30,
            "max_crops": 500, "floor": 0.85, "on_fail": "pause"},
  "vlm_concurrency": 16, "node_concurrency": 8,
  "dry_run": true
}
```

- `scope.cluster_uids` null means every cluster of the serving item partition; named uids are used. Clusters under `min_root_size` members are left alone.
- `gate.theta` (0.7 to 0.99) is the homogeneity to show, `alpha` (0.001 to 0.1) the chance of
  passing a cluster below it, `max_dissent` (0 to 3) the sampled answers allowed to disagree.
  A cluster of 300 free members needs 32 clean answers at the defaults (49 with one dissent);
  3 answers of 3 agreeing would only show homogeneity above 0.37.
- `recursion`: `max_depth` 0 to 6, `branching` 2 to 8, `min_node_size` at least 2: a failing
  node smaller than that is left for review.
- `budget.max_vlm_crops` has no default and a start without a `budget` is
  `422 invalid_request`. `max_vlm_requests` null means crops over images per call plus the
  concurrency; `max_wall_s` null means 6 hours. The loop reserves each request in its log
  before sending it and never goes past a cap; a crash can waste requests in flight, never
  exceed a cap.
- `audit.vlm` null means **no second opinion** (stated in the record). With a model named, a
  seeded `rate` share of what the loop propagated (at least `min_per_batch` per batch, at most
  `max_crops` in all, in a pool apart from `budget`) is re-judged by it. The audit writes
  nothing. Once at least 30 answers are in and the one-sided 95% Wilson lower bound on
  agreement is under `floor`, the loop pauses (`pause_reason: "audit"`); `on_fail:
  "rollback"` also restores the failing batch. An external audit endpoint needs the same
  consent as any run (the deployment policy, the endpoint's `allow_external`, and
  `audit.acknowledge_external`): `422 vlm_external_not_acknowledged` otherwise.

`AssistLoopState`: `loop_id` (null on a dry run), `status` (`dry_run`, `queued`, `running`,
`paused`, `completed`, `cancelled`, `failed`, `interrupted`: a loop whose worker died reads
`interrupted` until resumed), `stop_reason` (`done`, `budget_crops`, `budget_requests`,
`budget_time` on `completed`; `vlm_failed` on `failed`, see below), `pause_reason` (`user`, `audit`), `created_at`, `started_at`, `finished_at`,
`updated_at`, `error`, `request` (as normalised), `pinned`, `plan`, `partition`, `budget`,
`levels`, `totals` and `audit`.

- `pinned`: `vlm`, `prompt_pack` and `audit_vlm` (`{name, revision, model}`, `{name,
  revision}`; `audit_vlm` null when the audit is off). The worker resolves exactly these.
- `plan`: `roots`, `eligible_items`, `required_sample_table` (`n_members` and
  `required_by_dissent`, the answers the gate needs at 0, 1, ... allowed dissent, for each
  distinct cluster size, largest first, 25 rows at most), `estimated_vlm_crops_root_level`
  and `estimated_vlm_requests_root_level` (every cluster passing with no dissent; splits cost
  more) and `fits_budget` (null without a `budget`).
- `partition` (once the worker pinned it): `kind` (`cluster_field`), `digest`, `snapshot_at`,
  `roots`, `eligible_items`. The loop works on the member ids it snapshotted then; items
  ingested later are outside it.
- `budget`: `vlm` and `audit` pools (`max_crops`, `max_requests`, `crops_spent`,
  `crops_reserved`, `requests_spent`, `requests_reserved`) and `wall_s`.
- `levels`: per level `nodes`, `passed`, `split`, `review_leaf`, `review_small`, `stale`,
  `unvisited`, `items_propagated`, `items_direct` (sampled items the VLM labeled) and
  `crops_spent`. `totals`: `items_propagated`, `items_direct`, `clusters_left_for_review`,
  `items_left_for_review` and `skipped` (`dissent`, `drifted`, `locked`, `outranked`,
  `holdout`, `excluded`). `outranked` counts members the propagation left alone because its
  label would not show on them: the item's own VLM answer, an import suggestion or an
  open-vocabulary target ranks above a propagated label, or a person's clear hid the loop's
  labels. `items_propagated` counts only the items that show the propagated class.
- `audit`: `status` (`off`, `pending`, `ok`, `fail`, `budget_exhausted`), `sampled`, `agreed`,
  `agreement`, `lower_bound`, `crops_spent`.

`LoopNode`: `path` (`r<display number of the cluster>`, then `.<index>` per level), `level`, `parent`, `n`
(free members at the snapshot), `sampled`, `answered`, `decision` (`pass`, `split`,
`review_leaf`, `review_small`, `stale`, `unvisited`; null while open), `reason`, `reason_message` (a sentence for `reason`; null when it has none), `class_name`
(the top voted class), `agree`, `bound` (the exact lower bound on homogeneity),
`distribution` (`class_name`, `votes`), `new_class_proposals` (`name`, `votes`) and
`items_propagated`. The nodes with `review_leaf`, `review_small`, `stale` or `unvisited` are
the ones left for a person; the members route lists their crop ids, every member including
those the lock rule kept out of the loop.

`POST .../rollback` restores the items the loop propagated to the class state before it wrote
them (only the nodes in `node_paths` when given). An item is restored only while it is still
exactly as the loop left it: a later write by anyone, or a lock, validation, exclusion or
holdout freeze, keeps it and counts it in `kept_changed`. The check runs again inside the write
(OCC), so a person racing the rollback wins. Items the VLM answered directly keep their answer.
A second rollback finds nothing. `409 assist_loop_running` while the loop is live.

Refusals of `POST /assist/loops`: `409 assist_loop_busy` (one loop per project; `loop_id` names
the live one), `409 vlm_not_configured`, `409 clustering_running` (a clustering run or fill is live),
`422 invalid_request`, `422 no_class_names`, `422 no_roots` (no cluster is big enough),
`422 unknown_vlm` and the external-endpoint refusals for the main or the audit endpoint.
`404 not_found` for an unknown loop or node; `409 assist_loop_not_resumable` for a resume of a
loop that is not stopped.

**Holds while a loop is live** (`queued` or `running`): the periodic cluster refresh starts no run
for that project. Ingest-time assignment to the serving partition continues. A `paused` loop does
not hold; if clusters moved by the time it resumes, the affected nodes turn `stale` and nothing is
written to a member that left its cluster.

## Capture, location policy and the map

### Item `capture`

The item wire has `capture`: `null` for an item with no capture time, else `taken_local`,
`taken_utc`, `offset_minutes`, `time_source`, `offset_source`, `time_precision`, `camera_make`,
`camera_model`, `lens_model`, `focal_length_mm`, `focal_length_35mm`, `orientation`, `has_location`
and `exif_status` (`ok`, `absent`, `malformed`, `unknown`). List rows carry only `taken_local` and
`taken_utc` (the rest `null`); `GET /crops/{crop_id}` fills the rest from the image. It never carries
a coordinate. `taken_local` has no zone; `taken_utc` is set only when the UTC offset is known.

### Location policy

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/location_policy` | | `LocationPolicyResponse`: `location_policy` (`drop`, `store_coarse`, `store`), `revision` |
| PUT | `/location_policy` | `{location_policy, expected_revision}` | `LocationPolicyResponse` with `purge_job_id` when the change started the purge |

`409 revision_conflict` on a stale `expected_revision`. A policy that keeps less than the old one (or
the same again) starts `source_backfill` with `{"steps": ["location_purge"]}`; if one is running the
policy is saved, the answer is `409 job_busy` and the purge starts by itself after that run ends.
`POST /source_backfill/runs` takes an optional body `{"steps": ["capture" | "location_purge" | "source_version"]}`;
omitted, all three run in that order. `source_version` records each folder file's version so a later edit in place is recognised.

### Map

| Method | Path | Response |
|---|---|---|
| GET | `/map` | `MapMeta`: `available`, `location_policy`, `n_located`, `bounds`, `tile_url`, `tile_attribution`, `max_zoom`. `available` is false under `drop` or with no stored position |
| GET | `/map/cells` | GeoJSON FeatureCollection (`application/geo+json`, RFC 7946): one `Point` per grid cell at the centroid of its images, `properties.count`, `properties.tile` (`z/x/y`); `precision`, `truncated` (more than 5000 cells matched) |

`/map/cells` takes `zoom` (0 to 22, required) and `bbox` (`west,south,east,north`; `west > east`
crosses the antimeridian) and the shared item filter with
`taken_from` / `taken_to`. `400` for a malformed `bbox`. Under `drop` nothing is served;
under `store_coarse` cells are at most precision 15 and markers are rounded to 0.01 degree.

## Ingest

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/ingest/image` | `IngestImageRequest`: `path`, `source` (`extra='forbid'`) | `IngestImageResponse` |
| POST | `/ingest/batch` | `IngestBatchRequest`: `items: [{path, source}]` (required, non-empty), `ingest_run_id` (optional tag, at most 64 characters; `extra='forbid'`) | `BatchIngestResponse` |
| POST | `/ingest/upload` | multipart: `images` (files), `image_paths` (JSON list of identifiers, optional), `source`, `run_id`, `stages` (JSON object of the stages this upload skips, each `false`, optional), `stages_by_file` (JSON object from a file's 0-based position among the `images` to `{"stages": {...}}`, the stages that file skips on top of `stages`; optional; a key that is not the position of a sent file, a value that is not an object or a key other than `stages` is `422`; more than 8 distinct effective sets is `422 too_many_stage_sets`; a `true` the run's set has off is `422 processing_invalid` `stage_not_in_choice`; the core `/ingest` routes refuse the field) | `BatchIngestResponse` |
| POST | `/ingest/path_lookup` | `{image_paths}` (at most 10,000) | `{known_paths: {path: image_id}}` |
| GET | `/ingest/config` | | limits |
| GET | `/ingest/status` | query `run_id` | `{total, by_source[], by_day[]}` |
| GET | `/ingest/region_drain` | | drain state |
| POST | `/ingest/bulk` | `BulkIngestRequest`: exactly one of `folder`, `manifest`, `s3`, `source_id`; `source`, `extensions`, `batch_size`, `concurrency`, `stages` (the stages this run skips, each `false`; not with `source_id`) (`extra='forbid'`) | `BulkIngestRun` (202) |
| GET | `/ingest/bulk` | query `page`, `page_size` | `BulkIngestList`, newest first |
| GET | `/ingest/bulk/config` | | `BulkIngestConfig` (includes `preview`: the caps and the measured figures the estimate uses) |
| POST | `/ingest/bulk/preview` | `BulkPreviewRequest`: exactly one of `folder`, `manifest`, `s3`, `source_id`; `extensions` (`extra='forbid'`) | `BulkPreview` (200): read-only; counts, bytes, extensions, size sample, estimate; `partial` with `stop_reason` when a cap or a client disconnect ended the walk |
| GET | `/ingest/bulk/{run_id}` | | `BulkIngestRun` |
| GET | `/ingest/bulk/{run_id}/failures` | query `cursor`, `limit` | `BulkIngestFailurePage` (`items`, `total`, `next_cursor`, `limit`); 400 `cursor_invalid` |
| POST | `/ingest/bulk/{run_id}/cancel` | | `BulkIngestRun` |

- `IngestImageResponse`: `status` (`success`, `duplicate`, `failed`),
  `image_id`, `image_path`, `source_identifier`, `imohash`, `n_crops`,
  `n_regions`, `error`, `error_kind`, `detector_errors` (a list of
  `{detector, model, error}` for each later detector that failed on the photo, `detector` being its index in the
  plan; the image still ingests with the boxes of the other detectors; empty when none failed),
  `refreshed` and `human_geometry_kept`.
- `refreshed: true` means the file at this path was edited in place: the photo keeps its `image_id`
  and its user state, and everything derived from the pixels is made again from the new bytes (the
  answer is `success`). `human_geometry_kept` counts the human boxes and faces a refresh left where
  they were because the new picture has another geometry (a crop or a rotation); `0` otherwise.
- Photo, face, crop and share picture routes (`/images/{image_id}/file`, `.../thumbnail`, the crop
  `thumbnail`, `preview` and `region_thumbnail`, `/library/photos/{image_id}/preview` and `.../files/{role}`,
  `/library/faces/{face_id}/thumbnail`, the phone picture routes and the share `thumbnail`, `preview` and
  `full` routes) accept an optional `c` query parameter: the photo's content cache key. Every served
  picture url carries it, so a browser or phone that holds the old picture of an edited photo fetches the
  new one. The server ignores the value, except that `GET /images/{image_id}/thumbnail` and `.../file` answer
  `Cache-Control: private, max-age=31536000, immutable` for a url that carries it (one hour without it).
  The neighbours answer serves `before_thumbnail_urls` and `after_thumbnail_urls` (parallel to `before`
  and `after`) and `before_preview_urls` and `after_preview_urls` (the same order; the viewer loads the
  next and previous photo's preview ahead of a step), and the phone `photo.v2` row serves
  `content_etag`, an opaque tag that differs when the bytes differ, so the app downloads the files again.
- `error_kind` is one of `empty`, `unservable_path`, `unsupported_type`,
  `decode_failed`, `detector_infer`, `bulk_index`, `blur_failed`, `incomplete_write`,
  `engine_unavailable`, `database_busy`, `changed_meanwhile`, `content_changed_in_place`,
  `path_held_twice`. It is present with `error` when `status` is `failed`.
  `engine_unavailable` and `database_busy` are transient like `incomplete_write`: the engine or the
  database could not take the photo now (a request after a commit group failed answers
  `database_busy` for the photos not yet stored, while the stored ones keep `success`), nothing is
  wrong with the file, and a bulk run does not count them as an attempt. `bulk_index`: a document the store refused
  or a write that failed, so the photo is not stored whole (before, a refused item still answered
  `success`). `incomplete_write` is transient: the image of these bytes is stored without some of
  its items and a writer may still be writing it; send the file again later and it is stored
  whole (a bulk run does the same on resume).
  `changed_meanwhile` is transient: a second writer touched the same folder path while this photo was
  being stored, and the retry resolves it (as a refresh when the file changed). `content_changed_in_place`
  is terminal: the bytes at a folder path changed with no sign of an edit (same mtime and size, as bit
  rot does), or the photo there is a video; nothing changes and the library health lists it.
  `path_held_twice` is terminal: more than one present photo holds the folder path, and the repair job
  fixes it.
- `status: duplicate` means the stored image of these bytes is whole: every item its images doc
  lists exists. An image stored incomplete by a failed or killed ingest is completed by the next
  ingest of the same bytes (`success`) and never answered `duplicate`.
- `BatchIngestResponse`: `status` (`success`, `partial`, `error`),
  `summary` (`successful`, `duplicates`, `failed`, `crops_indexed`,
  `detector_failures` (photos with a failed later detector), `decode_routes`) and `results[]`.
- Duplicates are detected by content hash (`imohash`) against the project's
  stored contents and within a batch; a file that shares an `imohash` with a
  stored file is compared by SHA-256, and only an equal SHA-256 is a duplicate
  (two different files with one `imohash` are two images). A byte-identical file later in the same request reports
  `duplicate` with the representative's `image_id`, and exactly one item set
  is created.
- Paths for `/ingest/image` and `/ingest/batch` must be servable: under a
  configured source root. An unservable path is `422` (single) or a failed
  row with `error_kind: unservable_path` (batch). An unreadable file is
  `404` (single).
- `/ingest/upload` stores the bytes content-addressed under the project's
  upload root: `<upload_root>/<imohash[:2]>/<imohash><ext>`, written
  atomically, stored once per content. `image_path` is the stored, servable
  path. The client's identifier is `source_identifier`. `path_lookup` matches
  either field and keys its result by the one that matched. `run_id` is
  recorded as `ingest_run_id` and scopes `GET /ingest/status?run_id=`.
- Bulk ingest runs a folder or manifest (a path inside the API container, under a
  source root; `422 bulk_ingest_invalid_source` otherwise) as a background run that
  sends batches through `POST /ingest/batch`. `BulkIngestRun`: `run_id`, `status`
  (`queued`, `running`, `completed`, `completed_with_errors`, `failed`,
  `cancelled`, `interrupted`), `resumed`, `source`, `options`, `progress`
  (`discovered`, `discovery_complete`, `skipped`, `ingested`, `duplicates`,
  `failed`, `processed`, `crops_indexed`, `n_embedded`, `n_not_embedded`,
  `n_embed_failed`, `in_flight`, `waiting`, `images_per_s`, `images_per_s_recent`, `eta_s`,
  `elapsed_s`), `stage_s` (includes `retry_wait`, the seconds the run waited for files to be due), `decode_routes` (photos per decode route over the run, for
  example `gpu` and `cpu_progressive`), `attempts`, `can_cancel`, `can_resume`,
  `cancel_requested`, `error`, `started_at`, `finished_at`, `poll_after_s` (null once
  the run is over). `POST /ingest/bulk` starts a run, or continues the
  interrupted, cancelled, failed or partly failed run of the same source
  (`resumed: true`); `409 bulk_ingest_busy` (with `run_id`) while a run of the
  project is live. A run stops as `failed` after five batches in a row fail
  entirely. A file that failed transiently (`engine_unavailable`, `database_busy`,
  `incomplete_write`, or `busy` for a batch whose 503 or connection retries ran out) keeps its
  attempts and waits for its `retry_at` (10 to 300 s, by kind and `Retry-After`); the run waits
  for such files and ends when none waits, so none is `dead` by an outage. `404
  bulk_ingest_not_found` for an unknown run id.
- `GET /ingest/config`: `upload` (`enabled`, `max_images_per_request`,
  `max_bytes_per_request`, `accepted_extensions`, `persists_bytes`), `batch`
  (`enabled`, `max_items`, `source_roots`), `region_drain` (`poll_interval_s`,
  `stable_polls`). Limits: `OP_UPLOAD_MAX_IMAGES_PER_REQUEST`,
  `OP_UPLOAD_MAX_BYTES_PER_REQUEST`, `OP_UPLOAD_ACCEPTED_EXTENSIONS`,
  `OP_BATCH_MAX_ITEMS_PER_REQUEST`. Over a limit is `413`; an extension
  outside the accepted list fails that item with `error_kind:
  unsupported_type`.
- `GET /ingest/region_drain`: `pending_detection`, `pending_verification`,
  `total_unfinished`, `drained`, `stable_for_s`, `observed_at`,
  `region_dependencies[]` (`role`, `model`, `ready`, `unavailable_since`,
  `detail`) and `stall_reason`. `drained` is `true` only after
  `total_unfinished` has read `0` for `stable_polls`
  (`OP_REGION_DRAIN_STABLE_POLLS`, default 3) consecutive polls.
  `region_dependencies` is checked against the frame engine's repository index and is
  empty with no region profile. `stall_reason` is `null` when nothing is
  pending or every dependency is ready. Items stay `pending_detection` while a
  dependency is down; the worker never writes a terminal status on an
  infrastructure failure.
- `GET /ingest/region_drain` and `GET /ingest/status` answer `503` on a
  backend outage.
- Ingest answers `503` until the encoder has loaded.

## Ingest profiles, ingest sources and other route families

Routes that the sections above do not cover. Their guides are in `docs-site/docs/guides/`; the
schemas are in `contracts/openapi/curation.json`.

| Family | Routes | Semantics |
|---|---|---|
| Ingest profiles | `/ingest_profiles`, `/ingest_profiles/{name}`, `.../revisions`, `.../revisions/{revision}`, `.../activate`, `.../clone`, `/ingest_profiles/active`, `.../active/rollback`, `/ingest_profiles/deactivate`, `/ingest_profiles/validate`, `/ingest_profiles/schema` | The same revisioned config lifecycle as prompt packs and region profiles (config axis `ingest_profile`). The active profile is the project's ingest detectors (the body's `detectors` list, the first one the main detector); with none active the deployment `OP_INGEST_*` settings apply. Activation checks that the frame engine serves the models. [Ingest profiles](../../docs-site/docs/guides/ingest-profiles.mdx) |
| Open vocabulary | `/open_vocab`, `/open_vocab/{name}`, `.../revisions`, `.../activate`, `.../clone`, `/open_vocab/active`, `.../active/rollback`, `/open_vocab/deactivate`, `/open_vocab/validate`, `/open_vocab/schema`, `POST /open_vocab/test` | Open-vocabulary prompt sets, again a revisioned config axis (`open_vocab`) that needs the segmenter. `test` runs one stored image and writes nothing. [Open-vocabulary detection](../../docs-site/docs/guides/open-vocabulary.mdx) |
| Ingest policy | `GET/PUT /ingest/policy`, `POST /ingest/policy/preview` | The project's `detect` filter and `embedding` mode (`all` or `selected`). `PUT` replaces the document; it applies to future ingests only. `preview` counts what a candidate policy would embed over stored items and writes nothing. The detector is an ingest profile, not a policy part. [Ingest policy](../../docs-site/docs/guides/ingest-policy.mdx) |
| Object-store ingest | `POST /ingest/objects` | The S3-compatible sibling of `/ingest/upload`: the request carries references and the API fetches the bytes. Which buckets and prefixes may be read is `OP_S3_ALLOWED` (empty means off). Credentials never travel in a request. |
| Ingest sources | `/ingest/sources`, `/ingest/sources/{source_id}`, `.../run`, `.../retry-dead`, `.../events` | A registered folder or bucket prefix with watch, schedule or webhook triggers, drained by the one bulk runner. `events` receives S3 event notifications (`409 webhook_disabled` when the source takes none). [Ingest sources](../../docs-site/docs/guides/ingest-sources.mdx) |
| Region stage | `GET /region_stage`, `POST /region_stage/pause`, `POST /region_stage/resume` | Pause or resume the region stage for this project only (idempotent, loses nothing). `409` until a region profile is active. |
| Accuracy audit | `POST /audit/start`, `GET /audit/report` | Draws a stratified sample of machine-labelled crops for a human to label in the `audit` review queue through the normal label routes, then reports how often the detector and the VLM agreed with those labels. `409 audit_no_candidates` when nothing is eligible. |
| Class seeding | `POST /classes/seed_from_detector` | Creates registry classes from the ingest detector's vocabulary; `422 unknown_detector_names`, `503 detector_unavailable`. |
| Detections | `GET /detections/summary` | Stored detections per detector label, each with its embedding breakdown, over the shared item filter. |
| VLM scope policy | `GET/PUT /vlm/policy` | Which crops the VLM stage takes (scope `all` when none was written). `PUT` takes `expected_revision` (`409 revision_conflict`); it applies at the worker's next poll and the next `auto_label` run, and stored labels are untouched. |
| Promote job | `GET /train/promote/{job_id}/jobs/{promote_id}` | Status of one promotion. |

## Dataset import

Import an already-labeled dataset (YOLO, COCO, Pascal VOC, Open Images, CVAT, Label Studio, KITTI,
CreateML, LabelMe or an OpenProcessor export; `GET /datasets/formats` lists them) into a project. The importer is chunked, persisted, resumable and runs on the
shared jobs volume. Labels are written through the same single class writer
that human labels use, so the lock rule holds. A human edit made between
planning and writing wins.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| GET | `/datasets/formats` | | `DatasetFormatsResponse`: `formats[]`, `issues[]` (the issue catalog), `mapping_actions[]`, `match_kinds[]`, `parents_modes[]`, `processing_modes[]`, `trust_levels[]`, `status_labels`, `upload_limits` | |
| POST | `/datasets/uploads` | multipart `file` (zip or tar) | `202 {upload_id, job_id, status}`; the job's `result` has `{upload_id, dataset_path, bytes, files}` | `413 upload_too_large`, `422 archive_invalid` |
| POST | `/datasets/preview` | `DatasetPreviewRequest` | `DatasetPreview` (`totals.images_already_indexed` = images whose bytes a stored photo already holds, by content) | `422 dataset_path_not_allowed`, `422 export_not_found`, `422 format_undetected`, `503` when the photo front is down |
| POST | `/datasets/imports` | `DatasetImportRequest` | `202 DatasetImportJob` (`200` with `reused: true` for a completed repeat) | `422 class_mapping_incomplete`, `422 class_mapping_invalid`, `422 import_blocked`, `409 import_busy`, `409 import_resumable`, `409 dataset_changed` |
| GET | `/datasets/imports` | `page`, `page_size`, `status` | `DatasetImportList` | |
| GET | `/datasets/imports/{import_id}` | | `DatasetImportJob` | `404 import_not_found` |
| GET | `/datasets/imports/{import_id}/issues` | `code`, `page`, `page_size` | `DatasetIssuePage` | |
| GET | `/datasets/imports/{import_id}/entries` | `split`, `label_state`, `status`, `cursor`, `page_size` | `DatasetImportEntryPage` (`items` by file path, `total`, `next_cursor`, `page_size`); 400 `cursor_invalid` | |
| POST | `/datasets/imports/{import_id}/cancel` | | `DatasetImportJob` | |
| POST | `/datasets/imports/{import_id}/resume` | | `202 DatasetImportJob` | `409 import_not_resumable` (only `interrupted`, `failed` or `cancelled`), `409 import_busy`, `409 dataset_changed` |
| POST | `/datasets/imports/{import_id}/undo` | `DatasetUndoRequest` | `200 DatasetUndoReportWire` for a dry run, else `202 DatasetImportJob` | `409 import_not_undoable`, `409 import_busy`, `409 protected_by_model` |

`DatasetSource`: `path`, `format` (`auto`, `yolo`, `coco`, `voc`,
`openimages`, `cvat`, `labelstudio`, `kitti`, `createml`, `labelme`,
`openprocessor_export`) and `coco_annotations[]` (`{path, images_dir,
split}`). Auto-detection tries an OpenProcessor export, then YOLO (a data
YAML), then COCO (`annotations/*.json` with no `labels/` directory, so
`images/` next to `annotations/` is COCO), then Pascal VOC (`Annotations/*.xml`
with no JSON), then Open Images (a boxes CSV and a class-descriptions CSV in the
root), then CVAT (`annotations.xml`), Label Studio, CreateML and LabelMe (JSON
files whose first 64 KiB carry the format's keys), KITTI (`label_2/`), then YOLO (an `images/` directory,
or a child with one). The path must lie under a source root, the project's
upload root or the project's export root, after symlinks are resolved
(`422 dataset_path_not_allowed`). References inside a dataset must stay
inside it. Archive uploads accept regular files and directories only and
cap member count, bytes written and compression ratio.

`DatasetSource` names exactly one of `path` (a server path, as above) and
`export`: `{project, profile_name, export_name}`, an export of any `active` or
`archived` project of this deployment (an export is importable into another
project). The server resolves the folder (`422 export_not_found` for a ref that
is no export there, or an owner in another status); the path guard still runs on
the resolved folder. The import records its `source` as the typed path, or
`export:<project>/<profile_name or ->/<export_name>`, never the resolved store
path.

`DatasetImportOptions`:

| Option | Values | Effect |
|---|---|---|
| `processing` | `none` (default), `propose` | `propose` runs the detector on the imported images for proposals |
| `label_trust` | `validated` (default), `suggestion` | `validated` writes locked labels. `suggestion` writes unvalidated labels (and `proposed` boxes) that the machine pipeline may still replace |
| `parents` | `auto` (default), `labels`, `detect` | where the parent items of region labels come from |
| `freeze_test_split` | bool or unset | freeze the imported `test` split as the test holdout; unset freezes it when the dataset has one |
| `missing_label` | `unlabeled` (default), `negative` | how a frame with an empty label file is treated |
| `region_negatives` | bool, default true | |
| `region_containment` | 0.5 to 1.0, default 0.9 | how much of a region box must lie inside a parent |
| `name`, `source_tag` | strings | labels for the import and the `source` of created items |
| `force` | bool | bypass issues marked bypassable |

### Class mapping

Every dataset class that has boxes needs a decision. The mapping is a list of
`ClassMappingEntry`:

| Field | Meaning |
|---|---|
| `dataset_class` | the class name in the dataset |
| `action` | `map` to an existing class, `create` a class, `skip` the boxes, or `region` to treat the boxes as sub-regions of the active region profile |
| `class_id` | for `map` |
| `new_class_name`, `new_class_group` | for `create` (and `map` by name) |

The preview serves a `suggestion` per dataset class (`action`, `class_id`,
`class_name`, `match`: exact, case-insensitive or region). With
`accept_suggestions: true` the server takes exact, case-insensitive and
region matches. Matching is always by name, never by index. A class with boxes
and no decision is `422 class_mapping_incomplete` with `unmapped[]`. An
invalid row is `422 class_mapping_invalid`. A `region` action needs an active
region profile. Without one the preview reports the blocking issue
`region_profile_required` and a start is `422 import_blocked`.

### Preview

`DatasetPreview` writes nothing: `format`, `root`, `source_sha`,
`import_key`, `splits[]` (per split: `images`, `boxes`, `labeled`,
`unlabeled`, `negatives`), `classes[]` (`dataset_class`, `boxes`, `images`,
`suggestion`, `resolved`, `merged_from`), `totals`, `estimate`, `issues[]`,
`blocking`, `force_allowed`, `region` and `op_export`.
Issues carry `code`, `severity` (`error`, `warning`, `info`), `blocking`,
`bypassable`, `count` and `samples[]`. The catalog of codes is in
`DatasetImportJob`/`DatasetIssueWire.code` and `GET /datasets/formats`.

### Job

`DatasetImportJob`: `import_id`, `import_key`, `name`, `project`, `status`
(`queued`, `running`, `paused_backpressure`, `completed`,
`completed_with_errors`, `failed`, `cancelled`, `interrupted`, `undoing`,
`undone`), `progress` (`images_total`, `images_done`, `images_failed`,
`chunks_done`, `chunks_total`, `images_per_s`, `eta_s`), `report`, `issues_summary[]`,
`mapping[]` (resolved, with `created` for classes the import made),
`options`, `source`, `next_steps[]`, `waiting_for`, `poll_after_s`,
`reused`, timestamps and `error`.

`report` counts `images_created`, `images_reused`, `images_skipped`,
`images_failed`, `items_created`, `items_updated`, `items_noop`,
`items_reconciled_removed`, `labels_written`, `boxes_written`,
`label_conflicts_locked` (labels a human lock refused), `negatives`,
`unlabeled`, `parents_detected`, `standalone_regions`, `proposals_created`,
`proposals_merged`, `holdout_frozen` and `disagreements`.

- `import_key` hashes the project, the source content, the name-based
  mapping and the write-affecting options. Repeating a request is idempotent:
  a completed repeat answers `200` with `reused: true`. A prior interrupted
  import of the same dataset is `409 import_resumable`. `expected_import_key`
  (from the preview) guards against a changed dataset (`409 dataset_changed`).
- One import runs per project at a time (`409 import_busy`).
- When the region worker's backlog exceeds `OP_DATASET_IMPORT_MAX_PENDING`
  the job pauses (`paused_backpressure`).
- Importing a different version of a dataset over images an earlier import
  labeled removes items the new version no longer has, unless a human or a
  holdout freeze touched them, a box the dataset still has matches them, or
  the frame has no label file. The whole document is kept in the new
  import's ledger row, and undoing that import reinstates it.
- Undo (`dry_run` default `true`) withdraws the import's claims, deletes items
  the import created that no person claimed, and optionally deprecates created
  classes (`deprecate_created_classes`). Items a human edited are kept. With
  `remove_images` (default `true`) the photos the import created that no other
  import, no combine and no live human claim holds are erased through the
  erasure runner (`images_deleted`, one counts-only audit row per page); the
  others stay (`images_kept`). A dry run counts them and erases nothing. A
  second undo reports zeros.
- Imported items carry `import_ids`, `dataset_split`, `imported_at`,
  `proposed_by_import`, `on_negative_frame` and `import_standalone_region`.
  Browse them with the `import_id`, `dataset_split`, `on_negative_frame` and
  `proposed_by_import` filters of `GET /crops` or the `imported` review tab.

## Reprocess

One route re-runs pipeline stages. It replaces every ad hoc requeue, clear
and retry path.

| Method | Path | Body | Response | Errors |
|---|---|---|---|---|
| POST | `/reprocess` | `ReprocessRequest` | `ReprocessWireResponse` | `422 reprocess_targets_invalid`, `409 reprocess_busy` |
| POST | `/images/{image_id}/reprocess` | `ReprocessOneRequest` | `ReprocessWireResponse` with the image's items | `404 image_not_found` |
| POST | `/crops/{crop_id}/reprocess` | `ReprocessOneRequest` | `ReprocessWireResponse` with the item | `404 not_found` |
| GET | `/reprocess/jobs/{job_id}` | | `ReprocessJobInfo` | `404 not_found` |
| POST | `/reprocess/jobs/{job_id}/cancel` | | `ReprocessJobInfo` | `404 not_found` |

- `ReprocessRequest`: `targets` (exactly one of `image_ids`, `crop_ids`,
  `filter`; at most 5000 ids), `scopes` (`detect`, `region`, `vlm`, `embed`;
  at least one), `region_mode` (`redetect` default, `reverify`) and
  `dry_run` (**default `true`**). The per-image and per-item routes drop
  `targets` (the path is the target) and apply by default (`dry_run`
  `false`).
- `filter` (`ReprocessFilter`): `region_status[]`, `detector[]`, `reason[]`,
  `profile_not`, `profile_revision_below`, `include_detected` (only valid with
  a profile selector), `missing_status`, `missing_provenance`, `import_id`,
  `source`, `class_id`, `dataset_split`. An empty filter is refused.
- Response: `dry_run`, `scopes[]` (`scope`, `selected`, `locked_skipped`,
  `queued`, `not_found`, `failed`, `breakdown[]`, `detail`), `items[]` (not on
  a dry run) and `job` for work that runs in the background.
- The lock rule applies: an item whose class, box or region set a person (or a
  validated import) decided, and every holdout item, is never rewritten by a run;
  `locked_skipped` counts them. A `detect` run keeps such an item and replaces
  the machine items of the same photo, so it does not skip the photo. A photo
  a trained model was trained on is skipped whole and counted in
  `detail.protected_skipped` with the models in `detail.protected_sentence`.
- A `detect` or `embed` run over more than `OP_REPROCESS_SYNC_MAX` images
  (default 20) runs as a job. `job.status` is `queued`, `running`,
  `completed`, `completed_with_errors`, `cancelled` or `failed`. One job runs
  at a time (`409 reprocess_busy`). Cancel stops after the current chunk.
- `suggested_reprocess` in an activation impact is a ready `ReprocessRequest`.

## Export

| Method | Path | Body or query | Response |
|---|---|---|---|
| POST | `/export/yolo` | `ExportYoloRequest` | export summary |
| POST | `/export/single_class` | `ExportSingleClassRequest` | export summary |
| GET | `/export/status` | | `ExportStatusResponse` |
| GET | `/export/single_class/status` | `profile_name` (default `single_class`) | status of the last run for that profile |
| GET | `/export/datasets` | `kind` (`yolo`, `single_class`), `profile_name` | versions on disk |
| GET | `/export/registry/{artifact}` | | a file download |

An export is named, never addressed by a path. `ExportRef` is
`{profile_name, export_name}`: `profile_name` is `null` for a multi-class export
and the single-class profile's name otherwise; `export_name` is the version
folder's name (a UTC timestamp such as `20260924T211523Z`, or the name the
caller gave). Two profiles can each hold the same `export_name`, so the pair is
the identity. Both are one folder name (1 to 100 characters, no `/` or `\`, not
`.`, `..` or `current`). The server resolves a ref under the bound project's
exports folder in the store and refuses anything that is not an existing export
there with `422 export_not_found`. No answer or body carries a server path.

`ExportYoloRequest`: `export_name`, `version_tag`, `seed` (42),
`max_images`, `dedup_threshold`, `require_fully_labeled_images` (false),
`include_negative_frames` (true), `split_mode` (`keep_imported` default,
`recompute`).
`ExportSingleClassRequest` (unknown fields are `422`): `export_name`, `version_tag`, `class_ids`,
`box_source` (`item` or `region`), `region_class_name`, `profile_name`,
`seed`, `skip_test_split`, `empty_bg_ratio`, `max_positive_images`,
`dedup_threshold`, `image_mode` (`whole_frame` or `item_crop`),
`img_max_side`, `copy_images`, `split_mode`. `export_name` null names the
folder by the UTC timestamp. A name that already holds an export, or what an
unfinished one left, is refused (`409 export_name_taken`). `POST /export/yolo` answers `export_name`;
`POST /export/single_class` answers `profile_name` and `export_name`.

Both exports refuse with `422 nothing to export: <reason>` when nothing is
exportable, write nothing and leave `current` on the previous export. Every
manifest records `dataset_export_id`, the id of the export's `dataset_exports`
row (the export, its kind and the photos it holds).

### Multi-class layout

One image file and one label file per source image. Validated items are
grouped by `image_id`. Each image is written once as
`images/<split>/<image_id>.<ext>` next to `labels/<split>/<image_id>.txt`
with one `cls cx cy w h` line per validated, non-excluded, non-dismissed
object. `cls` is the dense `export_id`. The box comes from the item's
`bbox_norm`, normalized to the full source frame and clamped to `[0, 1]`.
Objects are ordered by item id so re-runs are byte-identical. An item with no
`image_id`, usable box or class is counted in `skipped_items`.

- Partial frames. An exported image can hold unlabeled objects (not
  validated, validated on a class with no dense id, or without a usable box).
  They stay in the pixels. By default the image is exported and the manifest
  records `unlabeled_items_on_exported_images` and
  `images_with_unlabeled_items`, and training preflight warns. With
  `require_fully_labeled_images: true` such images are left out
  (`images_dropped_not_fully_labeled`); if none remains the export is `422`.
- Negative frames. A frame an import marked a reviewed negative is written as
  an empty label file when `include_negative_frames` is true and the frame's
  `negative_for` covers every class that has objects in the export. The
  manifest records `negative_images` and `negative_frames_skipped_partial`.
- Order of operations: the partial-frame policy, then `dedup_threshold`
  (near-duplicate images collapse; a frozen-holdout image is preferred as
  survivor), then `max_images` (an even round-robin over each image's rarest
  class).
- Splits. The group is the source image (`group_key: image_id`). An image
  with a frozen `test_holdout` item goes to `test` with all its objects.
  With `split_mode: keep_imported`, the split a dataset import filed each
  frame under is kept. With `recompute`, it is ignored. Remaining groups count
  toward their most common class and are ordered within a class by
  `sha256(seed:class:group)`. A class with a frozen holdout item uses it as
  its test set and splits the rest 0.8 train to 0.1 val; a class without one
  splits 0.8, 0.1, 0.1. Every split with a positive ratio gets one group
  before any gets a second. The manifest records `split_mode` and how many
  groups were pinned or overridden.
- Manifest counts: `image_count`, `object_count`, `split_counts` (images per
  split), `split_object_counts`, `class_split_counts` (rows with `class_id`,
  `export_id`, `class_name`, `train`, `val`, `test`), `class_count` (the
  registry size written as `nc`), `classes_with_objects`, `skipped_items`,
  `dedup`, `dataset_sha`.
- `dataset_sha` hashes the on-disk content: for every `labels/<split>/*.txt`
  sorted by relative path, the path and the sha256 of the bytes, then the
  ordered `names:` list, so a class rename with no id change still changes
  it. The multi-class export records the full 64-hex digest and the
  single-class export the first 16.
- `POST /export/single_class` builds a narrowed dataset for one class or a
  subset. It adds `frozen_test_sha`, which hashes the identity of the test
  split (which frames, not their content). Each `profile_name` has its own
  output root and its own `current` link. `box_source: region` exports the
  region boxes of the active profile, with `image_mode: item_crop` cropping
  to the parent item. The region stratum key is the first accepted (positive)
  or `false_positive` (hard negative) box's cluster.
- `GET /export/status` serves the `current` manifest: `status` (`idle`,
  `unknown`, `success`), `export_name` (the current export's folder name,
  `null` when there is none), `last_run`, `version_tag`,
  `dataset_sha`, `seed`, `group_key`, `image_count`, `object_count`,
  `class_count`, `classes_with_objects`, the split and class counts and the
  unlabeled-frame counters. A field the manifest does not record is `null`.
  `idle` nulls everything; `unknown` (manifest unreadable) sets only
  `export_name`. `GET /export/single_class/status` answers `profile_name` and
  `export_name` the same way.
- `GET /export/datasets` rows: `kind`, `profile_name`, `export_name`,
  `version_tag`, `image_count`, `object_count`, `split_counts`,
  `dataset_sha`, `exported_at`, `class_count`, `is_current`.
- `GET /export/registry/{artifact}` serves a frozen artifact of the current
  export as a file: `class_registry.json`, `data.yaml`, `manifest.json` or
  `label_stats.json`. Any other name is `404` before the filesystem is
  touched. It is scoped to the multi-class export.

Training preflight adds export checks (`export_readiness.py`):

| Check | `block` when |
|---|---|
| `export_not_empty` | the manifest has 0 images |
| `export_splits_nonempty` | train or val has 0 images |
| `export_class_map` | a run without `include_classes` on an export whose `class_registry.json` `export_id_map` does not map project classes onto every dense id `0..N-1`; `/train/start` refuses it `422 export_class_map_missing` even with `force` |
| `export_class_split_coverage` | a trained class has fewer than `min_train_per_class` train or `min_val_per_class` val objects. Not applicable to a single-class export |
| `export_unlabeled_objects` | never; `warn` when unlabeled objects remain on exported images |

Each is `unknown` when the manifest lacks the data.

## Training, promote and models

Training runs in a separate trainer container. The API writes a job
(`job.json`), the trainer writes `status.json`, and the API serves both.
Training is project-scoped: the dataset is the project's export, the run is
tagged with the project, and a promoted model belongs to the project that
trained it.

| Method | Path | Body or query | Response |
|---|---|---|---|
| POST | `/train/preflight` | `TrainJobSpec` | `PreflightReport`: `blocked`, `checks[]` (`name`, `severity` of `ok`, `warn`, `block`, `unknown`, `message`, `detail`), `summary`, `thresholds` |
| POST | `/train/start` | `TrainJobSpec`, query `force` | `201 {job_id, preflight}` |
| POST | `/train/start_campaign` | `TrainCampaignSpec`, query `force` | `201 {campaign_id, job_ids[]}` |
| GET | `/train/status` | | the newest run's `TrainJobStatus`, or `null` |
| GET | `/train/status/{job_id}` | | `TrainJobStatus` |
| GET | `/train/runs` | `limit`, `cursor` | `{items[], total, next_cursor}`; 400 `cursor_invalid` |
| GET | `/train/log/tail/{job_id}` | `lines` (1 to 5000, default 200) | `{job_id, lines[]}` |
| POST | `/train/cancel/{job_id}` | | `{cancelled, job_id}` |
| POST | `/train/cancel_campaign/{campaign_id}` | | `{cancelled, campaign_id}` |
| GET | `/train/profiles` | | `{profiles[]}`: name, description, default hyperparameters |
| GET | `/train/presets` | | `{class_subset_presets[]}` |
| GET | `/train/gpus` | | `TrainGpuOptionsResponse`: `options[]` (`value`, `label`, `gpu_ids`, `advisory`, `stops_containers`, `default`), `allowed_ids`, `unrestricted` |
| GET | `/train/augmentation_presets` | | `{presets[], default}` |
| POST | `/train/promote/{job_id}` | `PromoteRequest` | `PromoteResponse` |
| POST | `/train/reload_promoted` | | `{status, reloaded[], failed[]}` |
| GET | `/train/manifest/{job_id}` | | the run's lineage envelope |
| GET | `/train/artifacts/{job_id}/{name}` | | a whitelisted artifact file |

### Start

- `TrainStartRequest` (`/train/start` and `/train/preflight`; unknown fields are
  `422`, so a path or lineage field in the body is refused) fields:
  `dataset_export` (an `ExportRef`; null is the current export; a ref the
  project does not have is `422 export_not_found`, not bypassable by `force`),
  `profile` (`probe`, `nano`, `small`, `medium`,
  `large`, `xlarge`, `custom`), `model_family` (`yolo26`), `model_size`,
  `hyperparameters`, `include_classes`, `single_cls`, `augmentation`,
  `auto_quantize_bakeoff`, `cuda_visible_devices`, `mlflow_run_name`,
  `submitted_by`. `POST /train/start_campaign` takes `TrainCampaignSpec`
  (`dataset_export`, `runs[]`, `stop_when`, `auto_promote_best` and the shared
  fields). The server builds the run spec (`job.json`) from the request: it adds
  the resolved export folder, the project, `dataset_sha`, `frozen_test_sha`,
  `registry_snapshot_path` and the image revision. The trainer's run manifest
  records the export as `lineage.export` (`{profile_name, export_name}`); runs
  and manifests written before this change are not read.
- A blocked preflight is `422 {message: "preflight blocked", preflight}`
  unless `force=true` bypasses a bypassable check. An unknown augmentation
  preset is `422` with `field: augmentation.preset` and `valid_presets`,
  before any GPU claim or job write, even with `force`. A run that is already
  active is `409`. A GPU claim that cannot be satisfied is `409`.
- `GET /train/augmentation_presets` serves the preset catalog (`id`, `label`,
  `description`, `orientation_sensitive`) and the default
  (`balanced_default`). A client renders it and never hardcodes ids.
  `orientation_sensitive` means horizontal flip is off for the whole run.
- Preflight includes the export checks listed under
  [Export](#export), the `thresholds` and the class adequacy.

### Status

`TrainJobStatus`: `job_id`, `state` (`queued`, `starting`, `running`,
`exporting`, `finished`, `failed`, `cancelled`, `skipped`, `lost`),
`current_epoch`, `total_epochs`, `epoch_time_s`, `gpu[]`, `heartbeat_at`,
`started_at`, `finished_at`, `error`, `checkpoint_path`, `campaign_id`,
`last_epoch_metric`, `best_checkpoint_metric`, `eval`, `compare`,
`mlflow_run_id`, `mlflow_experiment_id`, `mlflow_run_url`.

- `last_epoch_metric` is `{epoch, map50, map50_95}` of the true last training
  epoch. `best_checkpoint_metric` is the same shape for the best checkpoint's
  own re-validation, as one coherent row. Both are `null` for a status
  written before they existed.
- `eval` states which split every number came from:

```json
{"map50": 0.62, "map50_95": 0.41, "precision": 0.71, "recall": 0.55, "split": "test",
 "val_last": {"map50": 0.9191, "map50_95": 0.742},
 "per_class": [{"class_id": 0, "name": "widget", "precision": 0.8, "recall": 0.7,
                "f1": 0.75, "ap50": 0.79, "support": 12}],
 "confusion_matrix_url": "/curation/projects/example/train/artifacts/<job_id>/confusion_matrix.png"}
```

  `split: "test"` means the frozen test split was scored. When the test pass
  fails or the export has no test split, the four overall keys carry the
  training-time validation numbers, `per_class` is absent and
  `split: "val"`. A consumer must check `split` before reading `map50` as
  held-out performance. `val_last` is always present when a result row
  exists. `head: "end2end"` records that the NMS-free one-to-one head was
  scored.
- `confusion_matrix_url` points at `/train/artifacts/{job_id}/{name}`.
  Whitelisted names: `confusion_matrix.png`, `confusion_matrix_normalized.png`,
  `results.png`, `results.csv`, `BoxP_curve.png`, `BoxR_curve.png`,
  `BoxF1_curve.png`, `BoxPR_curve.png`. The server path never reaches the
  wire.
- `mlflow_run_url` is rebuilt from `OP_MLFLOW_PUBLIC_URL`, the run id and the
  experiment id. It is `null` when the public base is not configured. The
  internal tracking host never reaches the wire.

### Promote

`POST /train/promote/{job_id}` queues a `promote` job on the model-export worker. It converts the
run's checkpoint into `models/<name>/<version>/`, builds the TensorRT engines the frame engine's
settings need and has the engine load and warm the model. Request: `served_name`, `force`,
`input_size`, `max_batch_size`, `overwrite`. `force` may also be given as the query parameter
`?force=true` (either one bypasses the gate). Result: `served_name`, `onnx_path`, `config_path`,
`labels_path`, `frame_engine_loaded`, `class_remap_source`, `force_used`, `gate_report`,
`lineage_stamped`, `cold_start_expected_on_first_inference` and `engine_message` (why no TensorRT
engine was built when the setting is `auto`; the model then runs on `rust`).

- The model is stored as `<slug>__<served_name>` for every project except
  `default`. `served_name` may not contain `__` (`422`). An existing name is
  `409` unless `overwrite`.
- Errors: `404` unknown job or no ONNX export; `422` the run is not
  `finished` or `exporting`, the promote gate failed, or class identity cannot
  be proven; `502` the frame engine refused the load; `engine_build_failed` when the
  settings require a TensorRT engine and it cannot be built.
- A `422` body is `{detail: {message, failures[], force_allowed, override,
  thresholds}}`, each failure `{code, message, class_name?}`. `force_allowed`
  says whether `force=true` can pass that failure. `force` bypasses only the
  score thresholds; it cannot invent a finished run or a class remap.
- The gate reads `eval`: a run whose test pass failed (`split: "val"`, no
  `per_class`) fails the per-class check outright.
- Class identity. Every run's `class_remap.json` is carried
  from the trainer into the checkpoint's `weights/` directory.
  Promote resolves it (manifest `lineage.class_remap` first, then the weights
  directory file) before writing `labels.txt`. With no resolvable remap the
  run is `422 class_remap_missing` (`force_allowed: false`); `force` does not
  bypass it. See [Class identity](#class-identity).

### Models

| Method | Path | Body or query | Response | Errors |
|---|---|---|---|---|
| GET | `/models/status` | `include_other_projects` | `{models[]}`: the frame engine's models and the segmenter and VLM services. Exactly one `kind: external` segmenter row is always listed (named by the region profile's `segmenter_name`, else `sam3`) with `status` `ready`, `unavailable` or `not_configured`; the same fact is `GET /open_vocab` `segmenter {configured, reachable}`. Each model entry carries `project`, `shared`, `owned`, `sharing_revision`, `class_mapping`, `optional`. VLM rows are one per registered endpoint with `kind: vlm`, `active` and `active_in` (the bound project only) | |
| GET | `/models/{model_name}/class_mapping` | | `{model, model_project, project, entries[], unmapped[], not_covered[], labels}` | `404 model_not_found` |
| PUT | `/models/{model_name}/sharing` | `{shared, expected_revision}`, query `force` | `{name, project, shared, revision, used_by[]}` | `404 model_not_found`, `409 revision_conflict`, `409 in_use` (another project's active detection profile uses the model; typed `ModelSharingConflictResponse`: `detail.projects[]` slugs and `detail.used_by[]` rows `{project, profile}`; `force` bypasses), `503 config_store_unavailable` (typed `ModelSharingUnavailableResponse`; `force` bypasses) |
| DELETE | `/models/{model_name}` | query `force` | `{served_name, frame_engine_unloaded, directory_removed, forced, warning}` | `404`, `400`, `403`, `409` (`model_in_start_list`: `force` does not pass it) |

- A model's classes reach another project by name only. `class_mapping`
  matches them onto the bound project's registry; an entry has `match` of
  `exact`, `case_insensitive` or `none`.
- Only the owning project may share a model or delete it (`404` for anyone
  else). Sharing is opt-in.
- `status: not_installed` (instead of `not_ready`) marks an optional detector
  that is absent from the frame engine's repository index.
- `DELETE /models/{model_name}`: an external-service model is `400`. A
  region-detector or OCR model of the active profile is `403` always. Other
  core pipeline models need `force=true` (`409` without it).

### Model catalog and switches

Deployment-wide, administrators only. Wire models: `src/schemas/model_catalog.py`.

| Method | Path | Response |
|---|---|---|
| GET | `/models/catalog` | `ModelCatalogResponse`: `models[]`, `groups[]` (in the order shown), `card`, `more_not_listed`, `engine_reachable`, `settings_revision`, `upload_words`, `applies_words` |

- A row is a model of the repository table, an uploaded model or a live promotion of any project. At most
  200, built-in models first (`more_not_listed`). `kind` is `built_in`, `add_on`, `uploaded` or `promoted`.
- `vram_mib` is from the engine record of the current card (`vram_source: engine_record`), else from the engine
  while the model is loaded (`measured`), else `null` with `unknown`; never 0.
- `state` is `null` while the engine does not answer or does not list the model; no figure is guessed.
- `used_by` names at most 20 active ingest and region profiles, `used_by_more` counts the rest.
- `can_turn_off` is false, with `locked_reason`, for a model a profile in force runs, and for a face model while
  `OP_FACES_ENABLED` is off. The text models can be turned off while no active region profile reads text.
- Turning models on and off is `PATCH /curation/admin/settings` with `{expected_revision, models:
  {turned_off: [...]}}` (step-up). A name the catalog does not list is `422`; a model that cannot be turned off is
  `409 in_use` with `detail.model`; a stale revision is `409 revision_conflict`. A loaded model that was turned off
  is unloaded. A fresh install has the two plate models off.
- A model that is off takes its stages out of every processing choice, photo and video: a read leaves them out
  (the stored document is not rewritten), a preset means its stages less these, a write that names one is
  `422 processing_invalid` with `reason: stage_not_built`, and new work records them `skipped` (`stage_off`).
  A write stores the stages it names, so a stage saved while its model is off stays off until chosen again.
  A faces or plates switch goes with its stage.
- Such a feature answers `available: false`, `reason: model_turned_off` in `GET /curation/system/capabilities`;
  the library settings answer `plate_text_unavailable_reason: model_turned_off` and `faces_available: false`.
- The default detector being off never takes `detect` away: the detector in use is named by a profile or the
  deployment and cannot be turned off.
- A call that names a model that is off is refused `409 model_disabled` with `detail.model` and a `message`
  that names the model and the Models screen, and nothing is loaded: `POST /detect` and `/detect/batch` with
  `model_name`, `POST /models/{model_name}/load`, `POST /models/{model_name}/test`, and the activation of an
  ingest or region profile that runs it (`force` does not bypass it). The promoted-model reload, and what a
  GPU claim puts back, skip a model that is off.
- So is a call whose work needs one: `/faces/*`, `/ocr/*`, `/embed/*`, `/analyze`, the picture, face,
  object, text and library searches, and a reprocess scope (`embed`, `faces`, `expressions`, `ocr`, `pose`)
  whose stage is off, both when the run is planned (the auto-label embed stage with it) and when its job
  starts. A scan or a video job leaves the stage out instead.
- A model that is off is unloaded when it is turned off, and again by a pass every minute (it is back on the card
  after the engine restarts when `OP_MODEL_PRELOAD` names it), once no call has used it for 30 seconds.
- The video default detector (`OP_VIDEO_OBJECT_MODEL`) is locked on like the photo default; any other
  detector that is off is not offered for video.
- `503 model_memory_full` carries `needed_mib` and `free_mib` (each absent when the engine does not say) and
  `resident[]` (absent when the engine cannot be asked): each loaded model with `name`, `mib` (`null` when
  unknown), `model_set`, `evictable` and `held_by`, which is `in_callers_list` (a model of the refused call
  itself), `in_use` (used or loaded in the last 30 s) or `null` for an evictable one. The API turns no model
  off by itself.

## Bake-off

Model comparison on frozen test sets. Models are in
`src/schemas/bakeoff/`; every route has a response model.
Evaluator-written files are validated on read. A file that is not schema
version 2 is `409 bake-off result <file> has an unsupported schema`.

| Method | Path | Notes |
|---|---|---|
| GET | `/bakeoff/eval_datasets` | `source` (`export` or `external`) -> `{datasets[], count}`. A dataset has `id` (`export:<path>` or `external:<group>/<name>`), `dataset_kind` (`multi_class`, `single_class`, `external`), `nc`, `classes[]`, counts, `frozen_test_sha`, `test_label_sha`, `sha_source`, `dataset_sha`, `is_current` |
| GET | `/bakeoff/trained_models` | `dataset_id`, `limit` -> `{models[], count}`. A model has `run_id`, `display_name`, `model_family`, `model_size`, `imgsz`, `checkpoint_path`, `class_names`, `single_cls`, `trainer_map50`, `trainer_map50_split` and, with `dataset_id`, `for_dataset` (`same_export`, `same_frozen_test`, `n_classes_mapped`, `train_test_overlap`) |
| GET | `/bakeoff/profiles` | `{profiles[], count, default_profile, default_error}` |
| GET | `/bakeoff/baseline_models` | `profile` -> `{baselines[], count}` |
| POST | `/bakeoff/run` | `BakeoffRunRequest` -> `BakeoffRunAccepted` |
| GET | `/bakeoff/runs` | `{runs[]}` |
| GET | `/bakeoff/status/{job_id}` | `BakeoffStatus` (`state`: `queued`, `running`, `done`, `error`; `progress`, `completed[]`, `failed[]`) |
| GET | `/bakeoff/results/{job_id}` | `dataset_id` optional -> `BakeoffComparison` |
| GET | `/bakeoff/matrix/{job_id}` | `BakeoffMatrix` (`cells[model][dataset]`, `best[dataset][metric]` with every tied winner) |

`BakeoffRunRequest` (`extra='forbid'`): `job_id`, `profile`,
`datasets: [{id}]` (an `id` may be `run:<job_id>`), `models[]` and
`quantize`. A model is one of `{source: "run", run_id, backend, mode}`,
`{source: "baseline", name}` or `{source: "custom", name, backend, weights,
served_model, imgsz, mode, class_map, backend_options}`. Errors: `400`
(no models, no datasets, unknown dataset, run or baseline id, duplicate model
keys, unknown profile), `422` (a single-class run over several classes on a
multi-class dataset, unknown fields), `409` (the job id exists, or
GPU-resident containers could not be stopped).

`BakeoffComparison`: `thresholds`, `dataset`, `eval_classes`,
`common_classes`, `rank_by`, `rank_scope` (`common` or `overall`), `models[]`
(`rank`, `overall`, `common`, `per_class[]`, `coverage`, `class_mapping`,
`train_test_overlap`, `latency_ms`, `fps`, `size_mb`, `per_stratum`),
`failed[]`, `warnings[]`, `n_models`. A model's classes map onto the eval
classes by name (`class_mapping.method`: `explicit`, `run_class_remap`,
`registry_ids`, `names`, `single_class_fallback`); unmapped and not-covered
classes are reported.

## Scores, selection, projection, probe, search, stats

| Method | Path | Notes |
|---|---|---|
| POST | `/scores/compute` | `{scorers?}`. Starts a scoring job. `400` when the project's `scores` feature is off or a scorer is unknown, `409` while one runs |
| GET | `/scores/status` | job state |
| POST | `/scores/cancel` | |
| GET | `/scores/coverage` | `{coverage}`: how many items carry each score field. Read-only routes work with the flag off |
| POST | `/select/diverse` | `{k, scope: {cluster_uid, review_tab, item_filter}, seed_crop_id}`. Answers inline with `{crop_ids, method, version, n_pool}` (`200`) when the pool is small enough (`OP_SELECT_SYNC_MAX_OPS`), otherwise starts a background job (`202`). `400` when the project's `select_diverse` feature is off, `409` while a job runs |
| GET | `/select/status` | job state. `result` (`crop_ids`, `method`, `version`, `n_pool`) is set once `status` is `completed` |
| POST | `/select/cancel` | |
| GET | `/viz/projection` | the shared item filter (including `viz_box=x1,y1,x2,y2`, a box drawn on the scatter; an inverted box is `422`), `max_points` (default 50000). Points the filter leaves out are served with `matched: false`; `legend` lists `{class_name, colour_index, count}`. `400` when the project's `viz_projection` feature is off |
| POST | `/viz/projection/rebuild` | `scope` (`residual` default, or `cluster` with `cluster_uid`). `202` |
| GET | `/viz/projection/status` | |
| POST | `/viz/projection/cancel` | |
| POST | `/probe/run` | `{job_id, architecture, gpu, resume}`. Runs the active-learning probe from a finished training job (`409` when that job is unknown, not `finished`, has no checkpoint, or the GPU cannot be claimed; one job at a time) |
| GET | `/probe/status` | `ProbeStatusResponse` (`status`, `job_id`, `train_job_id`, `model_path`, `gpu`, `updated_count`, `error`, `actionable_min_confidence`) |
| POST | `/probe/cancel` | |
| GET | `/search/text` | `q` (required), `page`, `page_size`, `cluster_uid`, `tab`, `date_from`, `date_to`, `max_rank`, `min_blur_ratio`, `hide_near_duplicates`, `min_score`, `include_test`, `target` (`item` default, or `box`). Items plus `semantic_score`; with `target=box` the query ranks the per-box vectors and each item carries `matched_box_id` and `matched_box_stale`. `400` when the project's `semantic_search` feature is off (it is on by default), `503` while the text encoder is not ready. A `200` carries a `Server-Timing` header with the wall milliseconds of each stage (`bootstrap`, `encode`, `filter_build`, `knn_page`, `knn`, `unembedded_count`, `hydrate`, plus `encode_cache_hit` and `os_took_ms`); `knn` and `unembedded_count` run together, so `knn_page` is their wall span, not their sum. The same stages feed the `op_search_stage_seconds{route,stage}` histogram. The JSON body is unchanged |
| GET | `/search/similar` | `crop_id` (required), `box_id` (use that box's stored vector as the query), `target`, `exclude_self` (default true; with `box_id` and `target=box` it drops only that box, so the crop's other boxes can still match), `page`, `page_size` and the `/search/text` filters. kNN over items from the stored `pe_embedding` of `crop_id`; no encode. Items plus `semantic_score`, `unembedded_in_scope`. `400` when the project's `semantic_search` feature is off, `404 not_found` for a crop that is not in this project (`box_not_found` for a box it lacks), `409 crop_not_embedded` (`box_not_embedded`) for a crop or box without a vector. Hides validated, dismissed, excluded and holdout items, like text search. Same `Server-Timing` header (`source_vector` replaces `encode`) |
| POST | `/search/image` | Multipart: `image` (the picture) or `image_id` (an image already in this project), exactly one; `box` (optional normalized `x1,y1,x2,y2`, search by that region). Query params as `/search/similar` minus `crop_id`/`box_id`/`exclude_self`, plus `target`. The picture is decoded once (EXIF upright), cut to `box`, encoded with the PE image tower and ranked like `/search/similar`; nothing is stored. `400` for `invalid_request`, `bad_box`, `image_unreadable` or the flag set off, `404 image_not_found`, `413 upload_too_large`, `503 image_encoder_unavailable` |
| GET | `/stats` | project counts, disk, jobs |
| GET | `/stats/classes` | per-class counts with `thresholds`, `adequacy`, `trainable`, `trainable_gap`, `aug_target`, `aug_gap` |
| GET | `/stats/dataset` | the dashboard roll-up |
| POST | `/test_holdout/freeze` | `{percent}` (1 to 50, default 10), query `force` |
| GET | `/test_holdout/freeze/preview` | what that freeze would do, writing nothing: query `percent`, `force`; `n_frozen`, `moved_by_near_dup`, `n_photos_moved`, `n_photos_total`, `percent`, `min_per_class` |
| GET | `/test_holdout/stats` | per-class holdout counts, `min_test_per_class`, `deficient` |
| GET | `/training_cohorts` | see [Cohorts](#cohorts) |

`POST /test_holdout/freeze` is deterministic: per class, the items with the
smallest `sha1(crop_id)`, `max(min_per_class, round(n * percent / 100))` of
them, capped at the class size. There is no seed (a `seed` key is `422`). A
second freeze without `force=true` is `409`. A selection that would pick zero
items is `422`. Response: `n_frozen`, `n_classes_covered`,
`test_holdout_sha`, `per_class_counts`, `selection` (`sha1_per_class`),
`percent`, `min_per_class` (5).

`GET /stats/dataset`:

- `labeled`: `by_human`, `by_vlm`, `by_classifier`, `by_import`, `other`.
  Built only from items that carry a `class_id`.
- `unlabeled`: `pending_detection`, `pending_verification`,
  `no_label_source`, `vlm_no_class` (a VLM answered or proposed but never
  landed a class) and `by_proposal` (the detector proposed it, nothing
  classified it). The last two are disjoint subsets of `no_label_source`.
- `regions`: `boxed`, `confirmed`, `total_detected`, `by_detector`,
  `by_segmenter`, `by_human_drew`, `by_import`,
  `verified_by_human`, `verified_by_vlm` (every non-human, non-import
  verifier), `verified_by_import`, `validated_by_human`,
  `validated_by_import`. The detector and segmenter buckets match the active
  profile's names.
- `embedding`: `{embedded, not_embedded, by_state}` over the primary item space (the items the
  filter selects); `by_state` always has the keys `embedded`, `not_selected`, `deferred` and
  `failed`, the values of the `embedding_state` filter. `null` when the project has no primary
  item space.
- `validated_by_import`, `as_of`, `total_crops`, `validated`, `test_holdout`,
  `by_source`, `in_progress` (with `region_stall_reason`, the same text as
  `GET /ingest/region_drain`).
- `clusters`: `cluster_count` (distinct non-noise clusters now),
  `last_run_cluster_count`, `last_run_at`, `method`, `residual_count`,
  `noise_count`.

## Images

| Method | Path | Notes |
|---|---|---|
| GET | `/crops/{crop_id}/thumbnail` | JPEG: the item's crop; `size` 32 to 1024 gives a copy with that longest edge, written by the engine once and kept (a crop no larger than `size` is the file as written); without `size`, the crop at its own size |
| GET | `/crops/{crop_id}/preview` | JPEG: the box with `pad` of its size around it, longest side between `min_side` and `max_side`; sent plain, no outline. `422 preview_sides` |
| GET | `/crops/{crop_id}/preview_box` | `{"box": [x1, y1, x2, y2]}`: the item's box inside that preview, each edge a share of its width or height (same `pad`, `min_side`, `max_side`); the client draws the outline |
| GET | `/crops/{crop_id}/region_thumbnail` | see [Regions](#region-browse-clusters-and-false-positives) |
| GET | `/images/{image_id}` | `ImageDetail`: the image's facts, its items (wire items, at most 500, with `mask_polygon`) and the boxes to draw, in image coordinates |
| GET | `/images/{image_id}/file` | the clean pixels, nothing drawn on them: the stored original untouched without `max_dim`; with it a JPEG the engine wrote once (the smallest stored thumbnail at least that large up to 1600, above that a whole-frame copy at 2048, 4096 or 8192, the smallest step that holds it). A file that cannot be reached answers the typed `source_missing` 404; a busy engine 503 with `Retry-After` |

The server serves clean images and database metadata. A client draws boxes,
labels and styling itself.

## Events

Server-sent events. A scoped stream carries only its own project's events. The
global stream carries the families `project.*`, `combine.*` and `vlm.*`.
Events are advisory: each subscriber has a bounded queue and the oldest drop
on overflow.

| Method | Path | Notes |
|---|---|---|
| GET | `/curation/events` | global stream; `topic` filter |
| GET | `/events` | the bound project's stream; `topic` and `class_id` filters |
| POST | `/events/publish` | used by the detection worker. `_PublishEvent`: `type`, `crop_id`, `class_id`, `class_name`, `class_source`, `region_status`, `region_count`, `image_path`, `topic`, `extra` (`extra='forbid'`). A global event type is `422`; `extra.project` must be the bound project |
| GET | `/events/stats` | `subscribers`, `clients_dropped`, `listener_running`, `pubsub_connected` |
| GET | `/pipeline/events` | auto-label dashboard stream |

Event types: `project.created`, `project.updated`, `project.archived`,
`project.unarchived`, `project.deleted` (global, with `target`, `status` and
`revision`), `project.paused` and `project.resumed`, `combine.progress`
(`target`, `job_id`, `phase`, `done`, `total`, `status`), `vlm.changed`
(`axis`: `registry` or `local_vlm`), `config.changed` (project, with `axis`
of `prompt_pack`, `detection_profile`, `vlm`, `keymap`, ...),
`classes.changed`, `crop.created`, `crop.classified` and
`crop.region_verified`.

`crop.region_verified` data: `type`, `topic` (`region_status`), `crop_id`,
`region_status`, `region_count`, `ts`. Events are rows in the PostgreSQL
`events` table with a Valkey wake-up, so a client connected to any API worker
sees events from any other and from the detection worker. Every frame has
`id: <xid>-<id>` and a reconnect resumes through `Last-Event-ID`; a cursor older
than the 24 hour retention gets a `reset` event first.

## The lock rule

A label or box that a human or a dataset import set is never touched by an
automated writer. The rule is implemented in `src/domain/fold_locks.py` and its SQL twin
`src/db/queries/rerun_locks.py`, and is checked inside the write, not only before it, so an edit that lands
between planning and writing still wins.

| Level | Locked when |
|---|---|
| Class | a human set or confirmed it (`class_source` or `label_source` contains `human`); or it is a validated imported label (`class_source: external_label` and `class_validated`); or the item is in the frozen test holdout (`test_holdout`) |
| Box | a human created it, gave a verdict on it (a human reject, `rejection_reason` is the human reason) or typed its text (`text_source: human`); or it came from a dataset import (`source: import`) and is not a mere suggestion (`state` is not `proposed`) |
| Item | its class is locked, or any of its boxes is locked, or its box set is validated with `region_verifier` of `human` or `import` |

An import with `label_trust: suggestion` writes unvalidated labels and
`proposed` boxes, which the machine pipeline may still replace.

A machine reading of an accepted stored box (`POST region_text/reread`) is a write to the box's text
aspect only: it changes neither the box (geometry, state, class) nor a typed reading, so it is
allowed on a locked box. The fold ranks a typed reading above any machine reading, and the re-read
skips a box with one.

Automated writers that honor the rule: the detection worker (classification
gate, bulk writer and box merge), `POST /vlm/label_batch`, re-ingest, region
clustering and false-positive pulls, `POST /reprocess` (reported as
`locked_skipped`), the VLM stages of the auto-label pipeline, dataset import
and combine.

On the wire:

- `label_locked` on every item is the evaluation for the whole item. A client
  reads it instead of recomputing it.
- `locked` on every `region_boxes[]` element is the evaluation for that box.
- A dataset import reports labels it refused as `label_conflicts_locked`. A
  combine flags a conflicting box with `combine_conflict` and keeps the
  priority label.
- Human routes are not blocked by the rule. A human can always overwrite a
  human, imported or machine label, and can undo it.

## Class identity

A class is identified by its name inside one project. The integer id belongs
to a project's registry and never crosses a project boundary or a file format
unchanged.

| Hop | How the class is matched |
|---|---|
| Dataset import | the dataset's class names are mapped (`map`, `create`, `skip`, `region`) onto the project's registry by name, never by index. Two datasets with the same names in a different order land on the same classes |
| Combine | each source class is mapped by name onto a target class. The target owns its ids. Class ids, class-id history and cluster ids of a source do not cross |
| Export | the dataset uses a dense `export_id` (0 to n-1) assigned in registry order. `class_split_counts` and `class_registry.json` map `export_id` to `class_id` and `class_name`. `data.yaml` `names:` lists the names |
| Training | every run records `class_remap.json` (original id to trained id) |
| Promote | `labels.txt` is written from the remap, so line `i` is the name of trained class `i`. Without a resolvable remap, promote is refused (`class_remap_missing`) |
| Another project using a promoted model | the model's class names are matched by name onto that project's registry (`GET /models/{model_name}/class_mapping`); unmatched names are reported, never guessed |
| Bake-off | a model's classes map onto the eval dataset's classes by name or an explicit map; unmapped and uncovered classes are reported |

Rules that follow from this:

- Class names match `^[a-z0-9_]+$` and are unique among active classes.
- Renaming a class changes its name everywhere the next time the name is
  read. A merge records the relabel; a restore of a merged class is refused.
- `ClassEntry.kind` is `region` for the class named like the active region
  profile's `region_class_name`. That class labels a sub-box, not a whole
  item.
- `tests/integration/test_class_identity_e2e.py` and
  `tests/integration/test_class_identity_combine.py` assert the
  `(class_id, class_name)` pairing at every hop from import or combine through
  export, remap, promote and predict.

## Example: car to wheel

The public example detects wheels on cars. All data is public: COCO car
images. `examples/region_profiles/vehicle_wheel.json` is a text-free region
profile (no detector leg, a segmenter text prompt `wheel`, `parent_classes`
of `car`, `max_regions_per_item: 4`, `text_reader: none`).
`examples/prompt_packs/vehicle_wheel.json` is the matching prompt pack.
`examples/bakeoff/vehicle_wheel/profile.json` is the bake-off profile.
Fetch the images with `make sample-coco-cars`.

The walk, in order (it is what `scripts/examples/wheel_example_live.py`
runs against a live stack, and what
`tests/integration/test_wheel_example_e2e.py` runs offline with fakes at the
database, frame-engine, segmenter and VLM boundaries):

| Step | Call |
|---|---|
| Create the project | `POST /curation/projects` with `{slug, display_name}` |
| Create the classes | `POST /classes` for `car` and `wheel` |
| Add the profile and pack | `POST /region_profiles` and `POST /prompt_packs` with the example bodies |
| Activate them | `POST /region_profiles/{name}/activate` and `POST /prompt_packs/{name}/activate` |
| Activate a VLM endpoint (optional) | `POST /vlm/endpoints/{name}/activate` |
| Ingest | `POST /ingest/batch` |
| Wait for the region worker | poll `GET /ingest/region_drain` until `drained` |
| Review | `GET /review/{tab}` with the `regions` tab, then `PATCH /crops/{crop_id}/regions/{box_id}` or `PUT /crops/{crop_id}/regions` |
| Export wheels cropped to their car | `POST /export/single_class` with `box_source: region`, `region_class_name: wheel`, `image_mode: item_crop` |

> Screenshot pending: Cropwright (the wheel review screen with several region boxes on one car)

## Breaking wire changes

v0.4.0 is a fresh wire. Deployments re-ingest; there is no data migration.
The table lists renamed or restructured wire surfaces.

| Surface | Now |
|---|---|
| Per-box item scalars (box geometry, score, detector, text, cluster, thumbnail, parent-frame box) | elements of `region_boxes[]`: `bbox_norm`, `score`, `detector`, `text*`, `cluster_*`, `thumbnail_url`, `bbox_in_parent`. The item carries only `region_*` set-level fields |
| Region attributes with a domain prefix | `region_<attr>`, fixed names independent of storage names |
| Vendor-named VLM and classifier fields, `class_source` and `label_source` values, review tab and history writer ids | `vlm_*` and `classifier_*`; ingest-profile-derived source ids (`{primary}_proposal`, `{secondary}_model`) |
| Domain-named statuses | `no_region_box`, `no_region_visible` |
| Single-box region writes | `PUT /crops/{crop_id}/regions`, `PATCH /crops/{crop_id}/regions/{box_id}`, `POST /regions/batch_box_state` |
| Labeled-dataset import through ingest | `/datasets/*`. `IngestBatchItem` is `{path, source}` and `BatchIngestSummaryResponse` has no label-import counters |
| Requeue, clear-detection and retry paths | `POST /reprocess` |
| One configured VLM | the endpoint registry, a per-project `vlm` axis and per-run `?vlm=`. `GET /models/status` VLM rows have `kind: vlm` |
| `region_bbox_correct`, `region_confidence`, `region_text` as item keys | box keys `bbox_correct`, `confidence`, `text` (the VLM reply keys keep their protocol names) |
| Region clustering counts | `n_boxes`, `n_boxes_changed`, `n_items_written`, `n_boxes_updated`, `n_items`, `n_items_updated`, `n_boxes_scanned`, `n_boxes_moved`; cluster cards add `size` (items) and `box_count` |
| Ingest response region count | `n_regions` |
| `GET /stats/dataset` | `labeled.by_classifier`, `regions` block (was domain-named), `unlabeled.by_proposal`, `unlabeled.vlm_no_class`, `validated_by_import`, `labeled.by_import`, `regions.by_import` |
| Training status metric pair | `last_epoch_metric` and `best_checkpoint_metric` |
| Class merge dry run | `validations_carried_over` (a merge keeps `class_validated`) |
| `GET /clusters` | `representatives` filled only for the `offset`/`limit` window |
| `GET /crops` | `classifier_conf_lt`, `limit`, `sort`, `conf_min`, `conf_max`, `k`, `item_text`, `import_id`, `dataset_split`, `on_negative_frame`, `proposed_by_import` |
| `GET /health` (under a project) | `vlm` (the active endpoint), `region_profile`, `mlflow_public_url` |
| Environment variables | VLM and segmenter connection variables are `OP_VLM_*` and `OP_SEGMENTER_*`; retired names are listed in `src/config/retired_env.py` |
| Item key count | The list in `contracts/json/item_wire.json` is authoritative (123 keys at this writing) |

## Notes for consumers

- This document and the OpenAPI file are the shared contract. No wire change
  ships without a matching change here. `tests/curation/test_wire_contract.py`
  pins the item key set. `scripts/docs/check_docs_vs_code.py` checks that every
  route written in the docs exists.
- Gate optional UI on `GET /methods`, `GET /review/tabs` and
  `GET /regions/vocabulary`. They serve labels, options and defaults, so a
  client does not hardcode vocabulary.
- A backend outage is `503`. An empty list always means no matching data.
- Not on the wire: database column names, the internal tracking
  host, API keys, and filesystem paths of training artifacts.

## Selection summary

`POST /selection/summary` takes an `ItemSelection` (`crop_ids` xor `filter`) and answers what a bulk
action on it would touch: `detections`, `images`, `clusters`, `locked` (items a bulk write skips),
`in_holdout`, `by_class` (ten largest, then `unlabeled` and `other`), `taken_from`, `taken_to`,
`located` (images with a served position), `join_truncated` and the sentence `summary_text`. One
aggregation on the items index; a selection above the bulk cap (20,000) is refused with `422`.

## Next steps

`GET /next_steps` serves the curation loop in order: `steps[]` (`id`, `label`, `detail`, `done`,
`section`, `query`), `next` (the first step that is not done) and `workspace_default_view`
(`clusters` when an item clustering serves, else `gallery`). The default view is decided only
here. After a model is promoted, `probe` (run the model over the items, from the Train page)
comes first; once items are scored, `review_disagreements` carries the Disagreements queue count and is
done when the queue is empty. `train` is done when a run finished and its latest finished run trained
every class with enough trainable crops.

## Library wire models: organise

The gallery's wire models are written before its routes. The organise phase and every photo model
the other phases share are in `src/schemas/curation/library_organise.py`: `LibraryFilter` (with the
person terms), `LibrarySelection` (`image_ids`, `filter` with its `buckets`, or both at once: the
union of the named photos and the photos the filter keeps; at least one; never an exclusion list),
`LibraryOpResponse`, `PhotoTile`, `PhotoDetail` (with `people`, `files` and `faces`), `LibrarySummary`,
`TimelinePhotos`, the album, smart-album, trash, place, search and facet models, and `KeptForModels`.
A list answer carries `next_cursor`, `total`, `total_capped` and `total_unknown`; a write that
carries `expected_revision` keeps it; no field names the search service, a projection or a drain; an
integer key never appears. Every model has one example, which the frontend stubs use as data.
`scripts/codegen/export_api_contracts.py` writes them to `contracts/openapi/library_models.json`
(an OpenAPI document with no paths; answers with every field required, requests with defaults
optional). Run `make contracts` after a change.

## Library routes: timeline, rules, smart albums, facets

Every route is under `{L}` = `/curation/projects/{project}/library` and answers `409
project_not_library` on a workspace project. A list route takes `LibraryFilter` as query parameters
(repeated keys for a list) and builds its photos through one builder (`src/services/library/query.py`);
a filter field whose family has not landed answers `400`. Totals follow the totals rule: exact from
the month summary when the filter is a visibility list only, else counted to 10,000
(`total_capped`) or `total_unknown` when the count runs over its budget. A smart album is a stored
`library_rule/1` (`all`, `any`, `none`) evaluated in the default list; `LibraryFilter.smart_album`
inlines its rule.

`LibraryFilter.rule` is a `library_rule/1` as a JSON string, so every list can combine terms with all, any and none. It is
parsed and checked as a smart album's rule is (3 levels of groups, 50 conditions, no meaning search) and ANDed with the
flat terms inside the one builder; a fault answers `400` with the JSON path, a string that is not a rule `422`.
A saved search's `meaning` is a rule field only a `saved_search` may hold (one, directly in a rule that matches `all`; `422
rule_invalid` elsewhere); it is never compiled to SQL. `GET {L}/search?smart_album=<saved search id>` runs it: its words or
example photo are searched on the library's encoder, its other conditions are the list's `rule`, and a `rule` or filter
of the caller is ANDed (typed words beside it are `400`). When its example photo was erased `query_echo` says so and the
search runs without it. Every other list that is given such an id as `smart_album` answers `400` "open this saved search
from search"; the smart album list serves it with `count_unknown` and no cover. `GET {L}/rules/schema` does not list
`meaning`: only `POST {L}/search/save` makes one.
`GET {L}/search` with words in a language the library's `search_languages` chooses (Spanish, French, German, Portuguese or
Chinese; the settings fields `search_languages`, `search_language_options` and `search_translation`) runs the understand step
on the words first and sends only the words the parser left to the active vision endpoint, as text, to be translated to English
(a bounded awaited call of 2 seconds in the request, one attempt, no job); the English is what the text tower encodes, the typed
words stay the words list. A person, place, album, keyword, camera or date the parser resolved is not sent; words it did not
resolve are sent as typed. `query_echo` carries the served sentence about the translation after the words, and after a saved
search's own note when there is one; no search wire field is added. English search, and search with no language chosen, call
no model.
`LibraryFilter.size_min_bytes` and `size_max_bytes` keep the photos whose stored file is at least and at most that many
bytes (`photos.size_bytes`, both ends included; a minimum above the maximum is `422`).

| Method | Path | Request | Response | Errors |
|---|---|---|---|---|
| GET | `{L}/timeline/buckets` | `TimelineBucketsQuery` (`granularity`, `LibraryFilter`) | `TimelineBuckets` (newest first; `undated` last when it holds a photo; `revision` changes exactly when a count does) | `400` |
| GET | `{L}/timeline/photos` | `TimelinePhotosQuery` (`bucket`, `order`, `cursor`, `limit` at most 500, `LibraryFilter`) | `TimelinePhotos` | `400` (a cursor of another order) |
| GET | `{L}/timeline/locate` | `TimelineLocateQuery` (`date` or `image_id`, `granularity`, `LibraryFilter`) | `TimelineLocate` | `404` (a photo the list leaves out), `400` |
| GET | `{L}/photos/{image_id}/neighbours` | `NeighboursQuery` (`context`: `timeline` or `smart_album:<smart_album_id>`, `reach` 1-25, `LibraryFilter`) | `PhotoNeighbours` (`before`, `after`: ids nearest first) | `404`, `400` (an unknown context) |
| GET | `{L}/folders` | `path` (a folder as an earlier answer served it; empty for the top level), `cursor` | `Folders` (the subfolders of `path` in byte order, at most 500 a page, paged by the last name; each node `name`, `path` (ends in `/`, pass it as `path` or as the filter field `folder`), `count` (stored photos in it and below, stopped at 10,000 with `count_capped`, `count_unknown` when the page's counts ran over their budget) and `has_children`; the top level lists each folder source by its name and one node `Uploads`; an opened folder also serves `count_in_timeline` (what the timeline shows under the view rules) and a `timeline_note` when it differs) | `404 not_found` (a path under no folder source and not the uploads), `400 cursor_invalid` |
| GET | `{L}/rules/schema` | | `RuleSchema` (`library_rule/1`, the served fields with `value_kind`, operators and `value_source_url`, `max_depth` 3, `max_conditions` 50) | |
| GET | `{L}/rules/presets` | | `RulePresets` (`presets`: `preset_id`, `title`, `help`, `rule`; five ready-made rules: no place, no album, on this day, screenshots, favourites without a keyword; a ready-made rule whose field the served schema lacks is left out; saving one is `POST {L}/smart_albums`) | |
| POST | `{L}/search/save` | `SearchSaveRequest` (`title`, `q` or `example_image_id`, `filter`) | `201 SmartAlbum`: a `saved_search` whose rule holds the filter as conditions and a `meaning` condition (`matches` the words, `like_photo` the example photo's `image_id`); with neither words nor an example, a plain `smart_album`. The search runs again when opened, on the library's encoder of that day | `400` (words and an example together, nothing to keep, a filter term the grammar cannot say, named), `404 not_found` (the example photo), `422 rule_invalid` |
| GET | `{L}/smart_albums` | `PageQuery` | `SmartAlbums` (oldest first; each `count`, `count_capped`, `count_unknown` and `cover_url` from one statement per page; on a timeout every row is `count_unknown` with no cover) | `400` (a cursor this list did not serve) |
| POST | `{L}/smart_albums` | `SmartAlbumWrite` | `201 SmartAlbum` (revision 1) | `422 rule_invalid` (`detail` is a `RuleInvalidDetail` with the JSON path) |
| POST | `{L}/smart_albums/preview` | `RulePreviewRequest` | `RulePreview` (`count` by the totals rule, `count_unknown` on a timeout, the first page of tiles; a rule holding a `meaning` is previewed through the search route's own list); a read (`x-op-read-only`) | `422 rule_invalid` |
| GET | `{L}/smart_albums/{smart_album_id}` | | `SmartAlbum` | `404 not_found` |
| GET | `{L}/smart_albums/{smart_album_id}/photos` | `TimelinePhotosQuery` | `TimelinePhotos` (the timeline with the album's `smart_album` filter) | `400` (the filter names another smart album) |
| PUT | `{L}/smart_albums/{smart_album_id}` | `SmartAlbumWrite` | `SmartAlbum` (revision + 1) | `404 not_found`, `422 rule_invalid` |
| DELETE | `{L}/smart_albums/{smart_album_id}` | | `204` (no undo; the screen asks once) | `404 not_found` |
| GET | `{L}/facets` | `FacetsQuery` (`fields` repeated, `limit` 1 to 100 values per field, `LibraryFilter`) | `Facets` (per field its values, the photos each leaves, most first, ties by value; a value is what the filter field takes; `year`, `class_name`, `camera_model`, `lens_model`, `keyword`) | `400` (`place_country` and `person` until their families land) |

## Library routes: marks, trash, operations

All under `{L}`; a workspace project answers `409 project_not_library`. One request is one operation:
a selection (`LibrarySelection`: named photos, a filter with its buckets, or both) is resolved to photo
keys by the one resolver, and the act writes one claim per photo whose value differs, so a photo already
at the asked value is skipped, a request that changes nothing records no operation (`op_id` null) and an
undo never reverts a later edit. Up to 200 photos run in the request; more open the operation as
`writing` and start job `library_bulk_op` (the answer carries `job_id` and `n_photos`; `changes` is `{}`
until the job ends), which a kill leaves resumable from its saved cursor. Operations of the library kinds
keep their own history, apart from labelling's (the newest 1,000 multi-photo and 5,000 one-photo
operations).

| Method | Path | Request | Response | Errors |
|---|---|---|---|---|
| POST | `{L}/photos/annotations` | `AnnotationsRequest` (`selection`, `set` with `favourite`, `pick`, `archived`, `hidden`; a field sent as null is not asked; `dry_run`) | `LibraryOpResponse` (`n_photos` changed, `changes` per field, `op_id`, `job_id`) | `400`, `422` (an empty `set`) |
| POST | `{L}/photos/trash` | `TrashRequest` (`selection`, `dry_run`) | `LibraryOpResponse` | `400` |
| POST | `{L}/photos/restore` | `TrashRequest` | `LibraryOpResponse` | `400` |
| GET | `{L}/trash` | `TrashQuery` (`PageQuery` and `kind`: `photo` (default) or `track`; a video is a photo and is listed with the photos) | `TrashPage` (newest trashed first; each tile has `trashed_at` and `days_left`, and a photo tile its `media_kind`; `retention_days` 30; only the asked kind's list is filled; `n_tracks` counts the other tab) | `400` (a cursor this list did not serve) |
| POST | `{L}/trash/empty` | `TrashEmptyRequest` (`dry_run`; `confirm_count` is required unless a dry run; it is the photos (videos among them) plus the GPS tracks) | `TrashEmptyResponse` (`n_photos`, `n_items`, `n_faces`, `n_videos` (counted apart from `n_photos`), `n_tracks`, `n_track_points` of the trash up to a watermark on the database clock, `kept_for_models` for photos only, `job_id` null on a dry run) | `409 job_busy`, `409` (`The trash changed: 2 photos, 1 video and 1 GPS track are in it now.`: re-count and ask again) |
| GET | `{L}/operations` | `OperationsQuery` (`PageQuery`, `kinds` repeated: only those kinds, each one of the listed library kinds, `422` for any other; `mine`: only the operations the caller wrote a claim for, by the claim's `actor_user_key`; an operation that wrote no claim has no author and is never "mine") | `LibraryOperations` (newest first; each row's `label` is a served sentence; `total` counts the narrowed list; `undo_note` is the served sentence the History panel shows under it) | `400` (a cursor this list did not serve; `mine` from a caller that is no signed-in person) |
| GET | `{L}/operations/{op_id}` | `PageQuery` | `OperationDetail` (the row's `label`, `created_at`, `n_media`, `undone`, and a page of `photos` as grid tiles in photo-key order, `next_cursor`; the photos are the subjects of the operation's claims, so an undone operation still names them; a photo erased since is left out; no face, score or position beyond a tile's badges) | `400` (a cursor of another operation), `404` (an operation of another project, a labelling operation or a locked-folder move) |
| POST | `{L}/operations/{op_id}/undo` | | `MetadataOpResponse` (`n_media` photos changed back; `0` for an operation already undone; `job_id` above 200 photos) | `404` (another kind or project), `409` (the operation is still being written) |

Emptying the trash is the erasure runner's: job `library_trash_empty` erases the photos trashed up to
the watermark (a photo trashed after the person looked stays), their derived files and the copies in
other projects, except those a trained model of that project saw (`kept_for_models` says how many and
where). A source folder is never touched. The daily tick `op.periodic.library_trash_expire` starts job
`library_trash_expire` for a library that holds a photo trashed more than `TRASH_RETENTION_DAYS` (30)
ago; both jobs share the group `library_trash`, so one runs per library.

## Library routes: the encoder

Each library chooses its encoder, `pe` or `mobileclip` (the `encoder` library setting; the
install's `OP_CORE_ENCODER` until it chooses; the built-in `core` library always follows the
install); a workspace is always PE. A library whose vectors are of the other encoder is refused by
its writers until its re-embed finishes, and `{L}` below is `/curation/projects/{project}/library`.

| Method | Path | Request | Response | Errors |
|---|---|---|---|---|
| GET | `{L}/encoder` | | `LibraryEncoder` (`encoder`, `label`, `model` as `key@version` of the vectors, `chosen_encoder`, `chosen_label`, `install_encoder`, `install_label`, `options`: each encoder with `label` and `built` (null when the frame engine cannot be asked), `revision` of the library settings, `state`: `ready`, `switch_needed`, `re_embedding` or `failed` against the chosen encoder, `reason` a served sentence, `progress` while re-embedding, `job_ids`) | `409 project_not_library` |
| PUT | `{L}/encoder` | `LibraryEncoderChoice` (`encoder`, `expected_revision`); optional `Idempotency-Key`; the library's owner only | `202 LibraryEncoder` when the switch queued builds, `200` when there was nothing to queue | `404` for anyone but the owner, `409 encoder_fixed` (`core`), `409 encoder_not_built` (the install has not built the encoder's models; the sentence names them and the install command), `409 revision_conflict`, `503 embedding_model_unavailable` (the frame engine cannot be asked or the models cannot load), and the refusals of `re_embed` |
| POST | `{L}/encoder/re_embed` | `Idempotency-Key` header (8 to 190 characters; one build takes it with `:frame`, `:item` or `:box` appended) | `202 LibraryEncoder` when builds were queued, `200 LibraryEncoder` when there is nothing to queue (the library is on its chosen encoder, or its builds are running) | `409 project_not_library`, `409 embedding_capacity_unknown`, `409 embedding_space_state` (the old vectors of a space of the encoder are still being cleared; start the re-embed again when that finishes), `422 embedding_model_unavailable`, `503 embedding_model_loading` (the frame engine is still loading the install's encoder; `Retry-After`: ask again) |

The re-embed registers (or builds again) the encoder's three spaces and queues one `embedding_reindex`
build each. A space the library held and retired (a switch back to an earlier encoder) is built again
from nothing: same row, emptied table, full build. When all three are ready, each run finished after
visiting every photo, box and object with none failed, and no subject lacks a vector, one fenced
transaction makes them primary (one `config_epoch` bump) and retires the old three; their clear runs
are queued, and stacks and clusters are rebuilt on the new vectors. A repeat of the clear runs is
queued by the next `POST` if one failed. Photos, boxes, faces, places, people and edits are kept; only
vector spaces change. A new attempt after a failed build needs a new `Idempotency-Key`.

## Video on the map (models)

A library video plays beside its GPS route; a marker on the route moves with playback, and a video
the browser cannot play is played from a version the server prepares. The wire models are in
`src/schemas/curation/library_video.py` and exported with the other library models.

- `VideoDetail` is the playable video: display size (the coded size with `rotation_deg` applied),
  `start_utc` (media time 0), `codec_label`, the `file_path` the browser requests, `has_track` and
  `track_id`, and `probe_types`: for each way to play it (`original`, `remux`, `transcode`) the
  `mime` the player gives `canPlayType` or `isTypeSupported` and, when every fact is known, a
  `video` and `audio` part for `MediaCapabilities.decodingInfo` (one codec per content type;
  the five members the W3C `VideoConfiguration` requires, plus the transfer function). A codec string
  that is not known is never guessed: `mime` is then `video/mp4` alone and `video` is null.
- `VideoTrack` is the position over time: `segments` of `VideoTrackPoint` (`t_s` is seconds on the
  video's timeline, the value `currentTime` reports). The marker is interpolated only inside one
  segment. `state` (`ok`, `no_track`, `not_stored`, `no_time`, `outside`), `alignment`
  (`sample_time`, `utc`, `none`), `note` and `gap_note` are served sentences and words; `thinned`
  says points were dropped to stay within the bound.
- `TrackVideos` lists the videos along a track (`VideoAlong`, with `offset_s`), paged by
  `TrackVideosQuery`.
- `PlaybackQuery` carries the probe keys the browser answered yes to (`supported`) and the ones that
  gave no picture (`failed`): each key at most once, at most three. `PlaybackRequest` names a prepared
  mode (`remux` or `transcode`, never `direct`). `PlaybackPlan` answers the mode (`direct`, `remux`,
  `transcode`, `none`), its `state`, the media element to mount, `url`, `ready_s` while preparing,
  `can_retry` and a served `note`.
- `TrackCard.image_id` is the image id of the video a track was read from; null for a GPX track. A video is a library item and its wire id is its `image_id` (the `video_id` of earlier releases is gone).

### Video routes

All under `{L}`; a workspace project answers `409 project_not_library`. An id this library does not hold
(or another project's) is `404 not_found`, never `403`.

| Method | Path | Request | Response | Errors |
|---|---|---|---|---|
| GET | `{L}/videos/{image_id}` | | `VideoDetail` | `404 not_found` |
| GET | `{L}/videos/{image_id}/file` | `Range` header (RFC 9110 section 14) | the original with `Accept-Ranges: bytes`, `ETag`, `Cache-Control: private, max-age=3600`; `206` with `Content-Range` for a range; a request with several ranges is answered for its first range only | `404 not_found`, `404 source_missing` (the file is gone or its `source_state` is not `present`), `416` (`Content-Range: bytes */N`) |
| GET | `{L}/videos/{image_id}/track` | | `VideoTrack` | `404 not_found` |
| GET | `{L}/tracks/{track_id}/videos` | `TrackVideosQuery` (`cursor`, `limit` at most 100) | `TrackVideos` (by `start_utc`; the total is capped at 10,000 and `total_unknown` on a timeout) | `400` (a cursor this list did not serve), `404 not_found` |
| GET | `{L}/videos/{image_id}/playback` | `PlaybackQuery` (`supported`, `failed`: probe keys, at most 3 each) | `PlaybackPlan`: how to play (`direct`, `remux`, `transcode` or `none`), its state, the url once playable, and the served sentence; writes nothing | `404 not_found`, `422` (an unknown key, a key twice, more than 3) |
| POST | `{L}/videos/{image_id}/playback` | `PlaybackRequest` (`mode`: `remux` or `transcode`) | `PlaybackPlan`; starts or joins the preparation (a repeat starts nothing) and records the play; a mode the rules refuse answers the `none` plan | `404 not_found` |
| GET | `{L}/videos/{image_id}/remux` | `Range` header | the remuxed MP4, as the file route | `404 playable_not_ready` until the version is ready, `404 not_found` |
| GET | `{L}/videos/{image_id}/hls/index.m3u8` | | HLS playlist (RFC 8216): `#EXT-X-PLAYLIST-TYPE:VOD`, every segment listed from the first second, `#EXT-X-ENDLIST`; `Cache-Control: no-cache` | `404 playable_not_ready` until the job has written it |
| GET | `{L}/videos/{image_id}/hls/{name}` | `name` is `init.mp4` or `seg_NNNNN.m4s` | the fMP4 file; `Cache-Control: private, max-age=3600` | `503` with `Retry-After: 2` for a part the live job has not written yet, `404 playable_not_ready` once the version is failed, gone or complete without it, `404` for any other name |
| GET | `{L}/videos/{image_id}/face_tracks` | `cursor`, `limit` (1 to 200, default 50) | `VideoFaceTracks`: `image_id`, `tracks[]`, `next_cursor` (`null` on the last page), `note` (the served sentence of where the analysis stands when the first page is empty). Each `VideoFaceTrack`: `track_no` (the track within the video; with `image_id` it names the track), `start_s`, `end_s` (equal for a face seen in one sample), `exemplar_face_id` (its tile is `GET {L}/faces/{face_id}/thumbnail`), `person_id` (the person who holds the exemplar, `assigned` or `confirmed`; `null` otherwise), `state` (`unassigned`, `suggested`, `assigned` or `confirmed`; `null` while the exemplar has not been placed). Every face track, whether a person holds it or not (`GET {L}/videos/{image_id}/people` lists the persons only); ordered by `track_no`, keyset pages. A track whose exemplar is placed or suggested in a hidden person or one a hide rule names is left out, and a video the view leaves out (a hide rule on a person whose exemplar is in it) is `404` | `404 not_found` (unknown, trashed, in the shut locked folder or left out by the view), `400 cursor_invalid`, `422` for a `limit` outside 1 to 200 |

The four file routes (`file`, `remux`, `hls/index.m3u8`, `hls/{name}`) send their bytes in one of two ways. Called
directly, they stream the file with the ranges above. A request that carries `X-Accel-Support: x-accel-redirect` (set
by Cropwright's nginx, which clears a client's own value) gets the same checks and the same refusals, and then `200`
with an empty body, the same `Content-Type`, `Content-Disposition` and `Cache-Control`, and `X-Accel-Redirect:
/_op_store/<key path>` or `/_op_source/<path>`; nginx drops the body and sends the file from its read-only mounts with
its own `ETag`, `Last-Modified` and `Range` handling (one range at most). The path is built from the storage key alone
(`src/domain/accel_paths.py`); a file under a source path alias, which nginx does not mount, is streamed.

`PlaybackPlan` reasons for `mode: none` (`state: unavailable`) are served as the `note`: the original is
missing, the browser cannot play the format, no working video encoder, the media service is not running, the
video is longer than 4 hours (the transcode bound), it is too large for the cache, every way failed. A
transcode is playable while it prepares once `ready_s` is above 0: the player may play up to `ready_s`.

`VideoTrack` carries every sentence the video screen shows beside the route: `note` and `empty_title` for a
video with no route to show, `no_map_title` and `no_map_note` for a library with no map, `source_label` and
`source_caption` (`GPS from the video`, or `GPS from <file name>` for a GPX file) once a route is served, and
`gap_note` for a moment outside every segment.

The rules behind `probe_types` are in `src/domain/video_codec.py` (one copy; the route lane maps them
to the models). `original` is always tested, with the stored `codec_string`; `remux` is offered for
a file with an `hev1` sample entry, audio a browser cannot decode (`lpcm`, `sowt`, `ac-3`) or a `mov`
container, never for ProRes, and its strings read `hvc1` and AAC; `transcode` is offered only when
the server setting `videos` turns graphics-card video preparation on (`PATCH
/curation/admin/settings`), with `OP_MEDIA_CACHE_MAX_GB` above 0 (read in `src/config/media.py`; a bad value
refuses the start).

A project has a `kind`, `workspace` or `library`: `CreateProjectRequest.kind` (default `workspace`) and `ProjectSummary.kind`. It is fixed at create (`PatchProjectRequest` refuses unknown fields, so a `kind` on `PATCH` is a 422). A library route on a workspace project answers `409 project_not_library`. The reverse holds too: a library hides trashed and hidden photos (and its exclusion rules) only on its own `{L}` routes, so every other route under `/projects/{project}` that reads the photos answers a library `409 project_is_library` (`{"detail": {"error": "project_is_library", "message": ..., "project": slug}}`, the shape of `project_not_library`). The routes a library keeps are listed with a reason each in `src/routers/curation/_library_routes.py` (`LIBRARY_OPEN_ROUTES`: health, events, settings, keymap, jobs, location policy, near duplicates, ingest and its profiles, the class registry, the config documents, the model and embedding settings, and the thumbnail and file of an image the library's own URLs point to); a route not listed is refused.

## Library routes: people

`GET {L}/people` lists the people with at least one photo (most photos first, or `sort=name`, or `recent`; hidden people only with `include_hidden`; `q` keeps those whose name has a word beginning with each typed word, ignoring case and accents); its first page starts with the pinned people the filter keeps (at most 50, in pin order whatever the sort), the pages after it never list them again, and `pinned` is on the card; `GET {L}/people/{person_id}` is one person with its face counts and the `revision` a write is checked against; `.../faces` lists the faces the person owns (`assigned` and `confirmed`, or the one `state` asked for) and `.../suggestions` the faces that may be the person, highest score first; `GET {L}/faces/{face_id}/thumbnail` serves a face crop written once by the image engine (`size` 32 to 512). A person's `photo_count` is the number of distinct photos holding one of its faces; a person left with no photo is not listed but stays readable by id. A `person_id` of a person merged into another answers as the person at the end of the chain; a deleted (forgotten) or unknown one is `404 not_found`. The routes are for library projects (`409 project_not_library`).

`PATCH {L}/people/{person_id}` (`name`, `hidden`, `cover_face_id`, `birth_date`, `pinned`, `expected_revision`) names, hides or unhides a person and sets its cover to one of its own faces (`422` for another face); `POST {L}/people/merge` (`person_ids`, `into_person_id`, `expected_revisions` for every person named) merges people into the target, a person already merged into it being left as it is; `POST {L}/people/{person_id}/faces/confirm` and `/reject` say a face is, or is not, the person, and a rejected face is never added back by a grouping run; `POST {L}/people/{person_id}/faces/move` (`into_person_id`) takes faces the person holds, or is suggested, to another person for good. The three name their faces by `face_ids` or by `select` (`source` `faces` with an optional `state`, or `suggestions`; `except_face_ids`), at most 5,000 faces (`422` past it), read on the photos the library's view leaves in; a `dry_run` writes nothing and answers `n_faces`, `n_photos` and `n_skipped` (a yes on a face already confirmed is left), and the write over a `select` sends the `n_faces` seen as `expected_count` (`409 confirm_mismatch` when the list changed). A move or a list is one operation (`face_confirm`) with one undo; `POST {L}/people/{person_id}/split` (`face_ids` the person holds, `new_name`) moves faces to a new person and answers `{person, new_person}`. A stale revision is `409 revision_conflict`; a person whose forget runs is `409 in_use`; an unknown or deleted person or face is `404 not_found`. Each write is one library operation (`person_edit`, `person_merge`, `person_split`, `face_confirm`) undone by `POST {L}/operations/{op_id}/undo`; the acts hold the project's people lock first, so they wait for a running grouping chunk instead of racing it.

`POST {L}/people/{person_id}/forget` (`dry_run`, `confirm_count`) answers `{dry_run, n_faces, n_photos, n_rules, n_memories, kept_for_models, job_id}`: the faces the person owns together with those of the people merged into it, the distinct photos holding them, the smart albums whose rule names any of them, `0` memories until chapter 5, and the empty `kept_for_models` (a person never reaches copies in other projects). Without `dry_run` the `confirm_count` must be the face count (`409 confirm_mismatch`) and the answer carries the `job_id` of the `library_erasure` job (subject `person`) that deletes the faces with their vectors and files and rewrites the rules to `forgotten`; the photos stay. A person under a running forget is `409 in_use`; a forgotten one is `404 not_found`. A person's `person_id` is a hyphenated uuid, as an album's or a keyword's.

`GET {L}/people/review_counts` answers `ReviewCounts`: `unnamed_people`, `review_faces` and `unassigned_faces`, each with `*_capped` (at least this many; the lists' own cap) and `*_unknown` (the count ran over its time budget). The first is the total of `GET {L}/people?named=false`, the second the sum of `suggested_count` over the listed people, the third `faces_unassigned` of the grouping status; `review_person_id` is the first person of the people list (most photos first) that holds a face in the review band, `null` when none. The route is declared before `{person_id}`.

While face recognition is off for the library (the setting `faces_enabled`, or `OP_FACES_ENABLED` for the deployment), the people routes except the grouping status, the forget of a person and the face crop answer `409 faces_off`; the `message` is the served sentence. `POST {L}/people/purge` takes `ForgetRequest` and answers `ForgetResponse`: `dry_run` serves `n_faces` and `n_photos` (`n_rules` and `n_memories` are `0`, `kept_for_models` is empty); `confirm_count` equal to `n_faces` starts the `library_erasure` job of subject `faces_all` for this project (`job_id`). `409 faces_on` while recognition is on, `409 confirm_mismatch` for another count. The job re-reads the library's switch before every slice and ends cleanly (`stopped: faces_on`, no finished-purge audit row) if it is on again; `PATCH {L}/settings` with `faces_enabled: true` answers `409 in_use` while the library's purge job is active.

### Library search (lane L-A6)

`GET {L}/search` (query `SearchQuery`: `q` or `example_image_id`, never both, the library filter, `cursor`, `limit`) answers
`LibrarySearch`. The words go to `photo_search` (`websearch_to_tsquery('simple', ...)`, a quoted phrase matches in sequence), the
meaning to the frame vector space with the library filter inside the vector search; the two ranked lists are fused by reciprocal
rank (constant 60). A vector hit below the search floor of the library's frame model (`src/domain/search_floor.py`) is dropped; a
model with no floor drops nothing and the words list is never cut. Each list is read to 500 photos, so a page cursor holds the rank
reached and the total is `total_capped` when a list stopped at that bound. A `score` is the cosine of the meaning list, `0.0` for a
photo only the words found. With neither `q` nor `example_image_id` the answer is an empty page (the filter is still checked).
`GET {L}/search/suggest` (`SuggestQuery`) answers `SearchSuggest`: places the library holds, keywords, albums, classes and the
typed words as a `text` item, each with the filter to apply; people are a slot of lane L-P2.
`GET {L}/search/understand` (`UnderstandQuery`: `q` of 1 to 500 characters, `drop`, `pick` and `apply`, each at most 20 chip ids) answers
`Understood`: `chips` (`QueryChip`: `chip_id`, `kind`, a served `label`, the words as `typed`, its own `filter`, `source`, `applied`,
`alternatives`), the leftover `words`, the search `query` (the sentence as typed without the typed words of the applied chips, or null),
the merged `filter` of the applied chips (person, class and keyword are all-of; place and camera any-of;
a date or an album one value; rule chips ANDed), `unsure` and a served `note`. Person, place, date, camera and album chips are applied;
keyword and class chips, an any-of rule of those only, and a meaning are offered (`applied` false, no term in `filter`) until `apply` names them; a negation (a `none` rule) is always applied.
Rules and reads only: no model, no job. The photos are `GET {L}/search` with the served `query` as `q` and the served `filter`. See [Search in a sentence](../CURATION.md#search-in-a-sentence).
`POST {L}/search/ask` (`AskRequest`: `question` of 1 to 300 characters) starts the job `library_search_ask` (queue
`interactive`, `max_queue_wait_s` 60, soft 30 s, hard 45 s) and answers a `JobRefWire`; `GET {L}/search/ask/{job_id}` answers
`AskAnswer` (`state` `running`, `done`, `off` or `failed`; `understood`, an `Understood`, when done; a served `note`;
`model_label`, always null). The question is read by rules, never by a model: the question words file
(`examples/understand/question_words/en.json`) gives the chips of kind `favourite`, `text` (a quoted phrase, `filter.text`
exact), `media` (`media_kind`) and `colour`, then the sentence parser reads the rest. With the library setting `questions`
`off` the state is `off`. The result is cleared by the reaper after an hour (`retention.SHORT_RESULT_KINDS`). See
[Questions in your own words](../CURATION.md#questions-in-your-own-words).
`POST {L}/photos/{image_id}/lookup` starts the job `library_lookup` (queue `interactive`, `max_queue_wait_s` 60, soft 120 s, hard
150 s, one active look-up per `image_id`) and answers a `JobRefWire`; `GET {L}/photos/{image_id}/lookup/{job_id}` answers
`LookUpAnswer` (`state`, `answer` of at most 400 characters or null, a served `caveat`, `model_label`). The picture goes only to
an endpoint on this host (`on_this_host`: locality `compose` or `host`, or a loopback literal): otherwise `409
vlm_external_not_acknowledged` with a served `message`, and `LibrarySettings.lookup_available` is false; `409 vlm_not_configured`
with no active endpoint; `404` for a photo that is unknown, trashed or under a hide rule; `409 job_busy` with `active_job_id`
for a second press. The answer is the job's `result`, cleared by the reaper after an hour (`retention.SHORT_RESULT_KINDS`), and is
in no claim, search copy, sidecar, event payload, exception message or log line. See [What is this?](../CURATION.md#what-is-this).

### Library map (lane L-A6)

`GET {L}/map` answers `MapMeta` and `GET {L}/map/cells` (query `LibraryMapCellsQuery`: the library filter, `zoom`, `bbox`) answers the
GeoJSON `MapCellCollection` (`application/geo+json`), as the workspace map does, but from `photo_state`: the position after the
edits and geotags, with the library filter (the families and the visibility list). Under `location_policy` `drop` nothing is served;
under `store_coarse` cells are no finer than about 1 km and the viewport is rounded outward. A workspace project answers
`409 project_not_library`. In `MapMeta` the library map is `available` when a photo or a visible GPS track (a video's own or a
GPX file's) has a stored position, so a library of tracked videos and no located photo still has its map; `bounds` covers the
photos and the tracks, and `n_located` and `n_without_location` count photos only.

`GET {L}/map/routes` (query `LibraryMapRoutesQuery`: `bbox`, `from`, `to`) answers the GeoJSON `MapRouteCollection`
(`application/geo+json`): the stored simplified line of each visible track in view as a `LineString` (`properties.kind`
`track`), newest first, and for each video that has a track a `Point` at the first position of its line (`kind` `video`,
`image_id` the video, whose page `/library/videos/<image id>` plays it beside its route). A box that meets the track's box
selects it (`west > east` crosses the antimeridian). At most 500 tracks; `truncated` says there are more. A track an exclusion
rule covers is left out whole; under `drop` nothing is stored and nothing is served. `MapMeta.n_tracks` counts the tracks the
map draws.

## The `core` library routes (lane K1a, chapter 4)

`/search/{image,text,face,object,ocr}` and `/query/{image/{image_id},stats}` keep their paths and wire models
(`src/schemas/search.py`, `src/schemas/query.py`) and read the reserved library `core` (`bind_core`, `src/routers/core_binding.py`):
the frame space for `/search/image` and `/search/text` (the text tower of `OP_CORE_ENCODER`), the face space for `/search/face`, the
item space among the items of the query object's category for `/search/object` (`class_id` and `category` are derived from the stored
class name by `src/domain/object_classes.py`; a class outside vehicles and people is 422 `object_class_not_indexed`), and the word
search over each photo's search copy for `/search/ocr` (`score` is `ts_rank`; `page * top_k` stops at 10,000, then 400).
A hit is a pure cosine cut by `min_score`; there is no search floor. `image_id` is `photos.source_identifier` when the client sent one,
else the 32-hex content id (`ix_photos_source_identifier`, `uq_photos_image_id`). `GET /query/stats` keeps one entry per former index:
counts from the summary views and key indexes, `size_bytes` from `pg_total_relation_size` of the vector tables (the item table is shared by
`visual_search_vehicles` and `visual_search_people` in proportion to their items; `visual_search_ocr` is `core`'s share of `text_lines`).
`DELETE /query/image/{image_id}` makes and claims the `library_erasure` job row in the request, runs the erasure runner's one chunk for
that photo inline under a 20 s budget and finishes the row: `409 job_busy` while another erase of `core` runs, `504 erasure_in_progress`
when the budget ended (the interrupted row is resumed by a worker); an id `core` does not hold answers `success` with nothing deleted.


### Core library ingest (lane K1b)

`POST /ingest` and `POST /ingest/batch` are answered by the Rust front (they are in
`contracts/json/front_routes.json`, not in `contracts/openapi/core.json`) and ingest into the built-in `core` library.
The wire is the one the Python routes had; this section is its record for clients.

**Request.** `POST /ingest` is `multipart/form-data` with one file in `image` and the fields `image_id` (the client's id),
`image_path`, `metadata` (a JSON object as text), `skip_duplicates` and `stages`. `POST /ingest/batch` takes up to 64
files in `images`, `image_ids` and `image_paths` as JSON arrays (one entry per image), `skip_duplicates` and `stages`.
`stages` is a JSON object: a `false` skips that stage, and the stages that need it, for this request; a `true` for a
stage the library's processing choice has off answers 422. With every analysis stage off the photo is stored with no
analysis (a library stores any photo). Faces stay off when `OP_FACES_ENABLED=false`. The switches the routes took
before (`enable_detection`, `enable_clip`, `enable_faces`, `enable_ocr`, `detect_near_duplicates`, `defer_heavy_ops`)
answer 422 naming the `stages` key that replaces each, and so does any other field the routes do not know.

**What is stored where.** The photo is the content: one copy per content hash, so `skip_duplicates=false` is refused
`422 core_duplicates_not_reingested` (erase the photo with `DELETE /query/image/{image_id}` to send it again). A client's
`image_id` is stored as the photo's source identifier and answered back; without one the photo is named by its 32-hex
content id; an id that already names other bytes fails that photo (`image_id_taken`). `metadata` and `image_path` are
stored in the photo's `client_metadata` (`metadata` keys as sent, `image_path` under the key `image_path`) and read back by
`/query/image/{image_id}` and the searches. A `metadata` that is not a JSON object is `400`. Only the extensions the
upload receiver accepts are ingested (the same list as `POST /curation/projects/{project}/ingest/upload`); any other file
fails that photo, fail closed.

**Answer.** `IngestResponse` (`201`; `200` for a duplicate; an error body keeps `201` as before) with `status`
(`success`, `duplicate`, `error`), `image_id`, `imohash`, `num_detections`, `num_faces`, `embedding_norm`, `indexed`
(`global`, `vehicles`, `people`, `faces`), `ocr`, `near_duplicate_candidates`, `existing_image_id`, `existing_image_path`,
`message`, `error`, `errors`, `total_time_ms`, `faces_enabled`. `embedding_norm` is `1.0` when the photo's frame vector was
stored (stored vectors are unit length) and `0.0` otherwise. For a duplicate `existing_image_id` is the stored photo's id and
`existing_image_path` its `image_path`, else its client id, else its content id. `near_duplicate_candidates` lists up to ten
stored photos at or above the project's image dedup cut, nearest first (one statement for all new photos of a request); the
duplicate groups appear when the project's near-duplicate run has grouped them. `/ingest/batch` answers
`BatchIngestResponse`: `status`, `total`, `processed`, `duplicates`, `errors_count`, `indexed`, `near_duplicates`,
`duplicate_details`, `error_details`, `near_duplicate_candidates`, `total_time_ms`, `faces_enabled`.

**Directory.** `POST /ingest/directory?directory=...` starts the bulk-ingest run of the `core` library over a folder under a
source root (`202 {job_id, status, status_url}`; `409 bulk_ingest_busy` while a run is live; `400` for a folder outside the
roots); `GET /ingest/directory/{job_id}` reads the run (`job` and, once finished, `result`); `POST /ingest/directory/{job_id}/cancel`
stops it after the batches in flight. `batch_size` maps to the run's batch size. `recursive=false`, `max_images`,
and `skip_duplicates=false` answer
`422 core_directory_parameter_unsupported`: a directory run walks every sub-folder, and a field that is not
honoured is not accepted. A JSON body `{"stages": {...}}` skips stages for the whole run; the removed `enable_*`,
`detect_near_duplicates` and `defer_heavy_ops` parameters answer `422 core_switch_removed`. The job id is the run id of `/curation/projects/core/ingest/bulk/{run_id}`; `result.indexed` is zero
(the run does not count per kind).
## The `core` people, cluster and duplicate routes (lane K2, chapter 4)

`/persons`, `/query/duplicates`, `/faces/search` and `/faces/identify` keep their paths and models and
read the reserved library `core` (`bind_core`). `/persons` is the library's people service: `person_id` is the person's uuid,
`reference_thumbnail` and `thumbnail_b64` are the stored face crop (read, never made; null while none is stored), `DELETE` queues an
erasure and answers `202` with a `job_id`, and `POST /persons/cluster` queues the library's grouping run and takes no parameters.
The core `/clusters` routes (stats, balance and members of the serving run) are deleted: the clusters of the core library are read
through `GET /curation/projects/core/clusters` and `.../clusters/{cluster_uid}`. `/query/duplicates` reads the
dedup groups of the current image-level near-duplicate run, `group_id` being the lineage uuid. Both lists page by a keyset walk with
`page * size` at most 10,000 (`400` above). `/faces/search` and `/faces/identify` search the face space of `core`.

### Trash of videos and GPS tracks (lanes L-V4 and L-VI1b)

A video is a photo (chapter 14), so it has the photo's trash: `POST {L}/photos/trash` and `POST {L}/photos/restore` move it, `GET {L}/trash`
lists it with the photos, and it is erased with them when the trash is emptied or the 30 days run out. Erasing a video removes its rows (frames,
faces, captions, highlight, embedded tracks and points), the vectors of its frames and its derived files, leaves the tombstone of a source-folder
original and never touches the file in a source folder; its prepared playback files go at the next run of the video cache job. A GPX track keeps its own
trash: `POST {L}/tracks/trash` and `POST {L}/tracks/restore` take `MediaTrashRequest` (`ids`: wire ids, 1 to 5,000; `dry_run`) and answer
`MediaTrashResponse` (`n_changed`, `dry_run`, `op_id`). An id of another project, an unknown id and a row already in the asked state are skipped
and not counted. A real call records an operation (`media_trash` or `media_restore`) that `POST {L}/operations/{op_id}/undo` takes back by the
opposite move. A track read from a video follows its video: asking for it alone answers `422 embedded_track`. A trashed track is absent from the
lists, the detail, the covering-track read and the geotag. `POST {L}/trash/empty` erases photos, videos and tracks in one job.

## Create-phase wire models (lane W-C, chapter 5)

`src/schemas/curation/library_create.py` holds the request and answer models of events, the library settings, calendar accounts,
holidays, memories and their slideshow timeline, featured photos, music, renders and things (meanings). They are exported with the other
library models to `contracts/openapi/library_models.json` and `contracts/ts/libraryWire.ts`; no route serves them yet.

| Routes | Request model | Answer model |
|---|---|---|
| `GET {L}/events`, `GET {L}/events/{event_id}`, `POST {L}/events/rebuild` | `EventsQuery`, `EventsRebuildRequest` | `Events`, `Event` (carries `meanings`, at most 10), `JobRefWire` |
| `GET`, `PATCH {L}/settings` | `LibrarySettingsPatch` (`expected_revision`) | `LibrarySettings` (`language`, read-only `language_options`, `home_inferred` and `home_inferred_since`) |
| `GET {L}/holidays` | `HolidaysQuery` | `Holidays` |
| `GET {L}/holiday-countries` | | `HolidayCountries` |
| `GET {L}/holiday-countries/{country}/regions` | | `HolidayRegions` |
| `GET {L}/calendar/accounts`, `POST .../google/start`, `.../google/complete`, `.../{account_id}/reconnect` | `GoogleStartRequest`, `GoogleCompleteRequest` | `CalendarAccounts`, `OAuthStart`, `CalendarAccount` |
| `POST {L}/calendar/accounts/ics`, `.../caldav` | `IcsUrlRequest` (or a file), `CaldavRequest` | `CalendarAccount` |
| `GET {L}/calendar/accounts/{account_id}/caldav` | none | `CaldavConnection` (`server_url`, `username`; never the password): the reconnect form's starting values |
| `DELETE {L}/calendar/accounts/{account_id}`, `GET`, `PATCH .../sources` | `CalendarDisconnectQuery`, `CalendarSourcesPatch` | `CalendarDisconnect`, `CalendarSources` |
| `GET {L}/calendar/albums`, `POST {L}/calendar/albums`, `POST .../calendar/albums/{smart_album_id}/save`, `/dismiss` | `PageQuery`, `CalendarAlbumCreate` | `CalendarAlbums` (the suggestions, newest first, each with its entry, its count and cover through the album's own test), `SmartAlbum`; `404 not_found`, `409 invalid_transition` (a saved album dismissed) |
| `POST {L}/smart_albums/{smart_album_id}/photos`, `.../photos/remove`, `PATCH .../mode` | `SmartAlbumPhotosRequest` (at most 500 ids), `SmartAlbumModePatch` | `SmartAlbum` (`n_added`, `n_removed`); `404 not_found`, `409 invalid_transition` for an album that is not of kind `calendar_album` |
| `GET {L}/calendar/events`, `GET {L}/calendar/matches`, `POST .../matches/{match_id}/accept`, `/reject` | `CalendarEventsQuery` (`from`, `to`), `CalendarMatchesQuery` | `CalendarEvents`, `CalendarMatches`, `CalendarMatchResult` |
| `GET {L}/memories`, `GET`, `PATCH {L}/memories/{memory_id}`, `POST .../photos/remove` | `MemoriesQuery`, `MemoryPatch`, `MemoryPhotosRemoveRequest` | `Memories`, `Memory` (`mood`, `meanings`, `revision`) |
| `POST {L}/memories/build`, `POST {L}/memories/from_prompt` | `MemoriesBuildRequest`, `MemoryFromPromptRequest` | `JobRefWire` |
| `POST {L}/memories/{memory_id}/ready` | none | `Memory` (the person's "Finish now": `stage` `ready`; 404 for an unknown memory) |
| `POST {L}/memories/{memory_id}/refresh` | none | `JobRefWire` of `library_memory_refresh` (404 unknown; `409 job_busy` while a build runs; `409 invalid_transition` when no candidate makes the memory any more) |
| `GET`, `PUT {L}/memories/{memory_id}/timeline` | `MemoryTimelineWrite` | `MemoryTimeline` |
| `GET {L}/featured` | | `Featured` |
| `GET`, `PATCH {L}/memories_ranking`, `POST {L}/memories_ranking/fit` | `RankingPatch` (`state` `on` or `off`, `reset`) | `RankingStatus` (the state and its served label, the reason for `not_enough` and `no_gain`, both AUCs on the held-out choices, the weights in force, the default and the fitted weights, one sentence per kind with five decisions; `PATCH` `on` answers `409 validation_failed` with the served sentence while no fit is offered), `JobRefWire` of `library_memory_ranking_fit`. Not under `{L}/memories/`, where `{memory_id}` would shadow them |
| `GET {L}/today` | | `Today` (`day` is the library's day; `memories`: the picks of the day, else the day before's, each a `MemoryCard` with `surfaced` and the `reason_kind`, served `reason` and `years`; `featured`; `birthdays`; `album_suggestions` at most two; `collecting`, the newest draft; the read writes nothing) |
| `POST {L}/memories/{memory_id}/opened` | none | `204`; sets `opened_at` on the row of the memory picked today, writes nothing for a memory that was not (404 `not_found` for an id that is not a memory id) |
| `GET`, `POST {L}/music`, `DELETE {L}/music/{track_id}`, `GET {L}/music/{track_id}/audio` (the file with byte ranges: `206`, `416`; `409 playable_not_ready` while a starter file is fetched), `GET {L}/memories/{memory_id}/music/suggested` | `MusicTrackUpload` (form fields beside the multipart `file`) | `MusicTracks`, `MusicTrack` (`201`), `204`, the audio file, `MusicSuggested` |
| `POST {L}/memories/{memory_id}/renders` (`202`), `GET {L}/renders/{render_id}`, `GET {L}/renders/{render_id}/file` | `RenderRequest` | `RenderStarted`, `Render` (state `stale` as the rules stand at the read), `video/mp4` with byte ranges; `409 render_not_ready`, and `410 render_stale` (a photo no longer eligible or the file swept; it queues `library_render_sweep`) in the standard `detail` body (`error`, `message`, as `RenderStaleDetail` names them) |
| `GET {L}/queues`, `POST {L}/queues/{queue}/pause`, `POST {L}/queues/{queue}/resume` | none | `Queues` (`queues`: one `QueueState` per queue a person may hold, with `label`, `paused` and `counts` of this library's jobs under the keys of `count_labels`; `stages`: the library stages that can run again, each with its job kind and the photos that wait (`n_missing`); `sentence`). A pause is deployment-wide: it holds the queue for every library, a running job of a pausable kind is asked to pause at its next step (pause reason `queue_paused`; the reaper puts it back when the queue is resumed, and a job a person paused stays paused), any other running job finishes, and the worker's claim and the reaper obey it, so job ids already in the broker are held too. A queue that cannot be held answers `404 not_found` |
| `POST {L}/queues/{queue}/clear_failed`, `POST /curation/projects/{project}/jobs/{job_id}/retry` | `ClearFailedRequest` (`confirm_count`, the count the page showed), none | `Queues` (after the delete: this library's failed jobs of the queue's kinds go through the retention delete narrowed to the project and the kinds; a failed job a run or an import still points at stays; `409 confirm_mismatch` names the count now), `JobRefWire` (`202`: a new job of the same kind and parameters; `409 invalid_transition` for a job that did not fail, `409 job_busy` while its group is active, `404 not_found` for another project's id) |
| `POST {L}/stages/{stage}/run` (`202`) | none (a stage runs for the photos that miss it) | `JobRefWire` of the stage's job (`places`: `library_places`; `meanings`: `library_meanings_build`; `people`: `library_people_assign`). `409 validation_failed` while its queue is paused, `409 job_busy` while its job runs, `404 not_found` for an unknown stage |
| `GET {L}/meanings`, `GET {L}/meanings/status` | `MeaningsQuery` | `MeaningPage`, `MeaningStatus` |
| `GET {L}/photos/{photo_id}/meanings` | `PhotoMeaningsQuery` | `PhotoMeanings` |
| `GET {L}/meanings/{meaning_id}/photos`, `DELETE {L}/meanings/{meaning_id}/photos/{photo_id}` | `MeaningPhotosQuery` | `TimelinePhotos` (`bucket=''`), `LibraryOpResponse` |
| `POST {L}/meanings/build` | `MeaningsBuildRequest` (`photo_ids`, up to 1,000) | `JobRefWire` |

A calendar account answer never carries a secret or a token; a CalDAV password is a write-only `SecretStr`. The timeline document
(`memory_timeline/1`) is one model for the `PUT` and the answer; its pan and zoom keys are `from` and `to`.

The memories routes are served (`src/routers/curation/library_create.py`, services in `src/services/library/memories/`).
`GET {L}/memories` pages on `ix_memory_details_period` (cursor `[period_start, entity_key]`, newest first) and sets `seen_at` on the
cards it serves (not with `mark_seen=false`, which a chooser sends); a memory with no photo the rules let it show is not listed, is not in `total` (counted by one probe of an eligible photo per
memory, up to the cap, so a count never reveals a hidden memory) and answers `404 not_found`. `PATCH` writes one operation
`memory_edit`: `title` an `entity_named` claim, `subtitle` an `entity_described` claim, `state` a `memory_state_set` claim; the
`expected_revision` is the entity revision (`409 revision_conflict`). `POST .../photos/remove` writes one operation
`memory_photos_remove` with a `member_removed` claim for each photo that is in the memory. `POST {L}/memories/build` answers a
`JobRefWire` of `library_memories_build`, `409 memories_disabled` while `memories_enabled` is off. A machine memory is created in
state `suggested`; `memory_details.reasons` is `{"subject": <stable identity of the candidate>, "items": [{label, value}]}`, the key a
rebuild finds the stored memory by (`on_this_day:<date>`, `trip:<entity key>`, `event:<entity key>`, `person:<person key>`,
`period:<month|year>:<first day>`).

The daily pick (`src/services/library/memories/surfacing.py`, rules in `src/domain/memory_surfacing.py`) writes `memory_surfaced`
once per library day under the advisory lock `LIBRARY_TODAY_PICK`: the ready, not dismissed memories with an eligible photo that were not
shown in the last `surfacing.shown_days` are walked in keyset pages of `ix_memory_details_period`, scored from `memory_details.score_terms`
with `anniversary`, `occasion` and `recently_shown` recomputed for the day, and `pick_offers` keeps at most `surfacing.max_new_per_day`, one
per kind, within `surfacing.max_overlap`. `GET {L}/today` (`src/services/library/today.py`) serves the picks of the library's day, else the
day before's, builds each card by keys through the one eligibility function and leaves out a memory that is dismissed, deleted or has no
eligible photo now.

`GET {L}/memories/{memory_id}/timeline` and `PUT {L}/memories/{memory_id}/timeline` are served (`src/routers/curation/library_create.py`).
`GET` answers the stored edit, else a timeline built on read at `revision` 0, without the shots whose photo a memory may not hold now (the
one eligibility of the memories engine: an exclusion rule, a utility photo, the trash, hidden, archived, not processed, too blurry, under
the top of a stack); `404 not_found`. `PUT` is the operation `memory_timeline_edit` (one `memory_timeline_set` claim, undone by the
library's undo); `409 revision_conflict` carries `current_revision` of the timeline itself, `422 validation_failed` names the photos
that are unknown or ineligible. The matched cuts and the blurred fill are encoded in the document as described in `docs/CURATION.md`
(no extra field).

## Plate text: wire models and routes

The models are in `src/schemas/curation/library_plate_text.py` (the privacy models are in `src/schemas/curation/privacy.py`); the routes are workspace routes under
`/curation/projects/{project}/...` (the readings belong to workspace projects, not to a library); `GET plate_text/groups` and `GET plate_text/words` are built, the others are not yet. The
modes are `off` and `raw`. Nothing is read, stored, shown, searched or exported while the effective mode (the lower of the project's
mode and the deployment ceiling `OP_PLATE_TEXT_MAX_MODE`) is `off`; a project with no privacy row reads as `raw`.

| Route | Request | Answer |
|---|---|---|
| `GET privacy` | none | `PrivacySettings`: `plate_mode`, `ceiling`, `effective_mode`, `modes_offered`, `raw_retention_days`, `faces` and `plates` (each `in_app`, `shares`, `exports`: `show`, `blur` or `hide`), `faces_enabled` (a library's own face switch, read only; null for a workspace), `revision` (0, plate mode `raw` and every action `show` while the project has no row) |
| `PUT privacy` | `PrivacyUpdate`: `plate_mode`, `raw_retention_days`, `faces`, `plates` (all six actions named), `expected_revision` (required) | `PrivacySettings`; `409 revision_conflict` and `422 plate_text_mode_above_ceiling` carry `PrivacyErrorDetail`; the first call of a project creates its row |
| `GET plate_text/groups` | `PageQuery` | `PlateTextGroups`: `effective_mode` and the `groups` in folded-text order (a keyset on `ix_box_state_text`; folded `text`, `n_items`, `first_indexed_at`, `last_indexed_at`, a `representative` box with the `same_text_as` that opens the group in the crops list); readings of tier `partial` or `confident` (each box of an opened group carries its `text_tier`); no group while the effective mode is `off` |
| `GET plate_text/words` | none | `PlateTextWords`: `modes`, `matches`, `tiers`, `agreements` and `clearnesses` (how sure a vehicle's best reading is), each a map from an id (`off`, `raw`; `exact`, `fuzzy`, `fragment`; `confident`, `partial`, `none`) to `{label, help}`, and the two sentences of an empty screen, `off_sentence` and `no_photos_sentence`; a screen holds no word of its own |
| `POST region_text/reread` | `RegionTextRereadRequest`: an optional item `filter`; `Idempotency-Key` accepted | `202` `JobRefWire` |
| `POST region_text/vote` | `RegionTextVoteRequest`: an optional item `filter`; `Idempotency-Key` accepted | `202` `JobRefWire` |
| `GET region_text/runs` | `PageQuery` | `RegionTextRuns`: runs with codes and counts, never a reading |

A search adds no model: the crops list takes `region_text`, `region_text_match` and `same_text_as`, and answers `400 plate_text_off` to a text search while the effective mode is `off` for a project whose active region profile has `plate_text` set. The box wire (`region_boxes[]` and a
test-run candidate) gains `text_tier` (`partial` or `none` today: no profile ships a confident cut), `text_frames`, `text_frames_agree` and `text_vote_id` (the last three `null` until a vote fills them), and carries no `text*` field at all while the effective mode is `off` for such a project;
`text_norm` and `text_fold` stay storage-only.

## Library wire models: curate (lane W-B, chapter 5)

The models of exclusions, stacks and assisted culling are in `src/schemas/curation/library_curate.py` (exported to
`contracts/openapi/library_models.json` and `contracts/ts/libraryWire.ts`); the exclusion routes (the search for more photos of a person, the candidates and the decision on them included), the stack routes and the culling routes are served. `{L}` is
`/curation/projects/{project}/library`. A job answer is `JobRefWire`; a list answers `next_cursor`, `total`, `total_capped` and `total_unknown`.

| Route | Request | Response |
|---|---|---|
| `GET {L}/exclusions` | | `ExclusionRules` |
| `POST {L}/exclusions` | `ExclusionRuleCreate` | `ExclusionCreated` (the rule and, for a person rule, the `sweep_job_id` of the search that starts; null for any other rule) |
| `GET`, `PATCH {L}/exclusions/{rule_id}` | `ExclusionRulePatch` (with `expected_revision`) | `ExclusionRule` |
| `DELETE {L}/exclusions/{rule_id}` | | `LibraryOpResponse` |
| `POST {L}/exclusions/preview` | `ExclusionPreviewRequest` | `ExclusionPreview` |
| `GET {L}/exclusions/{rule_id}/coverage` | | `ExclusionCoverage` |
| `POST {L}/exclusions/{rule_id}/sweep` | | `JobRefWire` |
| `GET {L}/exclusions/{rule_id}/candidates` | `PageQuery` | `ExclusionCandidates` |
| `POST {L}/exclusions/{rule_id}/candidates/decide` | `ExclusionDecisionRequest` | `LibraryOpResponse` |
| `POST {L}/exclusions/reset` | `ExclusionResetRequest` | `ExclusionResetResponse` |
| `GET {L}/stacks` | `StacksQuery` (the library filter and the page) | `Stacks` |
| `GET {L}/stacks/{group_id}` | | `Stack` |
| `POST {L}/stacks/{group_id}/top` | `StackTopRequest` (with `expected_revision`) | `Stack` |
| `POST {L}/stacks/{group_id}/keep_top` | `StackKeepTopRequest` (`image_id` keeps a chosen photo instead of the top) | `LibraryOpResponse` |
| `POST {L}/stacks` | `StackMakeRequest` (at least two photos) | `Stack` |
| `DELETE {L}/stacks/{group_id}` | | `LibraryOpResponse` |
| `GET`, `PUT {L}/culling/profile` | `CullingProfilePut` (with `expected_revision`) | `CullingProfile` |
| `GET {L}/culling/suggestions` | `CullingSuggestionsQuery` | `CullingSuggestions` |
| `POST {L}/culling/apply` | `CullingApplyRequest` | `LibraryOpResponse` |

A rule's `subject` is one typed model per `subject_kind`, never free JSON: `PersonSubject` (`person_id`), `ClassSubject` (`class_name`, by
name), `TextSubject`, `DateRangeSubject` (`from`, `to`), `AnnualDateSubject` (`month`, `day`, `span_days`, or `holiday`), `PlaceSubject`
(`country_code`, `admin1`, `locality`, or `bbox`) and `AlbumSubject` (`album_id`); a subject that is not the model of its kind is refused.
A `PATCH` changes only what is sent (`note: null` clears the note). `ExclusionResetRequest` and `POST {L}/trash/empty` work alike: the person
confirms the count they saw unless it is a dry run.

### Exclusion rules: refusals, unknown counts and what the surfaces read

Error codes of the exclusion routes (the `ErrorCode` list of `src/schemas/curation/config_common.py`):

| Status, code | When |
|---|---|
| 422 `validation_failed` | a yearly date given by a holiday the library's country does not have, or with no holiday country set |
| 422 `holiday_place_unsupported` | the library's holiday country or region is not one the holiday data knows (`GET {L}/holidays`, `GET {L}/holiday-countries/{country}/regions` for a country it does not know, a yearly rule by a holiday) |
| 422 `text_rule_invalid` | a text rule whose text has no word to match, or only `-word` terms (create and preview) |
| 422 `location_policy_drop` | a place rule made or turned on while the location policy is `drop` |
| 409 `place_rules_enabled` | the location policy switched to `drop` while an enabled place rule exists |
| 409 `already_undone` | a second undo of one `exclusion_rule_delete` operation (the status is re-read under a row lock) |
| 409 `person_has_exclusion_rules` | core `DELETE /persons/{person_id}`, with or without `delete_faces`, while an enabled rule names the person; forgetting the person removes both |

`ExclusionRule.n_excluded`, `n_waiting`, `ExclusionCoverage.n_excluded`, `n_waiting_faces` and the values of
`ExclusionPreview.by_surface` and `n_waiting` are `int | null`: each is counted from its rule's own index in a
2 second budget and is `null` when it ran over. `ExclusionCoverage.waiting_note` is a served sentence (or
`null`) given for a person rule while `OP_FACES_ENABLED=false`. `ExclusionCoverage.identity_note` and
`ExclusionCreated.identity_note` are a served sentence (or `null`) given for a person rule whose person's best
faces sit near the face model's unrecognisable centre (masked or blurred faces: more look-alike photos to review).

What the other surfaces serve under a hide rule: `GET {L}/people/{person_id}` answers 404 for a person a rule
names and counts its faces in view (the writes of people answer with the page whatever the rules say);
`GET {L}/albums` and `GET {L}/memories` take `q` (at most 80 characters; typed words, each of which must begin a word of
the title, ignoring case and accents; read through the word index; blank means no filter), and their `total` follows it
(`kinds` of the memories stays the whole list's); `GET {L}/albums` leaves out an album a rule names and an album whose members are all hidden, its `total`
likewise, ordered by the stored `member_count`; the search suggestions leave out the classes, keywords and
text a rule names; the core `GET /persons/{person_id}` answers 404 for a hidden person and
`grouping_result.n_persons` leaves hidden persons out; a track (video or GPX) overlapping a hidden date
range or meeting a hidden place is dropped from the track lists; the near-duplicate run statistics
(`dedup_groups`, `grouped_members`, `largest_group`) are the run's own numbers and carry no id. A send to
project applies the rules again when it copies a page and counts the photos they take in
`n_left_out_by_rules`.

### Library filter: stacks and quality

Every library list that takes `LibraryFilter` accepts two more terms. `collapse_stacks` (`true` keeps only the top of each stack of
near-copies and the photos that are in no stack; a stack whose top is trashed, hidden or archived stays open) and `quality` (`low`: photos
below the library's `blur_max`; `ok`: the others) are `null` when not sent. On the timeline routes a `collapse_stacks` left out is `true`
(unless the visibility is `trash`), and `quality` left out is `ok` while the library setting `hide_low_quality` is on; albums, smart albums,
search, the trash and the selection an action resolves never collapse. Both terms are served by the family modules `stacks` and `quality`.

### Stacks and assisted culling: refusals and what a route reads

A stack is a dedup group of the current image-level duplicate run; `group_id` is its `lineage_id`. Every stack and culling list reads
through `query.build`, so a photo a hide rule covers is in no stack, no size and no suggestion. `Stack.revision` is the sum of the
members' state revisions (they only grow), so any claim on any member changes it. `top_source` is `human` when a person picked.
`POST {L}/stacks/{group_id}/top` writes an operation of kind `stack_edit` (the photo picked before gets a `stack_pick_set` claim with no stack
and the new pick is written, in the same operation; the undo is the library's claim walk); `POST {L}/stacks` and `DELETE {L}/stacks/{group_id}` write operations of the same kind (steps `make` and
`unstack`; `DELETE` answers the `op_id`) whose undo withdraws the verdicts, writes the replaced ones again and, while the
current run is the one the edit was made in, restores the groups. `CullingSuggestions.counts` are those of the page and the list is not counted (`total_unknown`); a suggestion's
`reasons` are served sentences with the value measured and the limit. `PUT {L}/culling/profile` starts the job `library_stack_rank`,
which ranks the stored tops of every stack again.

| Status, code | When |
|---|---|
| 409 `revision_conflict` | a top picked against a stale `Stack.revision`, or a profile saved against a stale `expected_revision` (`current_revision` is served) |
| 409 `no_image_run` | `POST {L}/stacks` before the first image-level duplicate run |
| 422 `stack_too_large` | `DELETE {L}/stacks/{group_id}` for a stack of more than 30 photos |
| 422 `validation_failed` | `PUT {L}/culling/profile` with a key or value the profile schema refuses (`reasons` lists them) |
| 422 `invalid_request` | a top that is not a member of the stack, fewer than two photos to stack, or a culling apply over 200 photos |

### Stack badge and excluded photos

`PhotoTile` gains `stack_size` (the photos of the stack, in view, the new `stack` value of `badges` stands for; `null` when the photo is in no
stack). `PhotoDetail` gains `excluded_by`: a list of `ExcludedBy` (`rule_id`, `level`: `show_less`, `block` or `hide`, and the served
`reason_label`), empty when no rule covers the photo.

## Memories and calendar albums, chapter 8

`src/schemas/curation/library_today.py` holds the wire models of chapter 8; three leaves sit beside the models that hold them
(`FactItem` and `MemoryKindCount` in `library_create`, `SourceTrust` in `library_calendar`) because those modules cannot import
`library_today`. They are exported with the other library models. No route serves them yet: each route is added by the lane
named in `chapters/8_lanes/INTERFACE.md` section 8. Every field added to a model that exists has a default, so an answer built
the way chapter 5 built it still validates; the exported answer schema marks every field required.

| Model | Carries | Served by |
|---|---|---|
| `Today`, `TodayMemory`, `TodayBirthday` | the library's day, up to 20 picks with the served reason, this day in earlier years, today's birthdays, at most 2 album suggestions, the newest draft | `GET {L}/today` |
| `CalendarAlbums`, `CalendarAlbumCard`, `CalendarAlbumCreate` | the album of a calendar entry (`state` `suggested`, `saved` or `dismissed`; `mode` `sync` or `add_only`; a count that timed out is `count_unknown`, never 0) | `GET`, `POST {L}/calendar/albums` |
| `SmartAlbumPhotosRequest` (1 to 500 ids), `SmartAlbumModePatch` | adds, removes and the mode of a calendar album | `POST {L}/smart_albums/{id}/photos`, `.../photos/remove`, `PATCH .../mode` |
| `EventPatch`, `MemoryPatch.note` | a note of 1 to 2,000 characters, or `null` to clear it, with `expected_revision` | `PATCH {L}/events/{event_id}`, `PATCH {L}/memories/{memory_id}` |
| `CollectionHit`, `LibrarySearch.collections` | events, trips, albums and memories found by the words of a title or note | `GET {L}/search` |
| `BirthDate`, `Person.birth_date`, `Person.age_years`, `PersonPatch.birth_date`, `PhotoPersonWire.age_years` | `{month, day, year}`; `year` may be `null` (no age); 29 February is allowed; a day the month lacks is 422; the year is 1850 to 2200; `PersonPatch.birth_date: null` clears it | `PATCH {L}/people/{person_id}` |
| `PersonRelationFact`, `GroupFact`, `GroupMemberFact`, `Person.often_with`, `Person.groups` | what the knowledge graph says of a person: up to 6 people most often photographed with them (`person_id`, `name` or `null`, `n_days`, `last_date`), most first, and up to 10 groups they are in (`group_id`, `members` with every live member, `n_days`), most days first; `[]` before the first graph build; a person a block or hide rule keeps out is never listed and a group with one is never served; there is no list of groups | `GET {L}/people/{person_id}` |
| `Memory.about`, `MemoryAboutFact`, `Memory.why` | `about`: up to 12 subjects the memory is about, strongest first, each `{kind, id, label, place}` (`place` is the key the `place` filter takes, set for a place of the library's places list and null for any other subject; `kind` person, group, event, trip, holiday or place; a person by name, a group by its named members, an event or trip by its served title; a subject with no name is left out); `why`: the sentence of the memory's kind, then one sentence from the title table's `why_terms` for each graph term (`first`, `reunion`, `group`, `occasion`) that lifted it; both `[]` for a memory built before the graph; a memory about a person a block or hide rule keeps out, or about a group with one, is left out of every list and answers `404 not_found` by its id on every memory route (page, edits, candidates, timeline, renders, music, prints, title drafts) | `GET {L}/memories/{memory_id}` |
| `MemoryPhotosAddRequest` (1 to 200 ids), `MemoryCandidates`, `MemoryCandidate` | photos of a memory's period that are not in it, with a served `mark` for a utility photo | `POST {L}/memories/{id}/photos`, `GET .../candidates` |
| `PhotosViewedRequest` (1 to 200 ids) | the viewer's beacon: the photos the default view shows are recorded as opened, an unknown, trashed, hidden, archived or excluded id is ignored | `POST {L}/photos/viewed` (204) |
| `RankingStatus`, `RankingPatch` | state `not_enough`, `no_gain`, `offered`, `on` or `off`, with its word in `state_label`; `reset` goes with `off` | `GET`, `PATCH {L}/memories_ranking` |
| `MemoryCard.stage`, `n_new_photos`, `surfaced`; `Memory.note`, `facts`, `n_added`; `Memories.kinds`; `MemoriesQuery.stage` | the lifecycle (`draft` or `ready`), served `kinds` with counts | `GET {L}/memories` |
| `Event.note`, `note_suggestion`, `revision` | the note and the revision `EventPatch` edits against | `GET {L}/events/{event_id}` |
| `LibrarySettings.time_zone`, `time_zone_options`, `LibrarySettingsPatch.time_zone` | the library's day starts in this IANA zone; `null` is UTC | `GET`, `PATCH {L}/settings` |
| `LibrarySettings.faces_available` | whether the deployment runs face recognition (`OP_FACES_ENABLED`); read only, so the people screens say why faces are off before any call | `GET {L}/settings` |
| `CalendarSource.auto_album_min_photos`, `auto_accept_min_score`, `default_auto_album_min_photos`, `default_auto_accept_min_score`, `trust`; the same two and `trust_offer_dismissed` on `CalendarSourceToggle`; `CalendarMatch.decided_by` | in a toggle a switch left out is unchanged and `null` is off (`null` forgets a dismissed offer) | `PATCH {L}/calendar/accounts/{account_id}/sources` |
| `SmartAlbumTakeOut`, `SmartAlbumCandidates` | the take-out answers the album, `n_photos` and the `op_id` that undoes it; the candidates are `MemoryCandidate` tiles (a served `mark`), paged by `next_cursor` | `POST .../smart_albums/{smart_album_id}/photos/remove`, `GET .../smart_albums/{smart_album_id}/candidates` |
| `SmartAlbum.kind` (`calendar_album` added), `state`, `mode`, `calendar_event`, `n_added`, `n_removed` | `SmartAlbumWrite.kind` stays `smart_album` or `saved_search`, so a hand `PUT` of a `calendar_album` is 422 | the smart album routes |

`MemoryKind` gains `rediscover` and `tradition`; `MemoryLifecycleStage` (`draft`, `ready`) is the stage of a memory (the name
`MemoryStage` belongs to a frontend component). The body of the `memories_profile` document gains `lifecycle`
(`quiet_days` 7, `stale_days` 14, `anniversary_years` 1, 2, 5, 10), `rediscover` (`min_age_years` 2, `unseen_days` 365,
`min_photos` 12, `per_year` 60) and `surfacing.year_in_review_from` and `_to` (`MM-DD`, `12-20` and `01-06`); a stored document
without them loads with these defaults.

## Imports, chapter 9 (lane L-IM)

`POST {L}/imports/{kind}/batch` (`kind` `takeout` or `immich`; body `ImportBatchRequest`, 1 to 500 `ImportItem`) answers
`ImportBatchResult`: counts per outcome (`written`, `unchanged`, `kept_person_change`, `refused`, `no_zone`; one item can be
both written and kept, when only some of its fields were kept), at most 50 served `refusals` (`<source_ref>: <sentence>`), the
`op_id` of the operation `library_import` that wrote (null when nothing was written) and a served `sentence`. An item is a
photo (`image_id` of a file already ingested), an album (`title`, the `source_ref` the photos name in `albums`) or a person
(refused: people come in through face regions). A time is `taken_local` with its `offset_minutes`, or `taken_utc`
(an instant; the server uses the offset it holds for the photo); a field left null was not in the source and is neither
compared nor written. The batch is one transaction: the items' rows `library_import_items` are inserted
`ON CONFLICT DO NOTHING` and locked `FOR UPDATE` in key order (a concurrent batch of the same item or album waits on the
unique key), albums get an entity whose id derives from `(source kind, source_ref)`, and the claims are the import actor's
(`import:<kind>`, rank below a person's). Per field the item's stored `fields` hold the SHA-256 of the last value sent; a
field is written when the new hash differs, the library does not already serve the value, and the deciding live claim is the
import's own or none. `GET {L}/imports` (`cursor`, `limit`) answers `Imports`: `ImportedItem`s with served `source_label` and
`subject_label`, newest first on `ix_library_import_items_recent`, and a served `sentence`. Statements:
`src/db/repos/library_imports.py`; plans: `tests/db/test_library9_plans.py` (I1, I2). Undo: `forget_batch` then the claim
walk (`src/services/library/operations.py`).

## Camera clocks (plan 17, lane CQ12)

`GET {L}/cameras` (`cursor`, `limit` up to 200) answers `Cameras`: the camera bodies the library's photos name, each a
`Camera` with its `camera_id` (a UUID: the digest of the body's key, so no serial is on the wire), a served `name`, the last
four characters of the serial (`serial_suffix`), its `segments` with served `words`, and its `revision`. The list is a loose
scan of `ix_photo_capture_camera_digest` with no photo count. `PUT {L}/cameras/{camera_id}/clock` takes `CameraClockEdit`
(the whole clock as `segments`, `expected_revision`, `dry_run`) and answers `CameraClockResult`: a dry run counts the body's
photos and those whose time a person set one by one (`own_time_photos`, which the clock never moves) and writes nothing;
otherwise it writes the operation `camera_clock` and the job `library_camera_clock_apply` in one transaction. 404 for a body
no photo names, 422 for an offset of zero or beyond a year and a day or ranges that overlap, 409 `revision_conflict` with
`current_revision`. `POST {L}/cameras/clock_from_pair` (`ClockPairRequest`) answers `ClockFromPair`: the offset that makes the
second photo agree with the first, written nowhere. The undo (`POST {L}/operations/{op_id}/undo`) writes the earlier segments
back and starts the same job; it is refused with 409 `revision_conflict` once the clock changed again. The job refolds the
body's photos in chunks of 500 by key, opens the events ledger of the photos whose time moved, runs the edited-copy and
RAW-pair passes (`stack_chain.after_time_change`; a stack the move left false is not taken apart, the next full run regroups
it) and starts the events job. The files are never written.

## Clean-up page, chapter 9 (lane L-CU)

`GET {L}/cleanup` answers `Cleanup`: one `CleanupCategory` per kind (`duplicate_files`, `near_copies`, `utility`, `blurry`,
`large_videos`), each with the served `title` and `sentence`, `count` with `count_capped` and `count_unknown`, `bytes`,
`bytes_freed` (keys under `store/`) and `bytes_moved` (keys under `source/`, only with the library setting `quarantine` on),
and the `filter` that opens its list (null for `duplicate_files` and `large_videos`). The photo categories are counted by
the one query builder over the timeline's defaults, so a count equals its list: `near_copies` is the rule field `cleanup`
(a member of a stack of reason `near_copy` whose shown top is another photo), `utility` the rule field `utility` (an active
utility meaning or `photo_state.utility_by_metadata`), `blurry` the filter `quality = low`; each lists with
`collapse_stacks` false. Each read stops at 10,001 rows and runs inside 200 ms (`CATEGORY_BUDGET_MS`); one over it is
`count_unknown`. Statements: `src/db/repos/library_cleanup.py`; plans: `tests/db/test_cleanup_plans.py`.

`GET {L}/cleanup/duplicate_files` (`cursor`, `limit` 1 to 500) answers `DuplicateFiles`: the files of the project's
folder sources whose `image_id` names a photo stored from another file, paged by `(source_id, image_id, file_key)` on
`ix_ingest_source_files_image`, each joined to its photo by `uq_photos_image_id` (`p.image_id = CAST(f.image_id AS uuid)`).
`size_bytes` is the stored photo's. 400 `cursor_refused` for a cursor this list did not serve.

`POST {L}/cleanup/merge` (`CleanupMergeRequest`: `stack_ids` or `all_near_copies`, `dry_run`) answers
`CleanupMergeResult`: `n_stacks`, `n_trashed`, `n_photos`, `changes`, `n_skipped` with the first 100 `skipped` stacks
(`stack_id`, `reason` of `locked`, `model_used`, `in_holdout`, `person_pick`, the served `reason_label`) and the served
`sentence`. Only stacks of reason `near_copy` are merged. The keeper is the stack's shown top; it takes the spares' albums
and keywords (`member_added`), the favourite, the captions joined and a place all located spares agree on within 50 m,
then the spares get `trashed`, all under the operation `cleanup_merge` (`src/services/library/cleanup_merge.py`). Each
stack is one transaction: gallery locks, then the group row `FOR UPDATE SKIP LOCKED` (held elsewhere: `locked`), then the
plan read again. Trained-model use is read in the project transaction (`kept.protected_keys`) and for copies in other
projects through `kept.kept_preview`. More than 200 stacks run as job `library_cleanup_merge` (exclusive group
`library_cleanup_merge`, resumable per page). Undo is the library's claim walk (`POST {L}/operations/{op_id}/undo`).

## Library statistics, chapter 9 (lane L-OP)

`GET {L}/statistics` answers `LibraryStatistics` from the one `library_statistics` row (primary key read; no counting in a
request). `POST {L}/statistics/refresh` answers 202 with a `JobRefWire` of the `library_statistics` job (exclusive group
`library_statistics`); while one runs it answers that running job's id. The job (`src/services/library/statistics.py`) is
started nightly by `op.periodic.library_statistics` (hourly beat at minute 15, the library's local hour 4 or later, advisory
class `LIBRARY_STATISTICS_NIGHTLY` = 91). `photos_by_year` leaves the no-date bucket out; `days` lists only days with photos added.

`GET {L}/outbound` answers `Outbound`: one `OutboundEntry` per spec of `src/domain/outbound.py`, each with `state` and
`state_label`, `scope` and `scope_label` (served words; the screen holds none), the sentence `sends` with its destination,
the `setting` and `where_to_change`. States are read in `src/services/library/outbound.py` from the active VLM endpoint
and its locality (`vlm_url_policy`), the `vlm_titles` library setting, the calendar accounts, `OP_MAP_TILE_URL`,
`OP_STORAGE_URL`, the starter music manifest and `HF_HUB_OFFLINE`.

## Places of interest, chapter 9 (lane L-PL)

`GET {L}/points` answers `PointsStatus`: `sentence`, `offer` (`PointsOffer`: release and decimal sizes), `loaded`
(`PointsLoaded`, null until a set is loaded), `install` (`PointsInstall`: the newest `library_points` job with `state`,
`state_label`, `phase`, `phase_label`, `done`, `total`, `error`; readable also at `GET /jobs/{id}`) and the served
`licence_sentence` and `attribution_sentence`. `POST {L}/points/install` (`PointsInstallRequest` of `countries`) answers 202
with the same status; the job is deployment-wide (one install at a time for every library), so a second start while one runs answers 409 `job_busy` with a served `message` and the `active_job_id`. `PlaceWire.point` is the landmark within 100 m (key
`point:<GERS id>`, Overture's stable feature id, a UUID, never a row number; a filter naming a landmark the loaded set lacks is refused), `PlacesQuery.level` takes `point`, and the `place` filter takes `point:<GERS id>`; `point:` is no level of a
settings or exclusion place key.

## Zip export, chapter 9 (lane L-ZX)

`POST {L}/exports/zip/estimate` (`ZipEstimateRequest` of `parts`) answers `ZipEstimate`: `choices` (`ZipChoice` with `allowed`
and a served `reason`), the photo count (`n_photos_capped` when the walk stopped above 20,000), `size_bytes`, a served
`refusal` and `sentence`. `POST {L}/exports/zip` (`ZipExportRequest`: `parts`, `location`, `sidecars`, `embed_tags`, `raw_sidecars`) answers 202 with a
`JobRefWire` of the `library_zip` job (exclusive group `library_zip`); its id is the export id. 422 `zip_location_not_allowed`,
`zip_too_large` and `zip_empty` carry served sentences. `GET {L}/exports/{export_id}` answers `ZipExport` read from the job row
(the state becomes `expired` past 72 hours or when the file is gone); `GET {L}/exports/{export_id}/file` answers the zip through
the store (404 before it is written, 410 `zip_expired` after). `GET` and `PUT {L}/exports/template` read and save the library's export template (`ExportTemplate`, `ExportTemplatePut`: creator, rights, credit, usage terms and `expected_revision`; 409 `revision_conflict`, 422 `validation_failed`), the config kind `export_template`. The front's internal call `export_copy` makes the copies
(`keep` with tags, `coarse`, `drop` or `strip`; the stored `position` and the `tags` of an entry; `allow_list` makes a share's allow-list copy, which takes no tag) and its `sidecar` call keeps a sidecar under the exports folder; `op.periodic.library_zip_expire` (hourly at minute 45,
advisory class `LIBRARY_ZIP_EXPIRE` = 93) removes files older than 72 hours.

## Health report, chapter 9 (lane L-HR)

`GET {L}/health_report?closed=false&cursor&limit` answers `HealthReport`: the open findings (`closed=true`: also the dismissed and
resolved ones), newest first by keyset on the finding key, with `total` (capped at 10,000, `total_capped`), `last_run_at`,
`stopped_at_limit`, `checked_share_30d` and the sentence. `HealthFinding` gains `kind_label`, the served section title (the
frontend list is gone); `finding_id` is an opaque token, never the table key. `POST {L}/health_report/run` answers 202 with the
`JobRefWire` of the `library_health` job (exclusive group `library_health`); while one runs it answers that job.
`POST {L}/health_report/{finding_id}/dismiss` takes `HealthDismissRequest` (`dismissed`, true hides, false shows again) and answers
the open list; a finding of another library or a token this build did not make is 404. Findings are written by the source scan
(`unknown_file`, `missing_original` in a folder, `root_unmounted`) and by the job (`missing_original` of kept originals,
`checksum_mismatch`, `orphan_derived`) through one upsert on (kind, photo, path); a later run that sees a finding fixed sets
`resolved_at`, and a person's `dismissed_at` is a different fact that stays.
The job is started nightly by `op.periodic.library_health` (hourly beat at minute 45, the library's local hour 2 or later, one
idempotency key a local day, advisory class `LIBRARY_HEALTH_NIGHTLY` = 90 for the tick body only).

## Rules with actions, chapter 9 (lane L-RU)

`GET {L}/automations` answers `Automations`: the rules oldest first (keyset cursor over the library's at most 200 rules)
and, with every page, `triggers` and `actions` (`AutomationOption`: `kind`, `label`, `needs` = `album`, `keyword` or null)
and `max_actions`; the frontend holds no list of them. `PUT {L}/automations/{rule_id}` takes an `Automation` (id and
revision left out) and answers it with both set; an unknown `rule_id` creates the rule under that id, a known one is the
next revision; 422 `rule_invalid` for a filter outside the grammar or one that holds a meaning search, 422 for an album
the library lacks or the Favourites album, 409 at 200 rules or for an id that belongs to something else.
`POST {L}/automations/{rule_id}/preview` takes the same `Automation` and writes nothing (`x-op-read-only`); the count is the
photos that match the filter, have reached the trigger, are not kept out of a created output, trashed, held out or decided
by a person, and that at least one action has not acted on; capped at 10,000 and `n_photos_unknown` over 1.5 s.
`GET {L}/automations/{rule_id}/runs` lists the `automation_run` operations of the rule (`op_id` goes to the library
operations undo). `POST {L}/automations/{rule_id}/run` starts the rule now and answers 202 `JobRefWire` (`kind`
`library_automation`, its `id` is the job's); 404 `not_found` for a rule the library does not hold, 422 `validation_failed`
for a rule that is off, 409 `job_busy` with a served `message` and `active_job_id` while a run of the library's rules
goes on. The run is job `library_automation` (exclusive group `library_automation`, params `rule_id` for a run started
by that route), started by `op.periodic.library_automation` every five minutes (advisory class `LIBRARY_AUTOMATION_TICK`
= 92, held only for the tick). A rule's cursor is `(after_xid, after_key)`: the window walks photos (and, for
`person_confirmed`, `face_confirmed` claims) by `(added_xid, key)` below `pg_snapshot_xmin(pg_current_snapshot())`, so
a row whose transaction commits after a later one is not passed.

## Copy text, chapter 9 (lane L-MP, part 1)

`GET {L}/photos/{image_id}/text` answers `PhotoTextLines`: the photo's whole-photo OCR lines in reading order (`seq`), each with
its `text`, its `box` (x1, y1, x2, y2 as shares of the photo, clamped to 0 to 1), its `polygon` (four points, or null) and the
reader's `score`. At most 128 lines (the engine's `OCR_MAX_LINES`), so the answer is not paged; a photo with no text answers an
empty list; an id the library does not hold is 404. The engine turns the pixels by the EXIF orientation before it reads
(`photos.frame` says which turn), so the stored boxes are already in the displayed photo, the frame the faces' boxes use: they
are served as stored and never turned again. While plate text is off for the library's marked regions
(`texts_admitted`), a line that lies at least half inside a region box is left out (the rule of the purge, applied as a read).
`PhotoDetail.has_text_lines` is true when the photo has a text line a person can pick (a box with area); the info panel's joined
text (`text.ocr`) and the flag come from the same policy-applying read as this route, so a line the route leaves out is in
neither.

## Motion photos and 360 photos, chapter 9 (lane L-MP, part 2)

**Job `library_motion_photos`** (queue `library`, one at a time per library, pausable, resumes after a kill). It starts after each
library photo run (`_start_after_library_run`) and walks the analysis ledger's work list (`photos_needing`, ledger kind
`motion_photo`, analyser `capture_parser`/`motion_photo`) a page of 100 photos at a time, so the job after a run reads only the new
photos and a backfill is the same job. Per page it calls the front's `POST /internal/photo-path/v1/motion_photo` (items `{key,
image_id}`, `max_bytes` 64 MiB). The front reads the container directory with ExifTool and checks the range against the file before
it reads a byte of the clip: the video ends the file, the image ends before it (FFD8 at the start, FFD9 where the directory says the
image ends), the clip is longer than zero and not above the cap, and its first box is an ISO BMFF `ftyp`. The older `MicroVideo`
form (`MicroVideoOffset`, counted from the end of the file) is read only when the file has no `Container:Directory`. A checked clip
is kept at `projects/<key>/derived/thumbs/<image id>/motion.mp4`, inside the folder that erasing the photo removes, and recorded as
the photo's `motion` member file, so `GET {L}/photos/{image_id}/files/motion` serves it like an Apple Live Photo's clip. Samsung's
own trailer and HEIC motion photos are not taken out (`format_not_supported`).

Ledger rows of kind `motion_photo`: `done` with no reason (a clip kept), `done` with reason `not_motion` (the file says nothing about
a video) or `done` with a refusal code (`format_not_supported`, `bad_directory`, `outside_file`, `empty`, `too_large`, `no_ftyp`,
`image_end`, `location_remains`); `failed` for a file the front could not read (the next run asks again) and for a code this build does not know.

A kept clip never carries the camera's position: the front rewrites it with ExifTool (`-Location:all=`, read back) before it keeps
it, and a clip whose place cannot be removed is not kept (`location_remains`).

**Playing a clip.** Every writer of a `motion` member (the source scan, the adoption of a clip registered before its still, this
job and the phone upload) also stores the clip's stream facts in `motion_clips`, keyed by the still's `photo_key`, in one
transaction. `GET {L}/photos/{image_id}/motion/playback` (`MotionPlayback`) answers from those facts with no read of the file: the
clip itself (`direct`, the url is the member file route), or the mode a copy of it needs. `POST {L}/photos/{image_id}/motion/playback`
(body `PlaybackRequest`, answer `MotionPlayback`) starts or joins that copy through the same lifecycle as a video's. A copy is a row of
`video_playables` keyed by the still, is served by `GET {L}/videos/{image_id}/remux` and `.../hls/...` under the still's id, counts
in the cache bound and goes with the photo. 404 for a photo this library does not hold, one in the locked folder while it is shut and
one with no clip; a clip with no stored facts answers `unavailable` with the sentence "The clip of this photo could not be read."

`PhotoDetail.motion` is `{code, note}`: the refusal code (`MotionRefusalCode` of `src/domain/motion_photo.py`) and its served sentence (`REFUSAL_NOTES`), null for every
other photo. `PhotoTile.motion_url` is `{prefix}/library/photos/{image_id}/files/motion` for a photo with a `motion` member file
(Apple pairs and extracted clips alike), else null.

**360 photos.** `photo_capture.projection` is `equirectangular` when the file's `XMP-GPano:ProjectionType` says so and null for every
other value (capture parser `capture@6`; Python and the front read it the same, held by `contracts/json/capture_cases.json`). It is
served as `PhotoTile.panorama` and `PhotoDetail.panorama`. The viewer opens such a photo as a sphere (Photo Sphere Viewer 5.15.1)
from the served preview, and shows the flat picture when it cannot be loaded as a sphere.

**HDR.** `photo_capture.hdr_kind` is `gain_map`, `pq`, `hlg` or `none`, read from the file's tags by the capture reader (`src/domain/capture_hdr.py`, held to the front by `contracts/json/capture_cases.json`; ExifTool `XMP-hdrgm:Version`, `XMP-HDRGainMap:HDRGainMapVersion` of the second image of an Apple JPEG, `QuickTime:AuxiliaryImageType`, the `tmap` brand and `QuickTime:TransferCharacteristics` 16 or 18 of a HEIF or AVIF still), and null until the photo has been read. It is served as `PhotoDetail.hdr_kind` with its words in `PhotoDetail.hdr_label`.

## Printed books, calendars and prints, chapter 12 (lane L-PD)

`GET {L}/prints/profiles` answers `PrintProfiles` from `examples/print/profiles.json` and the library's `holiday_country` (the
paper size of `src/domain/print_defaults.py`); no statement is read but the settings row. `GET {L}/prints/templates?kind=`
answers `PrintTemplates` from `examples/print/templates.json`; `to_trim`, `alt_box` and `for_slot` are the template's own fields.
Every sentence is in `src/domain/print_words.py`.

`POST {L}/prints` checks the catalogue (`print_choice_unknown`, `print_kind_not_in_profile`), reads the source once to refuse an empty
or oversized one (`print_source_empty` by the kind's own eligibility rule, `print_source_too_large` at `MAX_POOL`), inserts the
`print_documents` row (`state = laying_out`, `layout = {}`, `title = ''` when the person gave none) and starts `library_print_layout`
(`INTERACTIVE`, soft 120 s, hard 150 s, queue wait 60 s, `exclusive_scope = print_id`) in one `start_job` transaction. The job reads
`picks_for` (capacity `max_pages * 2` for a book, `1000 // sizes` for prints, 60 for a collage, 2,000 for a contact sheet) or
`calendar_marks`, the words of `words_for`, runs the kind's layout and writes `layout` (`print_layout/1`), the member rows,
`n_photos` and the source's title in one `ctx.session()`; no transaction is held while it reads and computes. A refusal is stored as
the `layout` of a `failed` document (`pages: []`, one warning) and ends the job with the same code and sentence; any other error
leaves a document with a layout a draft and one without it `failed`.

`GET {L}/prints` pages on `ix_print_documents_recent` (cursor `[print_key]`, sort id `prints`, one row more than the page to know whether
there is a next) and reads each card's newest output as a lateral P5; the page count and the cover photo key are expressions of the
stored layout, never the layout itself. `GET {L}/prints/{print_id}` reads the document by `uq_print_documents_print_id`, its members by
the primary key of `print_members` and the eligibility of the photos in its slots by `Eligibility.where_added` through `eligible_among`
(2,000 keys a statement); a slot is stale when its photo has no member row or fails the rule, and its photo-derived texts (the stored
`slot_id` of a text names the slot it came from) are served empty. `DELETE` reads the output files by `ix_print_outputs_document`,
deletes them from the store, then the document row (its members and outputs cascade).

`PUT {L}/prints/{print_id}` reads the document (`uq_print_documents_print_id`), refuses a revision that is behind or a state that is not
`draft`, reads what the edit needs in one transaction by set (the subjects of the photos it touches, `eligible_among` under
`Eligibility.where_added`, the words of a swapped-in photo), applies the edit as a pure function over the stored layout (every framing is
`place_photo`, so `frame_to_aspect` stays the one rule) and writes `UPDATE ... WHERE revision = :expected AND state = 'draft'
RETURNING` with `revision + 1`; the member rows are replaced by set in the same transaction. A statement that matched nothing is
read again to say 404, `print_laying_out`, `invalid_transition` or `print_revision_conflict` with `current_revision`.

`POST {L}/prints/{print_id}/relayout` marks the document `laying_out` for the job in the same `start_job` transaction (`draft` or `failed`
only; the unique `exclusive_scope = print_id` of the kind refuses a second one with 409 `job_busy`) and starts `library_print_layout` with
`keep_edited`. The job gives `lay_out` the old layout: `kept.with_locked` adds the photos of the locked slots that the choice left out (the
shorter rule through `eligible_among`, `photo_facts` for their time, `picks_of_shots`), `kept.merge_kept` puts back the locked crops
(same box only) and the edited texts. `GET .../candidates` reads the source's photos once (`documents.source_pool`, outside any
transaction because `get_memory` opens its own), then one statement over `photo_state` by primary key with `Eligibility.where_added`,
`photo_key <> ALL(:skip)` (the page's photos) and the keyset `(taken_local, photo_key) <` after the cursor, ordered newest first; the
tiles and subjects of the page are read by set and the resolution of each is the layout's own `resolution_of` at that slot.

## Print export, chapter 12 (lane L-PX)

`POST {L}/prints/{print_id}/export` answers 202 `PrintOutputStarted` (`output_id`, `job_id`) for the job `library_print_export`
(queue `library`, exclusive group `library_print_export`, soft limit 30 minutes); 409 `invalid_transition` for a document that is
not a draft, 422 `print_stale_slots` (`ConfigErrorDetail.pages`, 1-based) when a slot's photo is erased or no longer eligible under
`where_added`, 422 `print_too_large` above 1,000 pages or 4,000 pictures. `GET {L}/prints/{print_id}/output` answers `PrintOutput`
(`status` is `queued`, `running`, `done`, `failed` or, read now and not stored, `stale`; `layout_revision`; `file_url` only while
`done`); 404 for a print never exported. `GET {L}/prints/{print_id}/output/file` sends the PDF or zip through the store with a
`Content-Disposition` named from the title: 404 before `done`, 410 `print_output_swept`, 410 `print_output_stale` (the sweep is
queued). The export writes `projects/<key>/derived/exports/prints/<output_id>.pdf` (or `.zip`) through a part file and a commit and
forgets the ladder-size crops it cut. The sweep job `library_print_sweep` (exclusive group `library_print_sweep`, maintenance) is
started by `op.periodic.library_print_sweep` (every ten minutes, advisory class `LIBRARY_PRINT_SWEEP` = 94), by an export when it
ends and by the file route's 410.


## Sign-in and sessions, chapter 13 (lane L-AU)

Every route has an access class (`src/routers/_access.py`); a request with no credential gets 401 `not_signed_in`, or 401
`setup_required` while the install owner has not set up. A cookie request that is not a GET, HEAD or OPTIONS, and every public
sign-in POST, must carry an `Origin` the server allows (`OP_PUBLIC_URL` and the loopback names, over http or https, on the ports of `OP_LOOPBACK_PORTS`) or
`Sec-Fetch-Site: same-origin`; otherwise 403 `csrf_origin_mismatch` (`contracts/json/csrf_cases.json` holds the cases). A request
with both the cookie and an `Authorization` header is 400 `two_credentials`.

| Route | Class | Answer |
|---|---|---|
| `GET /curation/auth/status` | public | `AuthStatus` |
| `POST /curation/auth/login` | public | `SessionInfo` and the cookie; 401 `login_failed`; 429 `too_many_attempts` with `Retry-After`; 503 `rate_limiter_unavailable`, `sign_in_busy` |
| `POST /curation/auth/logout` | session | `LogoutAnswer`; the cookie is cleared |
| `GET /curation/auth/session` | user | `SessionInfo` |
| `DELETE /curation/auth/device/key` | user, a person's key only, no scope | 204; the key that signed the request is ended (a phone's sign-out with no device row); a session, a service key or a job's key is 403 `scope_missing` |
| `POST /curation/auth/reauth` | session | 204 and a new cookie; the step-up window is ten minutes |
| `GET /curation/auth/admin_check` | admin | 204 (nginx `auth_request`) |
| `GET /curation/auth/setup/{token}`, `POST /curation/auth/setup/{token}/password` | public | `SetupInfo`; `SessionInfo` and the cookie; 404 `setup_link_invalid` |

The cookie is `__Host-op_session` (`Secure; HttpOnly; SameSite=Lax; Path=/`) everywhere. Safari does not store a `Secure` cookie
on `http://localhost`, so Safari on a development server needs HTTPS. A password is the shortest length (the `password_min_length` of the `sign_in` server settings, 8 to 64, default 8) to 256 characters and, when
`src/domain/common_passwords.txt` exists, is checked against it; with no such file there is no blocklist.

## Groups and the people directory, chapter 15 (lane L-UG)

The signed-in person's own routes, class `user` (a cookie session; a key is refused under `/curation/account/`). Each group
belongs to the person who made it: another person's group is the same 404 `not_found` as one that does not exist.

| Route | Answer |
|---|---|
| `GET /curation/account/groups` | `UserGroups`: the person's groups by name, each with its people (display name, public id, masked address) |
| `POST /curation/account/groups` (`GroupCreate`) | 201 `UserGroup`; 409 `name_conflict` (one name per person, case-insensitive), 409 `validation_failed` (100 groups), 422 `share_unknown_user` (a public id that is no active person), 422 `validation_failed` (more than 200 people) |
| `PATCH /curation/account/groups/{group_id}` (`GroupEdit`) | `UserGroup`; 404 `not_found`; 409 `name_conflict` |
| `DELETE /curation/account/groups/{group_id}` | 204; the people and every album grant that names the group go with it |
| `PUT /curation/account/groups/{group_id}/members` (`GroupMembers`) | `UserGroup`: the whole list; a person already in the group stays whatever their state; a new one must be active |
| `GET /curation/account/people?q=` | `UserPicks`: at most 20 active people whose display name starts with `q` (2 to 80 characters after trimming); 422 `validation_failed` when shorter; 429 `too_many_attempts` over 60 a minute |

## Partner sharing, chapter 15 (lane L-PA)

The owner's routes are `member` routes of the library (`{L}` = `/curation/projects/{project}/library`) and only the
library's owner may call them (any other person: 404 `project_not_found`).

| Route | Answer |
|---|---|
| `GET {L}/partners` | `PartnerShares`: the library's partners, oldest first, with display name and public id |
| `POST {L}/partners` (`PartnerCreate`) | 201 `PartnerShare`; 422 `share_self`, `share_unknown_user` (no active person with that id), `share_details_refused` (the library's location policy does not allow the choice); 409 `name_conflict` (already shared with that person), 409 `validation_failed` (100 partners); writes the audit rows `partner_added` and the `partner_added` email row in the same transaction |
| `PATCH {L}/partners/{partner_id}` (`PartnerEdit`) | `PartnerShare`; 404 `not_found`; 422 `share_details_refused` |
| `DELETE {L}/partners/{partner_id}` | 204; the audit row `partner_revoked`; the partner's next request is 404 `share_not_found` |

## Public links, chapter 15 (lane L-SL)

The owner's routes are class `member` (the library's owner only). The visitor's two public posts carry their secret in the
body and join the cross-site rule of the public sign-in posts; every other visitor route is class `link`: the cookie
`__Host-op_link_<link_id>` of the path's link is the only credential, a request without it is the one 404 `share_not_found`
before any database statement, and a person's session is never read there.

| Route | Answer |
|---|---|
| `POST /curation/projects/{project}/library/shares/links` (`LinkCreate`) | 201 `ShareLinkCreated` (the address, once; `Cache-Control: no-store`); 409 `share_public_url_missing`, `share_needs_https`; 422 `share_slug_taken`, `share_slug_needs_password`, `share_details_refused`, `validation_failed` (nothing shareable, a form the model refuses) |
| `GET /curation/projects/{project}/library/shares/links?share_id=&cursor=&limit=` | `ShareLinks`, a keyset page, newest first (`ix_share_links_recent`, or `ix_share_links_share` for one album share); 422 `cursor_invalid` for a marker this list did not serve; 404 for an unknown album share |
| `PATCH /curation/projects/{project}/library/shares/links/{link_id}` (`LinkEdit`) | `ShareLink`; a set, changed or removed password ends every session of the link; 404 `not_found` for an unknown or revoked link |
| `POST /curation/projects/{project}/library/shares/links/{link_id}/rotate` | `ShareLinkCreated`; a new key, the old one dead at once; 422 `validation_failed` for a custom-address link |
| `DELETE /curation/projects/{project}/library/shares/links/{link_id}` | 204; sessions deleted in the same transaction |
| `POST /curation/s/open` (`LinkOpen`) | `LinkGate` and the link's cookie; 404 `share_not_found` (unknown, revoked, revoked and expired: one body), 410 `share_expired`; 429 `too_many_attempts` over 30 a minute per address |
| `POST /curation/s/{link_id}/password` (`LinkPassword`) | `LinkGate` and a new cookie; 403 `share_password_wrong` for a wrong password, 429 `share_password_locked` with `Retry-After`, 503 `rate_limiter_unavailable`, 503 `sign_in_busy` |
| `PUT /curation/s/{link_id}/me` (`GuestName`) | `LinkGate` |
| `GET /curation/s/{link_id}` | `LinkView` |
| `GET /curation/s/{link_id}/photos?cursor=&limit=`, `GET .../photos/{image_id}`, `/thumbnail`, `/preview`, `/full`, `/download` | `SharedPhotos`, `SharedPhotoDetail`, pictures (`private, max-age=600`) |
| `POST /curation/s/{link_id}/zip` | 202 `JobRefWire` (job `share_zip`); 404 when downloads are off, 409 `job_busy`, 422 `share_zip_too_big`, 429 `share_zip_limit` |
| `GET /curation/s/{link_id}/zip/{export_id}`, `GET .../file` | `ShareZip`, the zip (stored file); 404 for any export of another link or of the owner's own zips, 410 `share_zip_stale` when a packed photo is no longer shared, 410 `zip_expired` after 24 hours |

## Album shares, chapter 15 (lane L-AL)

Owner routes sit under `{L}` (class `member`: only the library's owner; any other person gets the 404 `project_not_found`).
Recipient routes are class `shared`; the guard finds the share live and binds its library, and every refusal of a share that is
not the person's is the one 404 `share_not_found`. A recipient whose role is too weak for the act gets `403 share_role_missing`.
Share JSON answers `Cache-Control: no-store`. The least role of each route is `ROUTE_ROLES` in `src/domain/share_roles.py`.

| Route | Answer |
|---|---|
| `GET {L}/shares/choices` | `ShareChoices`: roles, details choices (each `allowed` with a reason), expiries, limits, `public_url` with its state and sentence |
| `GET {L}/albums/{album_id}/share` | `AlbumShare`: settings (defaults when `shared` is false), grants, `NotShared`; 409 `read_only` for the Favourites album |
| `PUT {L}/albums/{album_id}/share` (`AlbumShareSettings`) | `AlbumShare`; the first call shares the album; 422 `share_details_refused` |
| `POST {L}/albums/{album_id}/share/grants` (`GrantCreate`) | `AlbumShare`; a grantee who has a grant gets the new role; 422 `share_self`, `share_unknown_user` (also a group that is not the owner's), `validation_failed` (500 grants) |
| `PATCH {L}/albums/{album_id}/share/grants/{grant_id}` (`GrantEdit`), `DELETE ...` | `AlbumShare`; 404 `not_found` |
| `DELETE {L}/albums/{album_id}/share` | 204, also when the album is not shared; grants, links, activity and contributions go with the share |
| `DELETE {L}/albums/{album_id}/share/activity/{activity_id}` | 204; the library's owner takes any comment or like out of the album's share; 404 for a line, album or share that is not there |
| `GET /curation/shared` | `SharedWithMe`: the albums shared with the person, directly or by group, each read in its own library |
| `GET /curation/shared/albums/{share_id}`, `.../photos?cursor=&limit=`, `.../photos/{image_id}`, `/thumbnail?size=256\|512`, `/preview`, `/full`, `/download` | `SharedAlbum`, `SharedPhotos`, `SharedPhotoDetail`, pictures (`private, max-age=600`) |
| `PATCH /curation/shared/albums/{share_id}` (`SharedAlbumEdit`; editor) | `SharedAlbum`; 409 `revision_conflict` |
| `PUT /curation/shared/albums/{share_id}/order` (`SharedOrder`; editor) | `SharedAlbum`; 409 `revision_conflict`, 422 for a photo not in the album |
| `DELETE /curation/shared/albums/{share_id}/photos` (`SharedRemove`; contributor own, editor any) | `SharedAlbum`; 422 `validation_failed` for a photo this person may not take out (one answer for every reason) or more than 200 at a time |
| `DELETE /curation/shared/albums/{share_id}/membership` | 204: a direct grant is deleted, a group grant is answered by an exit row |
| `POST /curation/shared/albums/{share_id}/copy` (`SharedCopy`) | 202 `JobRefWire` (job `share_copy`; result `added`, `not_added`, `left_out_by_rules`); 403 `share_role_missing` for a viewer, 404 `share_not_found` for a library that is not the person's own, 409 `location_forbidden` for a library whose location policy keeps no place, 409 `job_busy` |
| `GET /curation/shared/albums/{share_id}/copy/{job_id}` | 200 `SharedCopyStatus` (`status`, `done`, `total`, `result` with `added`, `not_added`, `left_out_by_rules`, `cancelled`, and the served `message`); 404 `share_not_found` for anyone but the contributor who started the copy |
