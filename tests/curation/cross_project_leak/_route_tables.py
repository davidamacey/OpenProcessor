"""Per-route exemptions and policy tables the isolation sweep checks against."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from curation.cross_project_leak._constants import (
    GEOMETRY_ITEM,
    OPINION_ITEM,
    PROPOSAL_ITEM,
    SCOPED,
    crop_wire_id,
    image_id,
)
from curation.cross_project_leak._library_actors import PHONE, UNLOCKED
from curation.cross_project_leak._library_running_rows import rule_body
from curation.cross_project_leak._library_vehicle_rows import DRAWN_BOX


if TYPE_CHECKING:
    from collections.abc import Callable


# Routes whose request needs rows this sweep's world does not seed (spaces, tracks, videos, albums,
# people, faces): the sweep does not call them. Their isolation is row-level security,
# proven in the database tier (tests/db/test_row_level_security.py, tests/config_store/). The
# embedding space routes (spaces, build, promote, retire, re-index runs) are proven per route in
# tests/embedding_spaces/test_space_routes.py (another project's space or run is a 404). The library's
# track and video routes (the detail, file, track and videos-along routes of lane L-V1 included) are proven
# in tests/library/test_tracks_routes.py and tests/library/test_video_*.py: another project's track or video
# is a 404 and another project's rows are in no list. The analyse and analyse-preview routes (plan 13, VC6) are proven
# in tests/library/test_video_reanalyse.py: another project's image ids in a selection resolve to no video and open
# nothing (the database tier, pending the wave run, seeds a second project). The people routes (lane L-P2) are proven in
# tests/library/test_people_routes.py: another project's person or face is a 404 and its people are in no list.
POSTGRES_BACKED_PREFIXES: tuple[str, ...] = (
    '/cluster_profiles',
    '/assist_loop_presets',
    '/near_dup_profiles',
    '/meaning_sets',
    '/culling_profiles',
    '/memories_profiles',
    '/embedding',
    '/location_policy',
    '/library/media',
    '/library/tracks',
    '/library/videos',
    # lane L-A5: albums; a delete hides the sweep's one album, so the isolation is proven in
    # tests/library/test_albums.py
    '/library/albums',
    # lane L-C7a: the things of a library read tables under row-level security (see
    # tests/db/test_meanings_plans.py); the sweep cannot seed a thing for each request, so another
    # library's thing is a 404 on every route with an id, and another library's photos are in no build,
    # in tests/library/test_meanings_isolation.py
    '/library/meanings',
    '/library/people',
    '/library/faces',
    # lane L-B1: exclusion rules; a delete removes the rule the other routes name, so the isolation
    # is proven in tests/library/test_exclusion_surfaces.py (another library's rule is a 404 and in
    # no list)
    '/library/exclusions',
    # lane L-C2: calendar accounts, sources, entries and matches need a signed-in Google account or a
    # feed, so the world cannot seed a valid request for each. Another library's account is a 404 and
    # its entries are in no list (tests/library/test_calendar_isolation.py); the rows of the four
    # tables are hidden by row-level security (the rows seeded in _pg_rows.seed_flat_rows).
    '/library/calendar',
)

# Reads that need a query parameter to get past validation. Without it the sweep would only see a
# 422 and prove nothing about the route. The cell key is `z/x/y`.
READ_QUERIES: dict[tuple[str, str], dict[str, dict[str, str]]] = {
    ('GET', '/map/cells'): {'params': {'zoom': '4'}},
    ('GET', '/assist/loops/{loop_id}/review'): {'params': {'queue': 'verify'}},
}

# Reads that name an item of the record (a 32-hex wire id, ``crop_wire_id``), and which one: item 4
# is the item that holds the box ``b1`` and has no human label.
RECORD_CROP_FOR: dict[tuple[str, str], int] = {
    ('GET', '/crops/{crop_id}'): 1,
    ('GET', '/crops/{crop_id}/preview'): 1,
    ('GET', '/crops/{crop_id}/preview_box'): 1,
    ('GET', '/crops/{crop_id}/thumbnail'): 1,
    ('GET', '/crops/{crop_id}/region_thumbnail'): 4,
    # The writes of the record. Reads run first and the foreign-id check reads items 1 and 4 after
    # every write, so the writes act on items 2 and 3 (an unlabeled item; a labeled one), except those
    # that need the item the VLM and the probe have an opinion on, and the geometry routes (their own item).
    ('GET', '/crops/{crop_id}/history'): 3,
    ('PUT', '/crops/{crop_id}/label'): 2,
    ('DELETE', '/crops/{crop_id}/label'): 3,
    ('POST', '/crops/{crop_id}/label/undo'): 3,
    ('POST', '/crops/{crop_id}/discard'): 3,
    ('PATCH', '/crops/{crop_id}/geometry'): GEOMETRY_ITEM,
    ('POST', '/crops/{crop_id}/geometry/undo'): GEOMETRY_ITEM,
    ('POST', '/crops/{crop_id}/review_dismiss'): 2,
    ('POST', '/crops/{crop_id}/review_undismiss'): 2,
    ('POST', '/crops/{crop_id}/vlm_dismiss'): OPINION_ITEM,
    ('POST', '/crops/{crop_id}/vlm_dismiss/undo'): OPINION_ITEM,
    ('POST', '/crops/{crop_id}/probe_dismiss'): OPINION_ITEM,
    ('POST', '/crops/{crop_id}/probe_dismiss/undo'): OPINION_ITEM,
    ('POST', '/crops/{crop_id}/region/undo'): 3,
    # an unlocked item: the others a person labelled are validated and a reprocess skips them
    ('POST', '/crops/{crop_id}/reprocess'): PROPOSAL_ITEM,
    # The region writes: item 4 holds the box ``b1``; the whole-item writes act on item 2.
    ('PATCH', '/crops/{crop_id}/region_meta'): 2,
    ('PUT', '/crops/{crop_id}/regions'): 2,
    ('PATCH', '/crops/{crop_id}/regions/{box_id}'): 4,
}

# Reads of an image of the record: image 1 carries the items; the pixel routes read image 2, the
# one whose file the seed wrote under the shared source root.
READ_IMAGE_FOR: dict[tuple[str, str], int] = {
    ('GET', '/images/{image_id}'): 1,
    ('GET', '/images/{image_id}/file'): 2,
    ('GET', '/images/{image_id}/thumbnail'): 2,
}

# Reads whose query names one of the bound project's own files or rows, so it cannot be a fixed
# dict: the value gets the slug. Same role as READ_QUERIES (a 422 here is an unmapped query).
SLUG_QUERIES: dict[tuple[str, str], Callable[[str], dict[str, dict[str, str]]]] = {
    ('GET', '/crops/{crop_id}/region_thumbnail'): lambda _slug: {'params': {'box_id': 'b1'}},
    ('GET', '/near_duplicates/groups'): lambda _slug: {'params': {'level': 'image'}},
    ('GET', '/near_duplicates/groups/{group_id}'): lambda _slug: {'params': {'level': 'image'}},
    ('GET', '/review/{tab}/locate'): lambda slug: {'params': {'crop_id': f'{slug}-item-0001'}},
    ('GET', '/images/locate'): lambda slug: {'params': {'target_image_id': image_id(slug)}},
    ('GET', '/crops/locate'): lambda slug: {'params': {'crop_id': crop_wire_id(slug)}},
    ('GET', '/search/similar'): lambda slug: {'params': {'crop_id': crop_wire_id(slug)}},
    ('GET', '/search/text'): lambda _slug: {'params': {'q': 'truck'}},
    ('GET', '/regions/training_candidates'): lambda _slug: {'params': {'mode': 'human_corrected'}},
}

# Path parameters that name a row (or a run, bake-off job or export file) of the bound project: the
# seeded id (LeakEnv.pg_ids, written by _pg_rows and _pg_world).
PG_ROW_IDS: dict[tuple[str, str], dict[str, str]] = {
    ('GET', '/assist/loops/{loop_id}'): {'loop_id': 'loop_id'},
    ('GET', '/assist/loops/{loop_id}/nodes'): {'loop_id': 'loop_id'},
    ('GET', '/assist/loops/{loop_id}/review'): {'loop_id': 'loop_id'},
    ('GET', '/assist/loops/{loop_id}/metrics'): {'loop_id': 'loop_id'},
    ('GET', '/assist/loops/{loop_id}/nodes/{node_path}/members'): {
        'loop_id': 'loop_id',
        'node_path': 'loop_node_path',
    },
    ('GET', '/assist/runs/{run_id}'): {'run_id': 'assist_run_id'},
    **{
        ('GET', f'/bakeoff/{what}/{{job_id}}'): {'job_id': 'bakeoff_job_id'}
        for what in ('matrix', 'results', 'status')
    },
    ('GET', '/clusters/partitions/{partition_id}'): {'partition_id': 'partition_id'},
    **{
        ('GET', f'/datasets/imports/{{import_id}}{suffix}'): {'import_id': 'import_id'}
        for suffix in ('', '/entries', '/issues')
    },
    ('GET', '/export/registry/{artifact}'): {'artifact': 'export_artifact'},
    ('GET', '/ingest/bulk/{run_id}'): {'run_id': 'bulk_run_id'},
    ('GET', '/ingest/bulk/{run_id}/failures'): {'run_id': 'bulk_run_id'},
    ('GET', '/ingest/sources/{source_id}'): {'source_id': 'source_id'},
    ('GET', '/ingest/sources/{source_id}/errors'): {'source_id': 'source_id'},
    ('GET', '/pipeline/auto_label/status/{job_id}'): {'job_id': 'autolabel_job_id'},
    ('GET', '/reprocess/jobs/{job_id}'): {'job_id': 'reprocess_job_id'},
    ('GET', '/select/diverse/{job_id}/items'): {'job_id': 'selection_job_id'},
    ('GET', '/train/artifacts/{job_id}/{name}'): {'job_id': 'train_job_id'},
    ('GET', '/train/log/tail/{job_id}'): {'job_id': 'train_job_id'},
    ('GET', '/train/manifest/{job_id}'): {'job_id': 'train_job_id'},
    ('GET', '/train/status/{job_id}'): {'job_id': 'train_job_id'},
    ('GET', '/train/promote/{job_id}/jobs/{promote_id}'): {
        'job_id': 'train_job_id',
        'promote_id': 'promote_id',
    },
    ('GET', '/jobs/{job_id}'): {'job_id': 'job_id'},
    ('GET', '/near_duplicates/runs/{run_id}'): {'run_id': 'run_id'},
    ('GET', '/near_duplicates/groups/{group_id}'): {'group_id': 'group_id'},
}

# Scoped routes that may answer 4xx in the sweep without it being a gap, and why. A route that
# neither answers below 400 nor wrote nor is listed here (or in NO_WRITE / UNSEEDED_WRITES, which
# carry their own reasons) fails the sweep: the request never reached the handler.
UNREACHED_OK: dict[tuple[str, str], str] = {
    ('GET', '/clusters/{cluster_uid}'): (
        'the sweep transport cannot run the painless review-tab scripts of the card aggregation, so '
        'the card is absent here (404); test_cluster_list_isolation.py proves the same route with '
        'a seeded cluster and the script twin'
    ),
}

# Mutating routes the sweep runs before the other writes, and why. The UMAP refit reads the residual
# pool of the record (items nobody has settled, with a vector) and refuses a pool under the clustering
# floor; the label and review writes settle most of the seeded pool, so it runs while the pool is whole.
WRITES_FIRST: dict[tuple[str, str], str] = {
    ('POST', '/cluster/umap/rebuild'): 'needs the whole seeded residual pool (32 items at least)',
}

# Mutating routes that write nothing by design (read-only work under POST,
# or an event with no data write), and why. Every other mutating route must
# really write in the sweep.
NO_WRITE: dict[tuple[str, str], str] = {
    ('POST', '/selection/summary'): 'counts a selection read-only; writes nothing',
    ('POST', '/export/yolo/preview'): 'dry-run count of what an export would write; writes nothing',
    ('POST', '/datasets/preview'): 'scans a dataset read-only; writes nothing',
    ('POST', '/datasets/imports'): (
        'the sweep sends no mapping, so it is refused before anything is queued; the '
        'import job is covered in tests/families_b/test_dataset_import_job.py'
    ),
    ('POST', '/datasets/imports/{import_id}/cancel'): 'the sweep has no live import to cancel',
    ('POST', '/datasets/imports/{import_id}/resume'): 'the sweep has no interrupted import',
    ('POST', '/datasets/imports/{import_id}/undo'): 'a dry run reads the ledger; writes nothing',
    ('POST', '/ingest/bulk'): (
        'the sweep names no folder, so it is refused before a run is claimed; the run '
        'itself is covered in tests/integration/test_bulk_ingest_routes.py'
    ),
    ('POST', '/ingest/bulk/preview'): 'read-only walk of a source; writes nothing',
    ('POST', '/ingest/bulk/{run_id}/cancel'): 'the sweep has no live run to cancel',
    ('POST', '/ingest/sources'): 'the sweep names no existing folder, so the source is refused',
    ('PATCH', '/ingest/sources/{source_id}'): 'the sweep has no such source (404)',
    ('DELETE', '/ingest/sources/{source_id}'): 'the sweep has no such source (404)',
    ('POST', '/ingest/sources/{source_id}/run'): 'the sweep has no such source (404)',
    ('POST', '/ingest/sources/{source_id}/retry-dead'): 'the sweep has no such source (404)',
    ('POST', '/ingest/sources/{source_id}/events'): 'the sweep has no such source (404)',
    (
        'POST',
        '/ingest/objects',
    ): 'the sweep names a bucket outside OP_S3_ALLOWED, so it is refused first (422)',
    (
        'POST',
        '/ingest/objects/presign',
    ): 'the sweep names a bucket outside OP_S3_ALLOWED (422); it writes nothing',
    ('POST', '/uploads/direct'): (
        'the sweep sends no files (422) and has no bucket store; signing writes no row or file '
        '(covered in tests/curation/test_direct_upload_sign.py)'
    ),
    ('POST', '/uploads/direct/{upload_id}/finish'): (
        'the sweep sends no files (422) and has no bucket store; the key is computed from the '
        'bound slug, never from the request (covered in tests/curation/test_direct_upload_finish.py)'
    ),
    ('POST', '/label_ops/{op_id}/undo'): (
        "the sweep has no such operation (404); another project's operation id is covered in "
        'test_label_ops_isolation'
    ),
    ('POST', '/events/publish'): 'publishes an event (checked separately), writes no data',
    ('POST', '/ingest/path_lookup'): 'read-only lookup under POST',
    ('PUT', '/processing'): (
        'the sweep names settings revision 0 on a project that has a settings row, which answers 409 '
        'revision_conflict and writes nothing, so the revisions the other bodies name stay valid; the '
        'write lands in the bound project only (tests/curation/test_processing_routes.py, '
        'tests/db/test_processing_store.py)'
    ),
    ('POST', '/processing/preview'): 'resolves a proposed choice for the view; writes nothing',
    (
        'POST',
        '/ingest/policy/preview',
    ): 'counts what a candidate policy would embed; writes nothing',
    ('POST', '/search/image'): 'kNN search by a stored or uploaded picture; stores nothing',
    ('POST', '/train/preflight'): 'read-only validation under POST',
    ('POST', '/keymap/validate'): 'dry-run report; writes nothing',
    ('POST', '/reprocess/jobs/{job_id}/cancel'): (
        'touches a cancel flag only for a live job; the sweep has none (the live path is '
        'covered in test_reprocess_entrypoints)'
    ),
    ('POST', '/assist/loops'): 'a dry run plans and counts; the sweep starts no loop',
    ('POST', '/assist/loops/{loop_id}/cancel'): (
        'touches a cancel flag only for a live loop; the sweep has none (the live path is '
        'covered in test_assist_loop_job)'
    ),
    ('POST', '/assist/loops/{loop_id}/resume'): (
        'names a loop of the bound project; the sweep has none (covered in test_assist_loop_job)'
    ),
    ('POST', '/assist/loops/{loop_id}/rollback'): (
        'names a loop of the bound project; the sweep has none (the write path is covered in '
        'test_assist_loop_routes and test_assist_loop_rollback)'
    ),
    ('POST', '/assist/runs'): 'a dry run plans and counts; the sweep starts no run',
    ('POST', '/assist/runs/{run_id}/cancel'): (
        'touches a cancel flag only for a live run; the sweep has none (the live path is '
        'covered in test_assist_run_classify)'
    ),
    ('POST', '/assist/runs/{run_id}/apply'): (
        'names a run of the bound project; the sweep has none (the write path is covered in '
        'test_assist_proposal)'
    ),
    ('POST', '/train/reload_promoted'): 'asks Triton to load promoted models; stores nothing',
    # P3 lifecycle mutations write the shared project registry (the projects table), never the
    # project's own record rows or state-dir files; the write detection of this sweep (the
    # project's scoped tables and dir digest) has nothing of its *data* to see, by design.
    (
        'DELETE',
        '',
    ): 'dry_run=true in the sweep; a real delete mutates the registry, not project data',
    ('PATCH', ''): 'mutates the shared project registry, not project data',
    ('POST', '/archive'): 'mutates the shared project registry, not project data',
    ('POST', '/unarchive'): 'mutates the shared project registry, not project data',
    ('POST', '/clone_settings'): 'mutates the shared project registry, not project data',
    ('POST', '/prompt_packs/validate'): 'dry-run report; never writes',
    (
        'POST',
        '/prompt_packs/test',
    ): 'runs a pack call over a stored crop and previews; never writes',
    ('POST', '/region_profiles/validate'): 'dry-run report; never writes',
    ('POST', '/region_profiles/validate_segmenter_prompt'): 'dry-run report; never writes',
    ('POST', '/open_vocab/validate'): 'dry-run report; never writes',
    ('POST', '/ingest_profiles/validate'): 'dry-run report; never writes',
    ('POST', '/open_vocab/test'): 'runs a target over a stored image and previews; never writes',
    (
        'POST',
        '/region_profiles/test',
    ): 'runs a profile over a stored crop and previews; never writes',
}

# Routes that answer 5xx in the fixture for a reason that is not isolation.
EXPECTED_5XX: dict[tuple[str, str], str] = {
    ('POST', '/region_profiles/test'): (
        '502 segmenter_error: the sweep has no network, so the only leg of the draft '
        'profile cannot run (a total leg failure is a 502 by design); the item is read '
        'from the bound project before that'
    ),
    ('POST', '/open_vocab/test'): (
        '502 segmenter_error: the sweep has no segmenter (no network), so the call cannot '
        'run (an outage is never "no hits"); the image is read from the bound project first'
    ),
    ('DELETE', '/models/{model_name}'): (
        '502: the dead in-process Triton never confirms the unload, so the route '
        'refuses to delete the (own, ownership-checked) model dir'
    ),
}

# P3 lifecycle mutations (global_router; textually under SCOPED but never
# part of the scoped/alias double-mount -- see the module docstring at the
# top of src/routers/curation/projects.py). They act *on* a project via a
# plain ``project: str`` path parameter, not *within* one via
# ``bind_path_project``, so their events are correctly unbound (``try_current_project()
# is None``) rather than bound to the slug in the URL.
UNBOUND_BY_DESIGN: frozenset[tuple[str, str]] = frozenset(
    {
        ('DELETE', ''),
        ('PATCH', ''),
        ('POST', '/archive'),
        ('POST', '/unarchive'),
        ('POST', '/clone_settings'),
        # BA-P2-5: pause/resume publish project.paused/project.resumed on
        # the *global* stream (project: null, target: slug) so every open
        # Cropwright tab learns about it, same rationale as the other
        # project.* lifecycle events above.
        ('POST', '/pause'),
        ('POST', '/resume'),
    }
)

# Mutating routes whose write this fixture cannot reach yet: the seeded
# state lacks what the route acts on. They are excused ONLY from the
# "wrote nothing" check; every isolation check (foreign ids and markers in the
# response, foreign rows, events, 5xx, foreign files) still applies to them.
_CLASS_REGISTRY_IN_POSTGRES = (
    'the class registry is rows in PostgreSQL keyed by project_id; '
    'its per-project isolation is proven by tests/db/test_class_registry.py and the row-level '
    'security tests'
)
_CONFIG_STORE_IN_POSTGRES = (
    'the config store (documents, revisions, activations, settings) is rows in PostgreSQL keyed '
    'by project_id; its per-project isolation is proven by '
    'tests/db/test_config_repo.py and the row-level security tests'
)
_CONFIG_STORE_ROUTES: tuple[tuple[str, str], ...] = (
    *(
        (method, f'/{kind}{suffix}')
        for kind in ('prompt_packs', 'region_profiles', 'ingest_profiles', 'open_vocab')
        for method, suffix in (
            ('POST', ''),
            ('PUT', '/{name}'),
            ('DELETE', '/{name}'),
            ('POST', '/{name}/clone'),
            ('POST', '/{name}/activate'),
        )
    ),
    *(
        ('POST', f'/{kind}/deactivate')
        for kind in ('region_profiles', 'ingest_profiles', 'open_vocab')
    ),
    ('PUT', '/settings'),
    ('POST', '/vlm/endpoints/{name}/activate'),
    ('POST', '/vlm/endpoints/deactivate'),
)
_JOB_ROWS_IN_POSTGRES = (
    'the route queues, cancels or pauses a job, which is a row in the PostgreSQL jobs table, not '
    'a document; its project scope is proven by tests/jobs and the '
    'row-level security tests, and the job itself writes later in a worker'
)
_NEAR_DUP_ROWS_IN_POSTGRES = (
    'near-duplicate runs, groups and decisions are rows in PostgreSQL keyed by project_id; '
    'isolation is proven by tests/db/test_near_dup_schema.py and the row-level security tests'
)
_NO_SUCH_ROW = (
    'the sweep has no such row (404); the route reads and writes PostgreSQL, '
    '(row-level security tests)'
)
_NO_TRAINER = (
    'refused before any write: the sweep has no live gpu_train consumer (409), the same answer '
    'a project without a trainer gets'
)
UNSEEDED_WRITES: dict[tuple[str, str], str] = {
    **dict.fromkeys(
        (
            ('POST', '/near_duplicates/runs'),
            ('POST', '/source_backfill/runs'),
            ('POST', '/pipeline/auto_label/start'),
            ('POST', '/pipeline/auto_label/cancel'),
            ('POST', '/pipeline/auto_label/pause'),
            ('POST', '/pipeline/auto_label/resume'),
            ('POST', '/scores/compute'),
            ('POST', '/scores/cancel'),
            ('POST', '/select/diverse'),
            ('POST', '/select/cancel'),
            ('POST', '/viz/projection/rebuild'),
            ('POST', '/viz/projection/cancel'),
            ('POST', '/vlm/label_batch'),
            ('POST', '/crops/move'),
            ('PUT', '/crops/batch_label'),
            ('POST', '/label_ops/adopt_detector'),
            ('POST', '/label_ops/accept_machine'),
            ('POST', '/probe/run'),
            ('POST', '/probe/cancel'),
            ('POST', '/clusters/runs'),
            ('POST', '/regions/fp_centroids/build'),
            ('POST', '/train/cancel/{job_id}'),
            ('POST', '/train/cancel_campaign/{campaign_id}'),
        ),
        _JOB_ROWS_IN_POSTGRES,
    ),
    ('POST', '/near_duplicates/decisions'): _NEAR_DUP_ROWS_IN_POSTGRES,
    ('DELETE', '/near_duplicates/decisions/{decision_id}'): _NO_SUCH_ROW,
    # chapter 9: the retry of a failed job copies its row in the PostgreSQL jobs table, and another
    # project's job answers 404, as tests/library/test_queues.py proves
    ('POST', '/jobs/{job_id}/retry'): _NO_SUCH_ROW,
    ('PUT', '/clusters/activation'): _NO_SUCH_ROW,
    ('POST', '/assist/loops/{loop_id}/pause'): _NO_SUCH_ROW,
    ('POST', '/assist/loops/{loop_id}/review'): _NO_SUCH_ROW,
    ('PATCH', '/assist/loops/{loop_id}/budget'): _NO_SUCH_ROW,
    ('POST', '/pipeline/auto_label'): (
        'the synchronous run with its defaults (no embed-missing, no VLM stage) over fully '
        'embedded seed items has nothing to write; its scoped reads are still swept, and the '
        'writing stages are covered by tests/curation/test_pipeline.py'
    ),
    ('POST', '/train/start'): _NO_TRAINER,
    ('POST', '/train/start_campaign'): _NO_TRAINER,
    ('PUT', '/models/{model_name}/sharing'): ('writes the model registry row in PostgreSQL'),
    **dict.fromkeys(_CONFIG_STORE_ROUTES, _CONFIG_STORE_IN_POSTGRES),
    ('POST', '/pause'): 'writes projects.paused_at in Postgres; tests/projects/test_pause_pg.py',
    ('POST', '/resume'): 'writes projects.paused_at in Postgres; tests/projects/test_pause_pg.py',
    ('POST', '/classes'): _CLASS_REGISTRY_IN_POSTGRES,
    ('PUT', '/classes/{class_id}'): _CLASS_REGISTRY_IN_POSTGRES,
    ('POST', '/classes/{class_id}/restore'): _CLASS_REGISTRY_IN_POSTGRES,
    ('POST', '/classes/{class_id}/deprecate'): _CLASS_REGISTRY_IN_POSTGRES,
    ('POST', '/classes/seed_from_detector'): _CLASS_REGISTRY_IN_POSTGRES,
    ('POST', '/bakeoff/run'): 'needs a resolvable contender model list, not seeded',
    ('POST', '/train/promote/{job_id}'): 'needs an exported best.onnx, not seeded',
    ('DELETE', '/models/{model_name}'): 'see EXPECTED_5XX: no live Triton to confirm the unload',
    ('POST', '/vlm/endpoints/active/rollback'): (
        'the seeded previous endpoint was deleted (409 previous_deleted, the marker this '
        'sweep plants); rollback success is covered by test_vlm_hot_switch_api.py'
    ),
    ('POST', '/prompt_packs/active/rollback'): (
        'a fresh per-slug config store has no prior activation to roll back to '
        '(409 no_previous); rollback success is covered by test_prompt_packs_router.py'
    ),
    ('POST', '/region_profiles/active/rollback'): (
        'a fresh per-slug config store has no prior activation to roll back to '
        '(409 no_previous); rollback success is covered by test_region_profiles_router.py'
    ),
    ('POST', '/ingest_profiles/active/rollback'): (
        'a fresh per-slug config store has no prior activation to roll back to '
        '(409 no_previous); rollback success is covered by test_ingest_profiles_router.py'
    ),
    ('POST', '/open_vocab/active/rollback'): (
        'a fresh per-slug config store has no prior activation to roll back to '
        '(409 no_previous); rollback success is covered by test_open_vocab_router.py'
    ),
}


# Long-lived SSE streams: the per-project delivery they serve is proven by
# the event checks below and tests/events/test_listener_fanout.py.
STREAMING_ROUTES: frozenset[str] = frozenset({f'{SCOPED}/events', f'{SCOPED}/pipeline/events'})

# Routes whose ``{job_id}`` is parsed as a uuid (a job row), so the sweep's marker id would be a 400.
UUID_JOB_ID: frozenset[tuple[str, str]] = frozenset(
    {
        ('POST', '/train/promote/{job_id}'),
        ('POST', '/train/cancel/{job_id}'),
        ('POST', '/jobs/{job_id}/retry'),
    }
)


# --- library routes ({L} = /library/...), swept against the library world (_library_world.py) ------
# A workspace project answers every one of them 409 project_not_library. Each route lane adds the rows
# of its own routes, keyed like the tables above.
LIBRARY_PREFIX = '/library/'
# Library routes outside `/library/`: the video choice is a library's (a workspace holds no videos) and sits with the
# processing choice of the photos.
LIBRARY_ONLY_PATHS: tuple[str, ...] = ('/processing/video',)


def is_library_route(path: str) -> bool:
    """Whether ``path`` (relative to the project) is a library route: swept against the library world, refused by a
    workspace."""
    return (
        path == LIBRARY_PREFIX.rstrip('/')
        or path.startswith(LIBRARY_PREFIX)
        or any(path == only or path.startswith(only + '/') for only in LIBRARY_ONLY_PATHS)
    )


# The request a library route needs to get past validation (``params`` or ``json``), given the
# world's path parameters (``LibraryWorld.params()``).
_RULE = {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
_SMART_ALBUM = {'title': 'sweep-smart', 'kind': 'smart_album', 'rule': _RULE}


def _timeline_document(image_id: str) -> dict[str, Any]:
    """A saved slideshow of one shot: the whole photo for 2.4 seconds, no title card, no music."""
    return {
        'version': 1,
        'preset': 'landscape_1080p',
        'fps': 30,
        'music': None,
        'title_card': None,
        'items': [
            {
                'image_id': image_id,
                'start_s': 0.0,
                'duration_s': 2.4,
                'transition': 'cut',
                'transition_s': 0.0,
                'motion': {'from': [0.0, 0.0, 1.0, 1.0], 'to': [0.0, 0.0, 1.0, 1.0]},
                'chapter_title': None,
                'caption': None,
            }
        ],
        'end_card': None,
    }


LIBRARY_REQUESTS: dict[tuple[str, str], Callable[[dict[str, str]], dict[str, Any]]] = {
    # the video choice: a valid body for each write; the PUT names revision 0 while the library's settings row
    # exists (its settings edit runs first), so it is refused as a conflict and writes nothing
    ('PUT', '/processing/video'): lambda _p: {'json': {'preset': 'full', 'expected_revision': 0}},
    ('POST', '/processing/video/preview'): lambda _p: {'json': {'preset': 'full'}},
    # plate text: the world's second photo holds a car with one read plate (b1); the edits name the car
    # (`vehicle_item`), the drawn plate lies inside it (LIBRARY_PATHS gives these routes that photo)
    ('PUT', '/library/photos/{image_id}/plate_text/{box_id}'): lambda p: {
        'params': {'vehicle_item': p['vehicle_item']},
        'json': {'text': 'TYPED77'},
    },
    ('DELETE', '/library/photos/{image_id}/plate_text/{box_id}'): lambda p: {
        'params': {'vehicle_item': p['vehicle_item']}
    },
    ('POST', '/library/photos/{image_id}/plate_text'): lambda _p: {
        'json': {'bbox_norm': DRAWN_BOX, 'text': 'DRAWN42'}
    },
    # chapter 12, prints: a contact sheet of two world photos from a selection of three (the third is a
    # candidate for the sheet's slot); the edit renames the document at the revision it holds
    ('POST', '/library/prints'): lambda p: {
        'json': {
            'kind': 'contact_sheet',
            'source': {
                'selection': {'image_ids': [p['member_image_id'], p['stack_pick_image_id']]}
            },
            'profile_id': 'office',
            'page_size_id': 'a4_portrait',
            'title': 'Sweep sheet',
            'options': {'kind': 'contact_sheet'},
        }
    },
    ('PUT', '/library/prints/{print_id}'): lambda _p: {
        'json': {'expected_revision': 0, 'title': 'Sweep print renamed', 'pages': []}
    },
    ('GET', '/library/prints/{print_id}/candidates'): lambda p: {
        'params': {'page_id': p['print_page_id'], 'slot_id': p['print_slot_id']}
    },
    # compare: the world's first two photos; a workspace answers 409, and another project's id is a 404
    ('GET', '/library/compare'): lambda p: {
        'params': {'image_ids': [p['image_id'], p['member_image_id']]}
    },
    # lane L-A3: the timeline
    ('GET', '/library/timeline/photos'): lambda _p: {'params': {'bucket': '2019-06'}},
    ('GET', '/library/photos/{image_id}/motion/playback'): lambda _p: {
        'params': {'supported': 'original'}
    },
    ('POST', '/library/photos/{image_id}/motion/playback'): lambda _p: {'json': {'mode': 'remux'}},
    # sharing (the owner's routes): the world holds a second person, a partner share and a link
    ('POST', '/library/partners'): lambda p: {
        'json': {'user_id': p['new_partner_user_id'], 'details': 'coarse'}
    },
    ('PATCH', '/library/partners/{partner_id}'): lambda _p: {'json': {'allow_download': False}},
    ('POST', '/library/shares/links'): lambda p: {
        'json': {'target': 'album', 'album_id': p['album_id'], 'details': 'coarse'}
    },
    ('PATCH', '/library/shares/links/{link_id}'): lambda _p: {'json': {'allow_download': False}},
    ('GET', '/library/timeline/locate'): lambda p: {'params': {'image_id': p['image_id']}},
    # lane L-A3: smart albums
    ('GET', '/library/smart_albums/{smart_album_id}/photos'): lambda _p: {
        'params': {'bucket': '2019-06'}
    },
    ('POST', '/library/smart_albums'): lambda _p: {'json': _SMART_ALBUM},
    # lane L-A3: facets
    ('GET', '/library/facets'): lambda _p: {'params': {'fields': ['year', 'keyword']}},
    ('POST', '/library/smart_albums/preview'): lambda _p: {'json': {'rule': _RULE}},
    ('PUT', '/library/smart_albums/{smart_album_id}'): lambda _p: {'json': _SMART_ALBUM},
    # lane L-M2: keywords (the media and track routes are proven in tests/library/test_media_selection.py
    # and test_geotag.py: POSTGRES_BACKED_PREFIXES)
    # lane L-V4: the video and track trash routes are under POSTGRES_BACKED_PREFIXES; another project's id is
    # skipped, never changed (tests/library/test_media_trash.py)
    ('POST', '/library/keywords'): lambda _p: {'json': {'name': 'sweep-new'}},
    ('PATCH', '/library/keywords/{keyword_id}'): lambda _p: {'json': {'name': 'sweep-renamed'}},
    # lane L-A1: marks, trash and restore name the world's first photo
    ('POST', '/library/photos/annotations'): lambda p: {
        'json': {'selection': {'image_ids': [p['image_id']]}, 'set': {'favourite': True}}
    },
    ('POST', '/library/photos/trash'): lambda p: {
        'json': {'selection': {'image_ids': [p['image_id']]}}
    },
    ('POST', '/library/photos/restore'): lambda p: {
        'json': {'selection': {'image_ids': [p['image_id']]}}
    },
    ('POST', '/library/trash/empty'): lambda _p: {'json': {'dry_run': True}},
    # lane L-P3: a dry run of a send of the world's first photo into a workspace of the sweep (alpha)
    ('POST', '/library/send_to_project'): lambda p: {
        'json': {
            'selection': {'image_ids': [p['image_id']]},
            'target': {'slug': 'alpha'},
            'dry_run': True,
        }
    },
    # memories: the world's memory holds its first two photos; the first is taken out, the second stays
    ('PATCH', '/library/memories/{memory_id}'): lambda _p: {
        'json': {'title': 'sweep-renamed', 'expected_revision': 1}
    },
    ('POST', '/library/memories/{memory_id}/photos/remove'): lambda p: {
        'json': {'image_ids': [p['image_id']]}
    },
    ('PUT', '/library/memories/{memory_id}/timeline'): lambda p: {
        'json': {'timeline': _timeline_document(p['member_image_id']), 'expected_revision': 0}
    },
    ('POST', '/library/events/rebuild'): lambda _p: {'json': {'scope': 'incremental'}},
    # camera clocks: the world names no camera body, so a clock for a well-formed id nobody owns is a 404
    # (LIBRARY_REFUSED), and so is a pair whose second photo no library holds
    ('PUT', '/library/cameras/{camera_id}/clock'): lambda _p: {
        'json': {
            'segments': [{'raw_from': None, 'raw_to': None, 'offset_seconds': 60}],
            'expected_revision': 0,
        }
    },
    ('POST', '/library/cameras/clock_from_pair'): lambda p: {
        'json': {'reference_image_id': p['image_id'], 'image_id': '0' * 31 + '1'}
    },
    ('POST', '/library/memories/from_prompt'): lambda _p: {
        'json': {'prompt': 'the beach in summer', 'length': 'standard'}
    },
    # the holidays of a year (no country is set, so the list is empty)
    ('GET', '/library/holidays'): lambda _p: {'params': {'year': 2019}},
    # assisted culling: a dry run of the first photo, and the profile saved from nothing (revision 0)
    ('POST', '/library/culling/apply'): lambda p: {
        'json': {
            'selection': {'image_ids': [p['image_id']]},
            'accept': 'both',
            'dry_run': True,
        }
    },
    ('PUT', '/library/culling/profile'): lambda _p: {
        'json': {'thresholds': {}, 'weights': {}, 'expected_revision': 0}
    },
    # the library holds the install's encoder (PE); choosing the other is a real switch. It saves the choice in the
    # settings row (revision +1) and queues the re-embed builds; the path 'library/encoder' sorts before
    # 'library/settings', so the settings edit below names the revision after the choice
    ('PUT', '/library/encoder'): lambda p: {
        'json': {'encoder': 'mobileclip', 'expected_revision': int(p['settings_revision'])}
    },
    ('PATCH', '/library/settings'): lambda p: {
        'json': {
            'memories_enabled': True,
            'storage_tree': True,
            'expected_revision': int(p['settings_revision']) + 1,
        }
    },
    # stacks: the world's stack holds its third and fourth photos; a new one joins the last two
    ('POST', '/library/stacks'): lambda p: {
        'json': {'image_ids': [p['new_stack_image_id'], p['new_stack_other_image_id']]}
    },
    ('POST', '/library/stacks/{group_id}/keep_top'): lambda _p: {'json': {'dry_run': True}},
    ('POST', '/library/stacks/{group_id}/top'): lambda p: {
        'json': {
            'image_id': p['stack_pick_image_id'],
            'expected_revision': int(p['stack_revision']),
        }
    },
    # lane L-A6: the library map and search suggestions
    ('GET', '/library/map/cells'): lambda _p: {'params': {'zoom': 3}},
    ('GET', '/library/search/suggest'): lambda _p: {'params': {'q': 'lis'}},
    ('GET', '/library/search/understand'): lambda _p: {'params': {'q': 'photos in lisbon 2019'}},
    ('POST', '/library/search/ask'): lambda _p: {'json': {'question': 'photos in lisbon 2019'}},
    # the memory's own hand adds: the fifth photo of the world is processed and not yet in it
    ('POST', '/library/memories/{memory_id}/photos'): lambda p: {
        'json': {'image_ids': [p['new_stack_image_id']]}
    },
    # the person's first look at a memory shown today, and the viewer's report of a photo it showed
    ('POST', '/library/photos/viewed'): lambda p: {'json': {'image_ids': [p['member_image_id']]}},
    ('PATCH', '/library/memories_ranking'): lambda _p: {'json': {'state': 'off'}},
    ('PATCH', '/library/events/{event_id}'): lambda _p: {
        'json': {'note': 'sweep note', 'expected_revision': 1}
    },
    # the album of a calendar entry (CALENDAR_ALBUM_ROUTES): the second photo is added, then taken out
    ('POST', '/library/smart_albums/{smart_album_id}/photos'): lambda p: {
        'json': {'image_ids': [p['member_image_id']]}
    },
    ('POST', '/library/smart_albums/{smart_album_id}/photos/remove'): lambda p: {
        'json': {'image_ids': [p['member_image_id']]}
    },
    ('PATCH', '/library/smart_albums/{smart_album_id}/mode'): lambda _p: {
        'json': {'mode': 'add_only'}
    },
    # lane L-C4b: a render of the world's memory (the render and its file are the world's own)
    ('POST', '/library/memories/{memory_id}/renders'): lambda _p: {
        'json': {'preset': 'landscape_1080p'}
    },
    # lane L-C4b: a track upload (the delete takes the world's own track, the list and the
    # suggestion need nothing more)
    ('POST', '/library/music'): lambda _p: {
        'files': {
            'file': ('sweep-upload.mp3', b'ID3\x04\x00\x00\x00\x00\x00\x00sweep', 'audio/mpeg')
        },
        'data': {
            'title': 'sweep-upload',
            'artist': 'sweep',
            'licence': 'own',
            'licence_url': 'https://example.org/own',
        },
    },
    # rules with actions: the world's rule is saved again, previewed, run and (last) deleted
    ('PUT', '/library/automations/{rule_id}'): lambda _p: {'json': rule_body('Sweep rule renamed')},
    ('POST', '/library/automations/{rule_id}/preview'): lambda _p: {'json': rule_body()},
    # the phone's own routes (LIBRARY_ACTORS): the first device reports and is forgotten, the second is the one
    # the feed, the acknowledgements and the backup checks name
    ('PUT', '/library/phone/devices/{device_id}'): lambda _p: {
        'json': {
            'name': 'Sweep phone',
            'platform': 'ios',
            'os_version': '18.2',
            'app_version': '1.0.0',
            'backed_up': 3,
            'waiting': 1,
            'failed': 0,
            'last_backup_at': None,
            'last_error': None,
            'settings': {},
        }
    },
    ('POST', '/library/phone/sync/stream'): lambda p: {
        'json': {'device_id': p['sync_device_id'], 'kinds': ['photo.v2']}
    },
    ('POST', '/library/phone/sync/ack'): lambda p: {
        'json': {'device_id': p['sync_device_id'], 'acks': ['photo.v2:1:0:0']}
    },
    ('DELETE', '/library/phone/sync/ack'): lambda p: {
        'json': {'device_id': p['sync_device_id'], 'kinds': ['photo.v2']}
    },
    ('POST', '/library/phone/hints'): lambda p: {
        'json': {
            'device_id': p['sync_device_id'],
            'items': [
                {
                    'image_id': p['member_image_id'],
                    'kind': 'labels',
                    'model': 'Vision, iOS 26.1',
                    'payload': {'labels': [{'label': 'beach', 'confidence': 0.9}]},
                }
            ],
        }
    },
    ('GET', '/library/phone/title_requests'): lambda p: {
        'params': {'device_id': p['sync_device_id']}
    },
    ('POST', '/library/phone/title_drafts'): lambda p: {
        'json': {
            'device_id': p['sync_device_id'],
            'items': [{'memory_id': p['memory_id'], 'facts_revision': 1, 'draft': 'Sweep title'}],
        }
    },
    ('POST', '/library/phone/photos/redaction'): lambda p: {
        'json': {'image_ids': [p['member_image_id']]}
    },
    ('POST', '/library/phone/backup/check'): lambda p: {
        'json': {
            'device_id': p['sync_device_id'],
            'items': [{'ref': 'sweep-1', 'image_id': p['member_image_id']}],
        }
    },
    ('POST', '/library/phone/backup/verify'): lambda p: {
        'json': {
            'device_id': p['sync_device_id'],
            'items': [{'ref': 'sweep-1', 'image_id': p['member_image_id'], 'sha256': 'ab' * 32}],
        }
    },
    # a zip of the second photo (the location choice every policy allows)
    ('POST', '/library/exports/zip/estimate'): lambda p: {
        'json': {'parts': [{'image_ids': [p['member_image_id']]}]}
    },
    # the template every export is stamped with: saved from nothing (revision 0)
    ('PUT', '/library/exports/template'): lambda _p: {
        'json': {
            'creator': 'Sweep Author',
            'rights': None,
            'credit': None,
            'usage_terms': None,
            'expected_revision': 0,
        }
    },
    ('POST', '/library/exports/zip'): lambda p: {
        'json': {'parts': [{'image_ids': [p['member_image_id']]}], 'location': 'drop'}
    },
    # the locked folder (LIBRARY_ACTORS): the eighth photo goes in, the seventh (locked in the world) comes out
    ('POST', '/library/locked/move_in'): lambda p: {
        'json': {'selection': {'image_ids': [p['move_in_image_id']]}, 'dry_run': False}
    },
    ('POST', '/library/locked/move_out'): lambda p: {
        'json': {'selection': {'image_ids': [p['locked_image_id']]}, 'dry_run': False}
    },
    ('POST', '/library/health_report/{finding_id}/dismiss'): lambda _p: {
        'json': {'dismissed': True}
    },
    # a dry run over the world's stack
    ('POST', '/library/cleanup/merge'): lambda p: {
        'json': {'stack_ids': [p['group_id']], 'dry_run': True}
    },
    # the eighth photo: an import's text queues the photo's place for the geocoder, and a photo with a stage
    # pending is not yet allowed in a created output (the memory and the print take the others)
    ('POST', '/library/imports/{kind}/batch'): lambda p: {
        'json': {
            'items': [
                {
                    'subject_kind': 'photo',
                    'source_ref': 'Google Photos/Sweep/IMG_0001.JPG',
                    'image_id': p['move_in_image_id'],
                    'description': 'The sweep import',
                    'favourite': True,
                }
            ]
        }
    },
    ('POST', '/library/photos/{image_id}/faces'): lambda _p: {
        'json': {'box': [0.1, 0.1, 0.4, 0.4], 'name': 'Sweep person'}
    },
    ('POST', '/library/quarantine/restore'): lambda _p: {'json': {'item_ids': ['0' * 64]}},
    ('POST', '/library/queues/{queue}/clear_failed'): lambda _p: {'json': {'confirm_count': 1}},
    ('POST', '/library/search/save'): lambda _p: {
        'json': {'title': 'Sweep saved search', 'filter': {'favourite': True}}
    },
    ('POST', '/library/stages/{stage}/run'): lambda _p: {},
}
CALENDAR_ALBUM_ROUTES: frozenset[tuple[str, str]] = frozenset({
    ('GET', '/library/smart_albums/{smart_album_id}/candidates'),
    ('POST', '/library/smart_albums/{smart_album_id}/photos'),
    ('POST', '/library/smart_albums/{smart_album_id}/photos/remove'),
    ('PATCH', '/library/smart_albums/{smart_album_id}/mode'),
})  # fmt: skip
"""The routes that act on the album of a calendar entry: they take the world's ``calendar_album_id`` where a
rule album's route takes ``smart_album_id``, since any other kind of album answers them 409."""
LIBRARY_QUEUES_FIRST: dict[tuple[str, str], str] = {
    ('POST', '/library/memories/{memory_id}/refresh'): 'library_memory_refresh',
    ('POST', '/library/prints'): 'library_print_layout',
}
"""Mutating library routes that run before the other writes, with the kind of job each queues. The refresh of
a memory shares its exclusive group with the build, which the sweep also calls, and no worker runs here: the
refresh goes first and the sweep cancels its queued job (as the cancel of a queued job does) so the build
queues too. A new print document queues its layout job the same way: the relayout of the world's document
(which runs after its edit and its export) would find the layout group held."""
LIBRARY_PLATES_OFF_LAST: frozenset[tuple[str, str]] = frozenset(
    {('POST', '/library/plate_text/purge')}
)
"""Routes that answer only a library whose plate reading is off (409 ``plate_text_still_on`` otherwise), while
every other plate route answers only one that is on: they run after all the others, and the sweep turns the
library's plate reading off just before (``turn_plate_text_off``)."""
LIBRARY_ACTORS: dict[tuple[str, str], str] = {
    ('PUT', '/library/phone/devices/{device_id}'): PHONE,
    ('DELETE', '/library/phone/devices/{device_id}'): PHONE,
    ('POST', '/library/phone/hints'): PHONE,
    ('GET', '/library/phone/title_requests'): PHONE,
    ('POST', '/library/phone/title_drafts'): PHONE,
    ('POST', '/library/phone/backup/check'): PHONE,
    ('POST', '/library/phone/backup/verify'): PHONE,
    ('GET', '/library/locked/photos'): UNLOCKED,
    ('POST', '/library/locked/move_out'): UNLOCKED,
}
"""The routes that cannot answer the install owner's browser session, with who calls them (``_library_actors.py``)."""
LIBRARY_PERSON_ROUTES: frozenset[tuple[str, str]] = frozenset({
    ('GET', '/library/partners'),
    ('POST', '/library/partners'),
    ('PATCH', '/library/partners/{partner_id}'),
    ('DELETE', '/library/partners/{partner_id}'),
    ('POST', '/library/shares/links'),
    ('PATCH', '/library/shares/links/{link_id}'),
    ('POST', '/library/shares/links/{link_id}/rotate'),
    ('DELETE', '/library/shares/links/{link_id}'),
})  # fmt: skip
"""The sharing routes that write an audit row: they are called as the library owner, a person of the database,
because the audit row is read back through a policy that only a bound person (not the system) passes."""
LIBRARY_PATHS: dict[tuple[str, str], dict[str, str]] = {
    ('GET', '/library/photos/{image_id}/plate_text'): {'image_id': 'member_image_id'},
    ('PUT', '/library/photos/{image_id}/plate_text/{box_id}'): {'image_id': 'member_image_id'},
    ('DELETE', '/library/photos/{image_id}/plate_text/{box_id}'): {'image_id': 'member_image_id'},
    ('POST', '/library/photos/{image_id}/plate_text'): {'image_id': 'member_image_id'},
    ('POST', '/library/photos/{image_id}/lookup'): {'image_id': 'member_image_id'},
    ('GET', '/library/photos/{image_id}/lookup/{job_id}'): {'image_id': 'member_image_id'},
    ('POST', '/library/photos/{image_id}/faces'): {'image_id': 'member_image_id'},
    ('GET', '/library/search/ask/{job_id}'): {'job_id': 'ask_job_id'},
}
"""Path parameters that take another value of the world than their name says: the trash route takes the first
photo before these routes run, and the world's look-up is of the second."""
LIBRARY_REFUSED: dict[tuple[str, str], tuple[int, str, str]] = {
    ('PUT', '/processing/video'): (
        409,
        'revision_conflict',
        (
            'the sweep names settings revision 0 on a library that has a settings row, so nothing is written and '
            'the revisions the other bodies name stay valid; the write is in '
            'tests/curation/test_video_processing_routes.py and the row in the database tier'
        ),
    ),
    ('PUT', '/library/cameras/{camera_id}/clock'): (
        404,
        'not_found',
        (
            "the world's photos name no camera body, so the id the sweep gives names none in any library; the "
            'clock of a real body is in tests/library/test_camera_clock_service.py and the database tier'
        ),
    ),
    ('POST', '/library/cameras/clock_from_pair'): (
        404,
        'not_found',
        (
            'the second photo of the pair is one no library holds, so the answer is the 404 of a photo the '
            'library does not show; the pair of two real photos is in tests/library/test_camera_clock_service.py'
        ),
    ),
    ('POST', '/library/memories/{memory_id}/title_draft/use'): (
        404,
        'not_found',
        'the world memory has no title draft on offer (no phone drafted one); the use of a draft is in tests/phone/test_title_drafts.py',
    ),
    ('POST', '/library/memories/{memory_id}/title_draft/dismiss'): (
        404,
        'not_found',
        'the world memory has no title draft on offer (no phone drafted one); the dismissal is in tests/phone/test_title_drafts.py',
    ),
    ('POST', '/library/photos/{image_id}/lookup'): (
        409,
        'vlm_not_configured',
        (
            "the world has no active model to ask; the photo is found first (404 for another library's), "
            'so the refusal reads the library; the answer of a look-up is in '
            'tests/library/test_photo_lookup.py'
        ),
    ),
    ('GET', '/library/photos/{image_id}/motion/playback'): (
        404,
        'the photo has no motion clip',
        (
            'the world holds no Live or motion photo, so the photo asked about has no clip to plan; the '
            'plan of a clip is in tests/library/test_motion_photos.py'
        ),
    ),
    **{
        ('GET', f'/library/phone/shared/{{share_id}}/photos/{{image_id}}/{kind}'): (
            404,
            'share_not_found',
            (
                "the world is nobody's recipient: an album shared with the person is another library's; "
                'the shared picture routes are proven against one in tests/phone/test_shared_media.py'
            ),
        )
        for kind in ('thumbnail', 'preview', 'download')
    },
    ('POST', '/library/photos/{image_id}/motion/playback'): (
        404,
        'the photo has no motion clip',
        (
            'the world holds no Live or motion photo, so the photo asked about has no clip to prepare a copy '
            'of; the preparation of a copy is in tests/library/test_motion_photos.py'
        ),
    ),
}
"""Routes that answer a served refusal in the world, with the status, the error code and the reason: the sweep
asserts that very refusal and no other, so a 404 for a photo it cannot find still fails."""
# Mutating library routes that write no row, with the reason.
LIBRARY_NO_WRITE: dict[tuple[str, str], str] = {
    ('POST', '/library/phone/title_drafts'): (
        'the draft names the revision the phone read (1), and the memory of the world is edited by routes that run '
        'before this one, so the draft is refused as stale (200, `refused`); a stored draft is in '
        'tests/phone/test_title_drafts.py'
    ),
    (
        'POST',
        '/processing/video/preview',
    ): 'resolves a proposed video choice for the view; writes nothing',
    ('DELETE', '/library/shares/links/{link_id}/uploads'): (
        "moves the photos guests added through the link to the trash; the world's link has none"
    ),
    (
        'POST',
        '/library/automations/{rule_id}/preview',
    ): 'a read with a rule in its body (READ_ONLY_POST)',
    ('POST', '/library/phone/sync/stream'): 'a read: the feed since the last acknowledgement',
    (
        'POST',
        '/library/phone/photos/redaction',
    ): 'a read: what to draw over the thumbnails of a grid',
    ('POST', '/library/points/install'): (
        'queues a deployment-wide job (a row with no project), which no library owns; the install is in '
        'tests/library/test_points_install_guard.py'
    ),
    ('POST', '/library/queues/{queue}/pause'): (
        'the hold is deployment-wide (a row with no project), which no library owns'
    ),
    ('POST', '/library/phone/hints'): (
        'writes a phone_hints row, which the witness does not count; the hints are in tests/phone/test_hints.py'
    ),
    ('POST', '/library/search/ask'): (
        'queues the job that reads the question, a row the witness does not count; the answer is in '
        'tests/library/test_search_ask.py'
    ),
    ('POST', '/library/phone/backup/check'): 'planning only: which of the files the library holds',
    ('POST', '/library/phone/backup/verify'): 'a read: whether each stored copy is safe',
    ('POST', '/library/exports/zip/estimate'): 'a read: the size of the zip and the choices',
    ('POST', '/library/cleanup/merge'): 'dry run: the stacks it would merge are counted',
    ('POST', '/library/quarantine/restore'): (
        'nothing in the world is quarantined, so no file moves and no row changes; the moves back are in '
        'tests/library/test_quarantine.py'
    ),
    ('POST', '/library/smart_albums/preview'): 'a read with a rule in its body (READ_ONLY_POST)',
    ('POST', '/library/trash/empty'): 'dry run: the counts and the copies a model keeps',
    ('POST', '/library/photos/restore'): 'restores what the trash holds; the world has none yet',
    ('POST', '/library/send_to_project'): 'dry run: the counts of what a send would copy',
    ('POST', '/library/operations/{op_id}/undo'): (
        "the world's operation holds no claim: the route only marks it undone"
    ),
    ('POST', '/library/culling/apply'): 'dry run: the marks it would write are counted',
    ('PUT', '/library/culling/profile'): (
        'writes a configuration revision and queues the new ranking, rows the witness does not count'
    ),
    ('PATCH', '/library/settings'): 'writes the settings row, which the witness does not count',
    (
        'POST',
        '/library/stacks/{group_id}/keep_top',
    ): 'dry run: the photos it would trash are counted',
    ('PATCH', '/library/memories_ranking'): (
        "the world's ranking is off and was never fitted, so switching it off changes nothing; the switches "
        'that save the document are in tests/library/test_memory_ranking.py'
    ),
    (
        'POST',
        '/library/memories_ranking/fit',
    ): 'queues a job (a row of jobs); the job fits the weights',
    ('POST', '/library/memories/{memory_id}/refresh'): (
        'queues a job (a row of jobs); the job rebuilds the memory from the photos'
    ),
    ('POST', '/library/memories/build'): 'queues a job (a row of jobs); the job makes the memories',
    ('POST', '/library/memories/from_prompt'): (
        'queues a job (a row of jobs); the job makes the memory from the words'
    ),
    ('POST', '/library/events/rebuild'): 'queues a job (a row of jobs); the job groups the events',
    ('POST', '/library/encoder/re_embed'): (
        "the world's library is on the install's encoder, so nothing is queued (200); the queued "
        'case is in tests/library/test_library_encoder_route.py'
    ),
    ('POST', '/library/sidecars/export'): (
        'queues a job (a row of jobs); the sidecar files are made by the front in the store'
    ),
}
