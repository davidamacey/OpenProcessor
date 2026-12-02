"""Startup guard for retired env-var names.

Every rename below is a **clean break** -- no aliases are read. A leftover
retired name is not silently ignored (that would look like a working config
that quietly does nothing, e.g. a stale ``SAM3_URL`` turning the segmenter
off with no error): :func:`reject_retired_env`, called at every process entry
point (``src/app/lifespan.py``'s lifespan, ``scripts/curation/worker/__main__.py``,
``scripts/curation/vlm_worker.py``'s ``main()``, the bake-off evaluator's
``scripts/curation/bakeoff/bakeoff_runner.py`` ``main()``), raises
``RuntimeError`` naming the replacement for every retired name still set.

This module necessarily spells the retired names, so it (and its test)
are allowlisted from the naming-leak scan.
"""

from __future__ import annotations

from src.config.env import env_is_set


# Old name -> new name. A value starting with ``removed:`` marks a setting
# with no one-to-one replacement and says what to use instead.
_REMOVED = 'removed:'
_BAKEOFF_TARGET_REMOVED = (
    f'{_REMOVED} bake-offs score every class; restrict with OP_BAKEOFF_PROFILE_CLASS_FILTER'
)
_FEATURE_OUTPUT_REMOVED = f'{_REMOVED} the profile feature_output field was removed'
RETIRED_ENV: dict[str, str] = {
    'OP_DB_BACKUP_INTERVAL_H': (
        f'{_REMOVED} the schedule is set per backup target on the Backup page'
    ),
    'OP_DB_BACKUP_DIR': 'OP_BACKUP_DIR',
    'OP_DB_BACKUP_KEEP': (f'{_REMOVED} retention is set per backup target on the Backup page'),
    'OP_TRITON_URL': 'TRITON_URL',
    'OP_AUTO_LABEL_STATE_DIR': (
        f'{_REMOVED} auto-label state is the jobs table; a clustering run is a partition row'
    ),
    'OP_IVF_RETRAIN_CHECK_S': (
        f'{_REMOVED} the IVF retrain is a cluster_run started by the periodic cluster refresh'
    ),
    'OP_IVF_RETRAIN_GROWTH': (
        f'{_REMOVED} the retrain rule is the cluster profile refresh.growth_threshold'
    ),
    'OP_IVF_RETRAIN_MIN_INTERVAL_S': (
        f'{_REMOVED} the retrain interval is the cluster profile refresh.retry_backoff_s'
    ),
    'OP_MAX_REFINE_MEMBERS': (
        f'{_REMOVED} the per-cluster AHC refine is gone; the assist loop splits a node itself'
    ),
    'OP_PE_TEXT_BACKEND': (
        f'{_REMOVED} the PE text tower runs on Triton only; OP_PE_TEXT_TRITON_MODEL names the model'
    ),
    'OP_PE_TEXT_ONNX_PATH': (
        f'{_REMOVED} the PE text tower runs on Triton only; there is no in-process ONNX backend'
    ),
    'OP_PE_TEXT_ORT_THREADS': (
        f'{_REMOVED} the in-process ONNX Runtime session is gone; Triton sizes its own instances'
    ),
    'OP_RESIDUAL_EMBEDDING_FIELD': (
        f'{_REMOVED} the vector field is the primary space of the project embedding registry'
    ),
    'OP_CLUSTER_REFRESH_GROWTH_THRESHOLD': (
        f'{_REMOVED} the growth rule is the cluster profile refresh.growth_threshold'
    ),
    'OP_CLUSTER_REFRESH_MAX_DEFERRAL_S': (
        f'{_REMOVED} the deferral bound is the cluster profile refresh.max_deferral_s'
    ),
    'OP_CLUSTER_REFRESH_RETRY_BACKOFF_S': (
        f'{_REMOVED} the retry backoff is the cluster profile refresh.retry_backoff_s'
    ),
    'OP_CLUSTER_REFRESH_AUTO_LABEL': (
        f'{_REMOVED} the periodic refresh starts a cluster_run, never the auto-label job'
    ),
    'VLM_URL': 'OP_VLM_URL',
    'GEMMA_URL': 'OP_VLM_URL',
    'OPENWEBUI_BASE_URL': 'OP_VLM_URL',
    'OPENWEBUI_MODEL': 'OP_VLM_MODEL',
    'OPENWEBUI_API_KEY': 'OP_VLM_API_KEY',
    'VLM_IMAGES_PER_CALL': 'OP_VLM_OPEN_IMAGES_PER_CALL',
    'GEMMA_IMAGES_PER_CALL': 'OP_VLM_OPEN_IMAGES_PER_CALL',
    'VLM_HTTPX_MAX_CONNECTIONS': 'OP_VLM_HTTPX_MAX_CONNECTIONS',
    'GEMMA_HTTPX_MAX_CONNECTIONS': 'OP_VLM_HTTPX_MAX_CONNECTIONS',
    'VLM_HTTPX_KEEPALIVE': 'OP_VLM_HTTPX_KEEPALIVE',
    'GEMMA_HTTPX_KEEPALIVE': 'OP_VLM_HTTPX_KEEPALIVE',
    'SAM3_URL': 'OP_SEGMENTER_URL',
    'SAM3_URLS': 'OP_SEGMENTER_URLS',
    'SAM3_HTTPX_MAX_CONNECTIONS': 'OP_SEGMENTER_HTTPX_MAX_CONNECTIONS',
    'SAM3_HTTPX_KEEPALIVE': 'OP_SEGMENTER_HTTPX_KEEPALIVE',
    'SAM3_SKIP_VLM_VERIFY_SCORE': 'OP_SEGMENTER_SKIP_VERIFY_SCORE',
    'SAM3_SKIP_GEMMA_VERIFY_SCORE': 'OP_SEGMENTER_SKIP_VERIFY_SCORE',
    'SAM_WORKER_VLM_CONCURRENCY': 'OP_REGION_WORKER_VLM_CONCURRENCY',
    'SAM_WORKER_GEMMA_CONCURRENCY': 'OP_REGION_WORKER_VLM_CONCURRENCY',
    'SAM_WORKER_VLM_VISIBLE_CONCURRENCY': 'OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY',
    'SAM_WORKER_GEMMA_VISIBLE_CONCURRENCY': 'OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY',
    'SAM_WORKER_METRICS_PORT': 'OP_REGION_WORKER_METRICS_PORT',
    'OP_REGION_DETECTION_SAM_TEXT_PROMPT': 'OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT',
    'GEMMA_CROP_CACHE_DIR': f'{_REMOVED} derived files live in the store; there is no crop cache',
    # The backbone embedding field and its dual-head export were removed.
    'OP_BACKBONE_EMBEDDING_DIM': f'{_REMOVED} the backbone_embedding field no longer exists',
    # DetectionProfile.feature_output went with the backbone embedding.
    'OP_INGEST_PRIMARY_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    'OP_INGEST_SECONDARY_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    'OP_REGION_DETECTION_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    # Profiles lost the single target class.
    'OP_BAKEOFF_PROFILE_TARGET_CLASS_ID': _BAKEOFF_TARGET_REMOVED,
    'OP_BAKEOFF_PROFILE_TARGET_CLASS_NAME': _BAKEOFF_TARGET_REMOVED,
    # Events moved from a JSONL file bus to the PostgreSQL events table with a Valkey wake-up.
    'OP_EVENT_BUS': f'{_REMOVED} events are rows in PostgreSQL; there is no file bus',
    'OP_EVENT_LOG_MAX_BYTES': f'{_REMOVED} events are rows in PostgreSQL, trimmed after 24 hours',
    'OP_REGION_DRAIN_STATE_DIR': f'{_REMOVED} the drain streak is the region_drain row of project_state',
    # Bulk-ingest runs, sources and queues are PostgreSQL rows, not files.
    'OP_BULK_INGEST_DIR': f'{_REMOVED} runs are bulk_ingest_run jobs and queues are PostgreSQL rows',
    # The open_vocab_drain job is exclusive per project, so no drain's pending stamp is ever reclaimed.
    'OP_OPEN_VOCAB_STALE_S': f'{_REMOVED} one exclusive open_vocab_drain job takes every pending image',
    # The VLM endpoint registry is a PostgreSQL table, not an OpenSearch index.
    'OP_GLOBAL_CONFIGS_INDEX': f'{_REMOVED} the endpoint registry is stored in PostgreSQL',
    # The project records are PostgreSQL rows, not an OpenSearch index.
    'OP_PROJECTS_INDEX': f'{_REMOVED} projects are rows in PostgreSQL; there is no projects index',
    # A combine is a jobs row with combine_runs beside it, not a directory of job files.
    'OP_COMBINE_JOBS_DIR': f'{_REMOVED} a combine is a row in jobs; there is no job directory',
    # A dataset import is a dataset_imports row and a jobs row, its ledger rows in the database.
    'OP_DATASET_IMPORTS_DIR': f'{_REMOVED} an import is rows in PostgreSQL, not a directory',
    # The trainer is a gpu_train queue consumer; the API asks the broker, not the Docker socket.
    'OP_GPU_ARBITER_TRAINER_CONTAINER': (
        f'{_REMOVED} the API finds the trainer as a consumer of the gpu_train queue'
    ),
    # A model export is a jobs row on the gpu_export queue, not a task file.
    'EXPORT_TASK_DIR': f'{_REMOVED} model-export tasks are job rows; read them at GET /models/export/{{task_id}}',
    # Reprocess, assist, assist-loop, probe, select, viz and scores runs are jobs rows.
    **dict.fromkeys(
        (
            'OP_REPROCESS_JOBS_DIR',
            'OP_ASSIST_JOBS_DIR',
            'OP_ASSIST_LOOP_JOBS_DIR',
            'OP_PROBE_JOBS_DIR',
            'OP_SELECT_JOBS_DIR',
            'OP_VIZ_JOBS_DIR',
            'OP_SCORES_STATE_DIR',
        ),
        f'{_REMOVED} the run is a jobs row; there is no job directory',
    ),
    # Chapter 2: the record store replaced the per-project search indexes.
    'OP_PROJECT_INDEX_PREFIX': (
        f'{_REMOVED} projects own no search index; the old indexes are listed in '
        'docs-site/docs/operations/storage.mdx'
    ),
    # The search service left the product (chapter 4, stage 3): records, vectors and text live in PostgreSQL.
    **dict.fromkeys(
        (
            'OPENSEARCH_URL',
            'OPENSEARCH_INDEX',
            'OPENSEARCH_TIMEOUT',
            'OPENSEARCH_HEAP',
            'OPENSEARCH_PORT',
            'OPENSEARCH_IMAGE',
            'OPENSEARCH_DASHBOARDS_PORT',
            'OPENSEARCH_DASHBOARDS_IMAGE',
            'OP_OPENSEARCH_DATA',
            'OP_DASHBOARDS_URL',
            'OP_DASHBOARDS_PORT',
        ),
        f'{_REMOVED} the product runs no search service; records, vectors and text are in PostgreSQL',
    ),
    **dict.fromkeys(
        (
            'OP_REGION_FIELD_PREFIX',
            'OP_REGION_FIELD_STATUS',
            'OP_REGION_FIELD_REASON',
            'OP_REGION_FIELD_REJECTION_REASON',
            'OP_REGION_FIELD_VALIDATED',
            'OP_REGION_FIELD_AUTO_CONFIRMED',
            'OP_REGION_FIELD_VERIFIED',
            'OP_REGION_FIELD_VERIFIED_AT',
            'OP_REGION_FIELD_VERIFIER',
            'OP_REGION_FIELD_VERIFIER_VERSION',
            'OP_REGION_FIELD_VISIBLE',
            'OP_REGION_FIELD_DETECTOR_CHAIN',
            'OP_REGION_FIELD_DETECTED_AT',
            'OP_REGION_FIELD_PROFILE',
            'OP_REGION_FIELD_PROFILE_REVISION',
            'OP_REGION_FIELD_BOXES',
            'OP_REGION_FIELD_BOXES_STATE',
            'OP_REGION_FIELD_BOX_EMBEDDINGS',
            'OP_REGION_FIELD_COUNT',
            'OP_REGION_FIELD_REJECTED_COUNT',
            'OP_REGION_FIELD_MAX_SCORE',
            'OP_REGION_FIELD_SET_COMPLETE',
            'OP_REGION_FIELD_REVISION',
            'OP_REGION_FIELD_BOX_SEQ',
            'OP_REGION_FIELD_CLASS_ID',
            'OP_REGION_FIELD_LABEL_SOURCE',
            'OP_REGION_FIELD_PAIRING',
            'OP_REGION_FIELD_SKIP_VERIFY',
            'OP_REGION_FIELD_GATE_SKIP',
            'OP_REGION_FIELD_STATUS_BEFORE_REQUEUE',
        ),
        f'{_REMOVED} region fields are record columns; there is nothing to rename',
    ),
    'OP_FIELD_COVERAGE_TTL_S': f'{_REMOVED} the field-coverage cache was removed with the project indexes',
    'OP_IMAGE_COUNTS_SWEEP_PER_TICK': f'{_REMOVED} image counts are record rows; there is no sweep',
    'OP_SHARDS_PER_HEAP_GB': f'{_REMOVED} there is no per-project index, so there is no shard budget',
    'OP_TRAIN_JOBS_DIR': f'{_REMOVED} a training run is a training_runs row; there is no job directory',
    'OP_BAKEOFF_JOBS_DIR': f'{_REMOVED} bake-offs are bakeoff jobs; there is no job directory',
    # The pause sentinel file is gone: the VLM workers read deployment_settings
    # ('vlm_paused_for_training'), which the GPU arbiter tick and `openprocessor vlm use` write.
    'OP_PAUSE_SENTINEL': f'{_REMOVED} the VLM workers read the GPU claim from the database',
    'OP_WORKER_PAUSE_SENTINEL': f'{_REMOVED} the detection worker reads the GPU claim from the database',
    'OP_PAUSE_SENTINEL_TTL_S': f'{_REMOVED} a stale `vlm use` pause expires inside the database record',
    'OP_CROP_DUP_THRESHOLD': (
        f'{_REMOVED} the bucketed near-duplicate scorer is gone; near duplicates are run-scoped '
        'groups configured by a near_dup_profile'
    ),
    'OP_INGEST_GPU_MIN_MEGAPIXELS': (
        f'{_REMOVED} the frame engine decodes every image; OP_FRAME_ENGINE_MIN_MEGAPIXELS sets '
        'where its nvJPEG route starts'
    ),
    'GPU_IMAGE_PREP_MODEL': (
        f'{_REMOVED} the GPU decode is the frame-engine service; the API finds it at '
        'OP_FRAME_ENGINE_URL'
    ),
    'OP_FRAME_ENGINE_SWITCH_INTERVAL_MS': (
        f'{_REMOVED} the engine is native and has no interpreter lock to tune'
    ),
    'OP_INGEST_READ_THREADS': (
        f'{_REMOVED} the front hashes a photo and the engine reads it by key; the API reads no photo file'
    ),
    'OP_SEARCH_IMAGE_MAX_PIXELS': (f"{_REMOVED} the engine's size limit answers the 413"),
    'OP_INGEST_INFLIGHT_MB': (
        f'{_REMOVED} the engine decodes every photo; the API holds no decoded pixels to bound'
    ),
    'OP_INGEST_GPU_DECODE': (
        f'{_REMOVED} the frame engine decodes every photo; the API has no host stage to fall back to'
    ),
    # The tmpfs crop cache is gone: the engine writes crops and thumbnails into the store.
    'OP_CROP_CACHE_DIR': f'{_REMOVED} derived files live in the store; there is no crop cache',
    'OP_CROP_CACHE_MAX_BYTES': f'{_REMOVED} derived files live in the store; there is no crop cache',
    **dict.fromkeys(
        ('OP_HNSW_EF_CONSTRUCTION', 'OP_HNSW_M'),
        f'{_REMOVED} the HNSW build parameters are fields of the embedding space spec, m and ef_construction; nothing read this setting',
    ),
    # The ocr_pipeline model is gone: the text runs on the engine's own OCR models.
    **dict.fromkeys(
        ('OCR_PIPELINE_MODEL', 'OP_REGION_DETECTION_OCR_PIPELINE_MODEL'),
        f'{_REMOVED} the text runs on the frame engine; no OCR pipeline model is served',
    ),
    # Accounts (chapter 13) replace the one shared nginx login in front of Cropwright.
    **dict.fromkeys(
        ('OP_CROPWRIGHT_BASIC_AUTH', 'OP_CROPWRIGHT_BASIC_AUTH_FILE'),
        f'{_REMOVED} people sign in with an account; the shared basic-auth login is gone, and '
        'the gateway sub-paths now need an admin sign-in',
    ),
}


def reject_retired_env() -> None:
    """Fail loudly if any retired env var (see :data:`RETIRED_ENV`) is set.

    Raises ``RuntimeError`` listing every retired name still set and its
    replacement. A no-op when none are set.
    """
    stale = sorted(name for name in RETIRED_ENV if env_is_set(name))
    if not stale:
        return
    renames = '; '.join(
        f'{name} was {RETIRED_ENV[name]}'
        if RETIRED_ENV[name].startswith(_REMOVED)
        else f'{name} was renamed to {RETIRED_ENV[name]}'
        for name in stale
    )
    msg = f'retired env var(s) set: {renames}'
    raise RuntimeError(msg)
