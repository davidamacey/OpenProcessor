"""Startup guard for retired env-var names.

Every rename below is a **clean break** -- no aliases are read. A leftover
retired name is not silently ignored (that would look like a working config
that quietly does nothing, e.g. a stale ``OP_DB_BACKUP_INTERVAL_H`` that no longer
schedules anything): :func:`reject_retired_env`, called at every process entry
point (``src/app/lifespan.py``'s lifespan, ``scripts/curation/worker/__main__.py``,
``scripts/curation/vlm_worker.py``'s ``main()``, the bake-off evaluator's
``scripts/curation/bakeoff/bakeoff_runner.py`` ``main()``), raises
``RuntimeError`` naming the replacement for every retired name still set.

The table lists only names retired since the file-and-search-index stack ended (the 0.6.0 names
were dropped with the 0.6.0 upgrade code, owner decision of 15 Nov 2026).

``python -m src.config.retired_env`` is the same check as a command: it prints the refusal on stderr
and exits ``EX_CONFIG`` (78), or exits 0. The combined container runs it as the s6 oneshot
``settings-check`` that every long-running member waits for (``docker/app/s6-rc.d/``).

This module necessarily spells the retired names, so it (and its test)
are allowlisted from the naming-leak scan.
"""

from __future__ import annotations

import os
import sys
from typing import Final

from src.config.env import env_is_set


EX_CONFIG: Final = os.EX_CONFIG
"""The exit status of a refusal to start on a bad setting (sysexits.h, 78)."""


# Old name -> new name. A value starting with ``removed:`` marks a setting
# with no one-to-one replacement and says what to use instead.
_REMOVED = 'removed:'
_FEATURE_OUTPUT_REMOVED = f'{_REMOVED} the profile feature_output field was removed'
_DETECTOR_OUTPUT_REMOVED = (
    f'{_REMOVED} every detector answers fused rows; the suppression is set per model on the '
    'model routes'
)
RETIRED_ENV: dict[str, str] = {
    'OP_DB_BACKUP_INTERVAL_H': (
        f'{_REMOVED} the schedule is set per backup target on the Backup page'
    ),
    'OP_DB_BACKUP_DIR': 'OP_BACKUP_DIR',
    'OP_DB_BACKUP_KEEP': (f'{_REMOVED} retention is set per backup target on the Backup page'),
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
    'GEMMA_CROP_CACHE_DIR': f'{_REMOVED} derived files live in the store; there is no crop cache',
    # The backbone embedding field and its dual-head export were removed.
    'OP_BACKBONE_EMBEDDING_DIM': f'{_REMOVED} the backbone_embedding field no longer exists',
    # DetectionProfile.feature_output went with the backbone embedding.
    'OP_INGEST_PRIMARY_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    'OP_INGEST_SECONDARY_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    'OP_INGEST_PRIMARY_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    'OP_INGEST_SECONDARY_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    'OP_REGION_DETECTION_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    'OP_REGION_DETECTION_FEATURE_OUTPUT': _FEATURE_OUTPUT_REMOVED,
    # The open_vocab_drain job is exclusive per project, so no drain's pending stamp is ever reclaimed.
    'OP_OPEN_VOCAB_STALE_S': f'{_REMOVED} one exclusive open_vocab_drain job takes every pending image',
    # The trainer is a gpu_train queue consumer; the API asks the broker, not the Docker socket.
    'OP_GPU_ARBITER_TRAINER_CONTAINER': (
        f'{_REMOVED} the API finds the trainer as a consumer of the gpu_train queue'
    ),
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
    # The ocr_pipeline model is gone: the text runs on the engine's own OCR models.
    **dict.fromkeys(
        ('OCR_PIPELINE_MODEL', 'OP_REGION_DETECTION_OCR_PIPELINE_MODEL'),
        f'{_REMOVED} the text runs on the frame engine; no OCR pipeline model is served',
    ),
    # One preload list and one on-demand switch replace the ingest profile and its two overlay files.
    'OP_LOAD_PROFILE': (
        f'{_REMOVED} OP_MODEL_PRELOAD lists the models the engine loads at start and '
        'OP_MODEL_ON_DEMAND=true loads every other model on first use'
    ),
    # The native frame engine serves the models: Triton, its image, its ports and its settings are gone.
    'OP_TRITON_PRELOAD': 'OP_MODEL_PRELOAD',
    'OP_TRITON_ON_DEMAND': 'OP_MODEL_ON_DEMAND',
    'OP_TRITON_IDLE_UNLOAD_S': 'OP_MODEL_IDLE_UNLOAD_S',
    'OP_TRITON_MODEL_REPO': 'OP_MODEL_REPO',
    'TRITON_GPU_ID': 'FRAME_ENGINE_GPU_ID',
    'OP_HOME_TRITON_MEM_RESERVATION': 'OP_HOME_ENGINE_MEM_RESERVATION',
    **dict.fromkeys(
        ('OP_TRITON_URL', 'TRITON_URL', 'TRITON_METRICS_URL'),
        f'{_REMOVED} the models are served by the frame engine; OP_FRAME_ENGINE_URL is its address',
    ),
    'OP_TRITON_HTTP_URL': (
        f'{_REMOVED} the engine has no HTTP model server; a promoted model is loaded through its '
        'repository calls at OP_FRAME_ENGINE_URL'
    ),
    # The engine runs every model in process: its model-server settings are gone (lane v8-rust-teardown).
    'OP_FRAME_ENGINE_REGION_MIB': 'OP_FRAME_ENGINE_INPUT_MIB',
    'OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS': 'OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS',
    **dict.fromkeys(
        (
            'OP_FRAME_ENGINE_TRITON_URL',
            'OP_FRAME_ENGINE_TRITON_CHANNELS',
            'OP_FRAME_ENGINE_TRITON_DEVICE_ID',
        ),
        f'{_REMOVED} the frame engine runs every model in its own process; there is no model server '
        'to reach',
    ),
    'OP_FRAME_ENGINE_TRANSPORT': (
        f'{_REMOVED} the frame engine runs every model in its own process; the inputs never leave the card'
    ),
    'OP_FRAME_ENGINE_INSTANCE': (
        f"{_REMOVED} it named the engine's shared-memory region for the model server, which is gone"
    ),
    'OP_FRAME_ENGINE_NATIVE_FAMILIES': (
        f'{_REMOVED} every model family runs in the frame engine; OP_MODEL_PRELOAD lists the models '
        'it loads at start'
    ),
    'OP_TRITON_IMAGE': (
        f'{_REMOVED} there is no Triton image; OP_FRAME_ENGINE_IMAGE names the engine that serves the models'
    ),
    **dict.fromkeys(
        ('TRITON_HTTP_PORT', 'TRITON_GRPC_PORT', 'TRITON_METRICS_PORT'),
        f'{_REMOVED} there is no Triton server to publish; FRAME_ENGINE_METRICS_PORT publishes the '
        "engine's metrics",
    ),
    # No TensorRT engine is built: a model is converted natively into verified weights.
    **dict.fromkeys(
        ('OP_TRT_BUILD_TARGET', 'OP_TRT_WORKSPACE_GB'),
        f'{_REMOVED} no TensorRT engine is built; a model is converted natively into weights the '
        'frame engine loads',
    ),
    # The segmenter is the Rust op-segmenter on sam3rs: one model on one GPU, always with masks.
    **dict.fromkeys(
        ('SEGMENTER_INSTANCES', 'SEGMENTER_SHARED_WEIGHTS'),
        f'{_REMOVED} the segmenter runs one model behind a bounded queue; there is no instance pool',
    ),
    'SEGMENTER_COMPILE': f'{_REMOVED} the segmenter is native Rust; there is no torch.compile',
    'SEGMENTER_ENABLE_MASKS': f'{_REMOVED} the segmenter always produces masks',
    'SEGMENTER_DEVICE': (
        f'{_REMOVED} the segmenter uses the first visible GPU; SEGMENTER_GPU_ID places it'
    ),
    # No weights are republished: every default model is the publisher's file, converted at install.
    'OP_ONNX_ASSET_SOURCE': (
        f'{_REMOVED} every model is its publisher file, downloaded and converted on the machine; '
        'the plate detector, which is not published, is supplied as '
        'pytorch_models/plate_detector/plate_detector.pt'
    ),
    # The home layout runs the app's processes in one combined container: one memory limit, one stop grace.
    'OP_STOP_GRACE_HOME': (
        f'{_REMOVED} the combined container stops its members in order within the grace its image sets'
    ),
    **dict.fromkeys(
        ('OP_HOME_BULK_MEM_LIMIT', 'OP_HOME_FAST_MEM_LIMIT', 'OP_HOME_API_MEM_LIMIT'),
        f'{_REMOVED} the home layout has one memory limit for the combined container: OP_HOME_APP_MEM_LIMIT',
    ),
    'OP_HOME_CURATION_QUEUES': (
        f'{_REMOVED} the curation tier is derived from COMPOSE_PROFILES as OP_HOME_CURATION; set the tier '
        'with the installer'
    ),
    # The identity text feature is plate text (owner decision of 11 Dec 2026); the profile flag is renamed with it.
    'OP_IDENTITY_TEXT_MAX_MODE': 'OP_PLATE_TEXT_MAX_MODE',
    'OP_INGEST_PRIMARY_IDENTITY_TEXT': 'OP_INGEST_PRIMARY_PLATE_TEXT',
    'OP_INGEST_SECONDARY_IDENTITY_TEXT': 'OP_INGEST_SECONDARY_PLATE_TEXT',
    'OP_REGION_DETECTION_IDENTITY_TEXT': 'OP_REGION_DETECTION_PLATE_TEXT',
    # The video tracker is one profile file: its class groups, each group's tracker settings and rules.
    **dict.fromkeys(
        ('OP_VIDEO_TRACKER', 'OP_VIDEO_TRACKER_FEATURE_LEVEL', 'OP_VIDEO_FACE_TRACKING'),
        f'{_REMOVED} the video tracker is one profile file; OP_VIDEO_TRACKER_PROFILE names a shipped '
        'profile or a file, and the shipped sort and previous profiles are the old sort tracker and '
        'previous tracking rules',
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


def main() -> int:
    """The command form of :func:`reject_retired_env`: the refusal on stderr and :data:`EX_CONFIG`, or 0."""
    try:
        reject_retired_env()
    except RuntimeError as exc:
        sys.stderr.write(f'settings-check: {exc}\n')
        return EX_CONFIG
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
