"""Startup guard for retired env-var names.

Every rename below is a **clean break** -- no aliases are read. A leftover
retired name is not silently ignored (that would look like a working config
that quietly does nothing, e.g. a stale ``OP_DB_BACKUP_INTERVAL_H`` that no longer
schedules anything): :func:`reject_retired_env`, called at every process entry
point (``src/app/lifespan.py``'s lifespan, ``scripts/curation/worker/__main__.py``,
``scripts/curation/vlm_worker.py``'s ``main()``, the bake-off evaluator's
``scripts/curation/bakeoff/bakeoff_runner.py`` ``main()``), raises
``RuntimeError`` naming the replacement for every retired name still set.

The table lists only names that 0.7.0 still accepted: an upgrade starts from 0.7.0, which already refused every
older retired name, so those are not repeated (the 0.6.0 names were dropped with the 0.6.0 upgrade code, owner
decision of 15 Nov 2026). The one older name kept, ``OP_FRAME_ENGINE_SWITCH_INTERVAL_MS``, is also refused by the
frame engine's own settings.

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
_DETECTOR_OUTPUT_REMOVED = (
    f'{_REMOVED} every detector answers fused rows; the suppression is set per model on the '
    'model routes'
)
RETIRED_ENV: dict[str, str] = {
    'OP_INGEST_PRIMARY_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    'OP_INGEST_SECONDARY_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    'OP_REGION_DETECTION_DETECTOR_OUTPUT': _DETECTOR_OUTPUT_REMOVED,
    # Refused by the frame engine's own settings too (engine/crates/frame_engine/src/settings.rs), which
    # reads the name to refuse it: the env-surface test tells a refused name from a setting by this table.
    'OP_FRAME_ENGINE_SWITCH_INTERVAL_MS': (
        f'{_REMOVED} the engine is native and has no interpreter lock to tune'
    ),
    # The native frame engine serves the models: Triton, its image, its ports and its settings are gone.
    'OP_TRITON_PRELOAD': 'OP_MODEL_PRELOAD',
    'OP_TRITON_ON_DEMAND': 'OP_MODEL_ON_DEMAND',
    'OP_TRITON_IDLE_UNLOAD_S': 'OP_MODEL_IDLE_UNLOAD_S',
    'OP_TRITON_MODEL_REPO': 'OP_MODEL_REPO',
    'TRITON_GPU_ID': 'FRAME_ENGINE_GPU_ID',
    # Cropwright's dev origin: it named a model server the frontend never called.
    'PUBLIC_TRITON_API_URL': 'PUBLIC_API_URL',
    'OP_HOME_TRITON_MEM_RESERVATION': 'OP_HOME_ENGINE_MEM_RESERVATION',
    **dict.fromkeys(
        ('TRITON_URL', 'TRITON_METRICS_URL'),
        f'{_REMOVED} the models are served by the frame engine; OP_FRAME_ENGINE_URL is its address',
    ),
    'OP_TRITON_HTTP_URL': (
        f'{_REMOVED} the engine has no HTTP model server; a promoted model is loaded through its '
        'repository calls at OP_FRAME_ENGINE_URL'
    ),
    # The engine runs every model in process: its model-server settings are gone (lane v8-rust-teardown).
    'OP_FRAME_ENGINE_REGION_MIB': 'OP_FRAME_ENGINE_INPUT_MIB',
    'OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS': 'OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS',
    'OP_PE_TEXT_TRITON_MODEL': 'PE_TEXT_MODEL',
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
    # Settings that nothing read, or that only relabelled a number on screen: the one place that decides
    # each is code (the per-service GPU ids; the encoders' vector widths).
    'GPU_ID': f'{_REMOVED} nothing read it; the per-service GPU ids (FRAME_ENGINE_GPU_ID and the others) place each service',
    **dict.fromkeys(
        ('OP_EMBEDDING_DIM', 'OP_ENCODER_EMBEDDING_DIM'),
        f'{_REMOVED} the vector width is a property of the model and cannot be set',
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
    # Settings that moved into the app (plan 25 section 4.4): the upgrade imports each value into the server
    # settings, so a leftover name in .env says where to set it now.
    **dict.fromkeys(
        ('OP_SMTP_HOST', 'OP_SMTP_PORT', 'OP_SMTP_SECURITY', 'OP_SMTP_USERNAME', 'OP_SMTP_FROM'),
        f'{_REMOVED} set it in Settings > Server settings > Email; the upgrade imported your value',
    ),
    **dict.fromkeys(
        ('OP_PHONE_HINTS', 'OP_PHONE_TITLE_DRAFTS'),
        f'{_REMOVED} set it in Settings > Server settings > Phones; the upgrade imported your value',
    ),
    'OP_MEDIA_TRANSCODE': (
        f'{_REMOVED} set it in Settings > Server settings > Videos; the upgrade imported your value'
    ),
    'OP_EXPORT_KEEP_LAST': (
        f'{_REMOVED} set it in Settings > Server settings > Exports; the upgrade imported your value'
    ),
    # The video tracker is one profile file: its class groups, each group's tracker settings and rules.
    **dict.fromkeys(
        ('OP_VIDEO_TRACKER', 'OP_VIDEO_TRACKER_FEATURE_LEVEL', 'OP_VIDEO_FACE_TRACKING'),
        f'{_REMOVED} the video tracker is one profile file; OP_VIDEO_TRACKER_PROFILE names a shipped '
        'profile or a file, and the shipped sort and previous profiles are the old sort tracker and '
        'previous tracking rules',
    ),
    # How people sign in moved into the server settings (plan 25 card E7); the upgrade imports the values.
    **dict.fromkeys(
        (
            'OP_PASSWORD_SIGN_IN',
            'OP_PASSWORD_MIN_LENGTH',
            'OP_OIDC_ISSUER',
            'OP_OIDC_CLIENT_ID',
            'OP_OIDC_SCOPES',
            'OP_OIDC_ROLE_CLAIM',
            'OP_OIDC_QUOTA_CLAIM',
            'OP_OIDC_ADMIN_GROUP',
            'OP_OIDC_ALLOW_HTTP',
            'OP_OIDC_AUTO_CREATE',
            'OP_OIDC_BUTTON_TEXT',
        ),
        f'{_REMOVED} set it in Settings > Server settings > Sign-in; the upgrade imported your value',
    ),
    # A secret is a file under secrets/, never an environment value (the Docker secrets convention).
    'GF_SECURITY_ADMIN_PASSWORD': (
        f'{_REMOVED} the Grafana admin password is the file secrets/grafana/admin_password'
    ),
    'HF_TOKEN': (
        f'{_REMOVED} the Hugging Face token is the file secrets/huggingface/token, which HF_TOKEN_PATH names '
        'in a container'
    ),
    'OP_TRANSCRIBE_PASSWORD': (
        f'{_REMOVED} the OpenTranscribe password is the file OP_TRANSCRIBE_PASSWORD_FILE names, '
        'secrets/transcribe/password by default'
    ),
    'OP_VLM_API_KEY': (
        f'{_REMOVED} the key of the built-in VLM endpoint is the file secrets/vlm/env_endpoint'
    ),
    # The curation features and labelling words are a project's own settings (plan 25 card E8); the upgrade imports a
    # 0.7.0 value into every project that has no features yet.
    **{
        name: f'{_REMOVED} it is a setting of each project now: {where}; the upgrade imported your value'
        for name, where in {
            'OP_SCORES_ENABLED': 'Project settings > Features > Item scores',
            'OP_SCORES_SHADOW': 'Project settings > Features > Item scores',
            'OP_SEMANTIC_SEARCH_ENABLED': 'Project settings > Features > Search by meaning',
            'OP_VIZ_PROJECTION_ENABLED': 'Project settings > Features > Map of the vectors',
            'OP_SELECT_DIVERSE_ENABLED': 'Project settings > Features > Diverse selection',
            'OP_NEW_CLASS_GENERIC_TERMS': 'Project settings > Features > Too-general class names',
            'OP_NEW_CLASS_NON_OBJECT_TERMS': 'Project settings > Features > Names that are not an object',
            'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE': 'Project settings > Features > Confidence to offer the model class',
        }.items()
    },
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
