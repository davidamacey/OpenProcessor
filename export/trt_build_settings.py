"""TensorRT build settings: the one place that decides workspace and engine max batch.

``OP_TRT_BUILD_TARGET`` selects ``default``, ``small`` or ``micro``; ``GPU_PROFILE=minimal`` or
``small`` implies ``small`` and ``GPU_PROFILE=micro`` implies ``micro`` when the target is not set. ``OP_TRT_WORKSPACE_GB`` overrides the
workspace of every model. Invalid values raise: a build never silently falls back.

The engine max batch of each model is one table, ``scripts/lib/trt_engine_batch.tsv``, which
``scripts/lib/trt_settings.sh`` reads too: it caps every ``config.pbtxt`` to the batch the engine
was built with.

``scripts/lib/model_setup.sh`` keeps the same workspace table for the trtexec
build of the PE image encoder (a test keeps the two equal).
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path


TARGETS = ('default', 'small', 'micro')

# Profiles whose card has no room for the default workspace pools build with the small target
# (scripts/lib/trt_settings.sh holds the same rule; a test keeps them equal).
SMALL_TARGET_PROFILES = ('minimal', 'small')

# The GPU profile of the tiny footprint (4 to 6 GB card) builds every engine with the micro target
# (docs/design/deployment_profiles_plan.md section 6.3): a 1 GB workspace and a max batch of 4, the
# max_batch_size of config_templates/profiles/micro.json (a test keeps them equal).
MICRO_PROFILE = 'micro'
MICRO_WORKSPACE_GB = 1
MICRO_MAX_BATCH = 4

# Triton max_batch_size of config_templates/profiles/small.json (a test keeps them equal):
# an engine whose profile max is below it would make Triton reject full batches.
SMALL_PROFILE_MAX_BATCH = 16

SMALL_WORKSPACE_GB = 2
DEFAULT_WORKSPACE_GB = 4
_DEFAULT_WORKSPACE_GB_BY_MODEL = {
    'pe_image_encoder': 8,
    'paddleocr_rec_trt_uint8': 8,
}

_GB = 1 << 30

ENGINE_BATCH_TABLE = (
    Path(__file__).resolve().parents[1] / 'scripts' / 'lib' / 'trt_engine_batch.tsv'
)


def _default_max_batches() -> dict[str, int]:
    with ENGINE_BATCH_TABLE.open(newline='') as handle:
        rows = csv.reader((line for line in handle if not line.startswith('#')), delimiter='\t')
        return {row[0]: int(row[1]) for row in rows if row}


def build_target() -> str:
    """Return ``default``, ``small`` or ``micro``; raises ValueError on any other value."""
    raw = os.environ.get('OP_TRT_BUILD_TARGET', '')
    if raw == '':
        profile = os.environ.get('GPU_PROFILE', '')
        if profile == MICRO_PROFILE:
            return 'micro'
        return 'small' if profile in SMALL_TARGET_PROFILES else 'default'
    if raw not in TARGETS:
        raise ValueError(f'OP_TRT_BUILD_TARGET must be one of {TARGETS}, got {raw!r}')
    return raw


def _workspace_override_gb() -> int | None:
    raw = os.environ.get('OP_TRT_WORKSPACE_GB', '')
    if raw == '':
        return None
    if not re.fullmatch(r'[0-9]+', raw) or int(raw) < 1:
        raise ValueError(f'OP_TRT_WORKSPACE_GB must be a whole number >= 1, got {raw!r}')
    return int(raw)


def workspace_gb(model: str) -> int:
    """TensorRT workspace pool limit for ``model``, in GB."""
    override = _workspace_override_gb()
    if override is not None:
        return override
    target = build_target()
    if target == 'micro':
        return MICRO_WORKSPACE_GB
    if target == 'small':
        return SMALL_WORKSPACE_GB
    return _DEFAULT_WORKSPACE_GB_BY_MODEL.get(model, DEFAULT_WORKSPACE_GB)


def workspace_bytes(model: str) -> int:
    return workspace_gb(model) * _GB


def max_batch(model: str, default: int | None = None) -> int:
    """Engine max batch: the table's default for ``model``, halved on the small target but never below the
    floor, and at most ``MICRO_MAX_BATCH`` on the micro target.

    ``default`` replaces the table row for a model without one (the YOLO sizes). The floor is the
    small profile's Triton max_batch_size; a default already below it is never raised.
    """
    if default is None:
        table = _default_max_batches()
        if model not in table:
            raise ValueError(f'no engine max batch for {model!r} in {ENGINE_BATCH_TABLE.name}')
        default = table[model]
    target = build_target()
    if target == 'micro':
        return min(default, MICRO_MAX_BATCH)
    if target != 'small':
        return default
    return min(default, max(default // 2, SMALL_PROFILE_MAX_BATCH))
