"""The faces group installs the face landmarker's two models: preloaded by default, never gating readiness.

``facemesh_v2`` and ``blendshape_v2`` are the two models of MediaPipe's Face Landmarker (Apache-2.0), converted from
the bundle Google publishes, pinned by SHA-256 (``export/model_sources.py``). The photo engine serves them on its own
executor and reads the eyes-closed and smile scores from them; a feature that degrades, so they are not in
``OP_REQUIRED_MODELS``. With faces off the group is off, so they are neither installed nor preloaded.
"""

from __future__ import annotations

import importlib
import sys

from compose._helpers import default_model_preload
from installer_harness import REPO_ROOT


sys.path.insert(0, str(REPO_ROOT / 'export'))
ms = importlib.import_module('model_sources')


LIB = 'scripts/lib/model_setup.sh'
MODELS = ('facemesh_v2', 'blendshape_v2')


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_the_faces_group_installs_both_models_beside_the_uint8_pair(bash) -> None:
    models = bash(_source('model_setup_group_models faces')).stdout.split()
    assert models[:2] == ['scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8']
    assert tuple(models[2:]) == MODELS


def test_every_core_install_installs_them_and_faces_off_does_not(bash) -> None:
    for tiers in ('core', 'core curation'):
        installed = bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split()
        assert set(MODELS) <= set(installed), tiers
        off = bash(
            _source(f'OP_FACES_ENABLED=false model_setup_all_models "{tiers}"')
        ).stdout.split()
        assert not set(MODELS) & set(off), tiers


def test_the_default_preload_names_both_and_faces_off_derives_a_list_without_them(bash) -> None:
    default = default_model_preload()
    assert set(MODELS) <= set(default)
    assert default.index('facemesh_v2') == default.index('arcface_w600k_r50_uint8') + 1
    derived = (
        bash(
            'source scripts/lib/compose_files.sh; d=$(mktemp -d); cp docker-compose.yml "$d"/; '
            'echo OP_FACES_ENABLED=false > "$d/.env"; compose_model_preload "$d"'
        )
        .stdout.strip()
        .split(',')
    )
    assert not set(MODELS) & set(derived)
    assert 'yolov11_small_trt_end2end' in derived


def test_neither_gates_readiness(bash) -> None:
    for tiers in ('core', 'core curation'):
        required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
        assert not set(MODELS) & set(required), tiers
        assert 'scrfd_10g_bnkps_uint8' in required, tiers


def test_each_converts_from_the_pinned_bundle() -> None:
    for model in MODELS:
        recipe = ms.recipe_of(model)
        assert recipe is not None
        assert recipe.models == (model,)
        (source,) = recipe.sources
        assert source.name == 'face_landmarker.task'
        assert source.urls == (
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        )
        assert source.sha256 == '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
