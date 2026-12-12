"""The default install group of the pose model: built by every core install, never gating ``/ready``.

The model is Ultralytics' published YOLO26 small pose checkpoint (pinned by SHA-256); the photo engine
loads it on first use (``src/clients/model_residency.py`` ``opt_in_models``), so it is never in the preload.
"""

from __future__ import annotations

import importlib
import sys

from installer_harness import REPO_ROOT


sys.path.insert(0, str(REPO_ROOT / 'export'))
ms = importlib.import_module('model_sources')


LIB = 'scripts/lib/model_setup.sh'
GROUP = 'pose'
MODEL = 'yolo26_small_pose'


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_every_core_install_builds_the_group(bash) -> None:
    every = bash(_source('echo "${MODEL_SETUP_ALL_GROUPS[*]}"')).stdout.split()
    assert GROUP in every
    for tiers in ('core', 'core curation'):
        groups = bash(_source(f'model_setup_groups_for_tiers "{tiers}"')).stdout.split()
        assert GROUP in groups, tiers
        assert MODEL in bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split(), tiers
    curation_only = bash(_source('model_setup_groups_for_tiers "curation"')).stdout.split()
    assert GROUP not in curation_only


def test_the_group_installs_its_one_model_and_runs_before_the_engines_group(bash) -> None:
    assert bash(_source(f'model_setup_group_models {GROUP}')).stdout.split() == [MODEL]
    groups = bash(_source('model_setup_groups_for_tiers "core"')).stdout.split()
    assert groups.index(GROUP) < groups.index('engines')


def test_faces_off_keeps_the_group(bash) -> None:
    groups = bash(
        _source('OP_FACES_ENABLED=false model_setup_groups_for_tiers "core"')
    ).stdout.split()
    assert GROUP in groups


def test_the_model_never_gates_readiness(bash) -> None:
    for tiers in ('core', 'core curation'):
        required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
        assert MODEL not in required, tiers
        assert 'yolov11_small_trt_end2end' in required


def test_the_model_is_never_preloaded() -> None:
    from compose._helpers import default_model_preload

    assert MODEL not in default_model_preload()


def test_the_group_converts_the_publishers_pinned_checkpoint() -> None:
    steps = (REPO_ROOT / LIB).read_text()
    assert '| pose |' in steps, 'the weights step of the group'
    recipe = ms.recipe_of(MODEL)
    assert recipe is not None
    assert recipe.models == (MODEL,)
    (source,) = recipe.sources
    assert source.name == 'yolo26s-pose.pt'
    assert source.urls == (
        'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt',
    )
    assert len(source.sha256) == 64
    assert recipe.supplied == ()
