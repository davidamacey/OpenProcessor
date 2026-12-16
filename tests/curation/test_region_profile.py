"""Neutral default region profile + selection of a profile registered in code.

An unconfigured deployment has *no* region profile: nothing is advertised
on ``GET /methods``' ``detection_profile`` axis and the detection worker's
region cascade stays off. The environment names no profile (plan 25 card E9a):
a profile is a config-store document, or one a deployment's own startup code
registered with ``register_profile``. Whatever is registered is exactly what
``GET /methods`` advertises.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _fake_project_registry import install_static_project_registry
from _region_profile_fixture import (
    EXAMPLE_LICENSE_PLATE_PROFILE as REFERENCE_LICENSE_PLATE_PROFILE,
    REFERENCE_REGION_DETECTOR_MODEL,
)

from curation.record_stand_in import RecordStandIn
from curation.region_cascade_helpers import class_group_answer
from scripts.curation.worker import runner as runner_mod
from scripts.curation.worker.__main__ import parse_args
from scripts.curation.worker.runner import run
from scripts.curation.worker.state import _is_secondary_shape, _ItemTask
from src.config import DetectionProfile
from src.services.detection import profile_registry


if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator


@pytest.fixture
def region_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """A clean profile registry for each test."""
    profile_registry._reset_registry_for_tests()
    yield monkeypatch
    profile_registry._reset_registry_for_tests()


# =============================================================================
# Registry resolution
# =============================================================================


def _default_name() -> str | None:
    active = profile_registry.get_active_region_profile()
    return None if active is None else active.name


def test_unconfigured_default_is_neutral(region_env: pytest.MonkeyPatch) -> None:
    assert profile_registry.get_active_region_profile() is None
    assert profile_registry.get_profiles() == {}


def test_importing_cascade_detect_registers_nothing_by_default(
    region_env: pytest.MonkeyPatch,
) -> None:
    """The reference plate profile used to self-register as the default on
    import; it must now stay an unregistered, selectable example."""
    import os
    import subprocess  # nosec B404 - this repo's interpreter on a fixed snippet
    import sys

    snippet = (
        'import src.services.detection.cascade_detect\n'
        'from src.services.detection import profile_registry as r\n'
        'print(sorted(r._REGISTRY), r._DEFAULT_NAME)\n'
    )
    out = subprocess.run(  # nosec B603
        [sys.executable, '-c', snippet],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == '[] None'


def test_region_profile_or_neutral_has_no_detector(region_env: pytest.MonkeyPatch) -> None:
    neutral = profile_registry.region_profile_or_neutral()
    assert neutral.name == 'region'
    assert neutral.detector_model == ''
    assert neutral.segmenter_text_prompt == ''
    assert neutral.secondary_shape_groups == frozenset()


def _register(name: str = 'shipping_label', **fields: Any) -> DetectionProfile:
    """Register a profile the way a deployment's startup code does, as the default."""
    profile = replace(DetectionProfile(name=name), **fields)
    profile_registry.register_profile(profile, default=True)
    return profile


def test_a_registered_reference_profile_is_the_active_one(region_env: pytest.MonkeyPatch) -> None:
    profile_registry.register_profile(REFERENCE_LICENSE_PLATE_PROFILE)
    active = profile_registry.get_active_region_profile()
    assert active == REFERENCE_LICENSE_PLATE_PROFILE
    assert active is not None
    assert active.name == 'license_plate'
    assert set(profile_registry.get_profiles()) == {'license_plate'}


def test_the_environment_names_no_region_profile(region_env: pytest.MonkeyPatch) -> None:
    """The retired names start nothing: 0.7.0 read them, the upgrade imports them as a document."""
    region_env.setenv('OP_REGION_PROFILE_PATH', '/nowhere.json')
    region_env.setenv('OP_REGION_DETECTION_NAME', 'shipping_label')
    assert profile_registry.get_active_region_profile() is None
    assert profile_registry.get_profiles() == {}


# =============================================================================
# GET /methods advertises exactly what is configured
# =============================================================================


def _advertised(default_id: str | None = None) -> dict[str, dict[str, object]]:
    from src.services.curation.axis_copy import detection_profile_strategies

    return {e['id']: e for e in detection_profile_strategies(default_id)}


def test_methods_axis_empty_when_unconfigured(region_env: pytest.MonkeyPatch) -> None:
    assert _advertised(_default_name()) == {}


def test_methods_axis_advertises_a_registered_profile(region_env: pytest.MonkeyPatch) -> None:
    _register()
    entries = _advertised(_default_name())
    # an explicit 'off' choice is offered once there is at least one
    # profile to turn off.
    assert set(entries) == {'shipping_label', 'off'}
    assert entries['shipping_label']['default'] is True
    assert entries['off']['default'] is False


# =============================================================================
# Consumers degrade cleanly with no profile
# =============================================================================


def test_models_roster_skips_region_models_when_unconfigured(
    region_env: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation.models import _core_models
    from src.services.models.model_unload_guard import (
        region_protected_models as _region_protected_models,
    )

    names = {name for name, *_ in _core_models()}
    assert REFERENCE_REGION_DETECTOR_MODEL not in names
    assert REFERENCE_REGION_DETECTOR_MODEL not in _region_protected_models()

    _register(detector_model=REFERENCE_REGION_DETECTOR_MODEL)
    names = {name for name, *_ in _core_models()}
    assert REFERENCE_REGION_DETECTOR_MODEL in names


def test_training_candidates_query_uses_neutral_profile(region_env: pytest.MonkeyPatch) -> None:
    from src.services.curation.training_candidates import candidate_mode
    from src.services.detection.profile_registry import region_profile_or_neutral

    spec = candidate_mode('low_conf_correct', region_profile_or_neutral())
    assert REFERENCE_REGION_DETECTOR_MODEL not in str(spec)


def _patch_worker_io(
    monkeypatch: pytest.MonkeyPatch, *, seed_default_project: bool = True
) -> dict[str, MagicMock]:
    """``seed_default_project``: B1 -- the worker now builds a runtime
    only for projects ``project_registry.active_projects()`` actually
    returns, so a test that wants the worker to build ANYTHING (a
    detector/segmenter for the env-resolved profile) needs a real
    ``default`` project doc for the fake registry to find. A test that
    wants to prove nothing gets built (no profile anywhere) passes
    ``False`` and skips the registry setup entirely."""
    pool = MagicMock()
    pool.initialize = AsyncMock()
    pool.close = AsyncMock()
    monkeypatch.setattr(runner_mod.model_residency, 'is_ready', AsyncMock(return_value=False))
    if seed_default_project:
        install_static_project_registry(monkeypatch)
    RecordStandIn({}).install(monkeypatch)
    segmenter = MagicMock()
    segmenter.aclose = AsyncMock()
    vlm = MagicMock()
    vlm.aclose = AsyncMock()
    mocks = {
        'open_routed_pool': AsyncMock(return_value=pool),
        'sync_router': AsyncMock(),
        'SegmenterClient': MagicMock(return_value=segmenter),
        'build_vlm_labeler': MagicMock(return_value=vlm),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(runner_mod, name, mock)

    def _noop_signal_handler(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        asyncio.get_event_loop().__class__,
        'add_signal_handler',
        _noop_signal_handler,
        raising=False,
    )
    monkeypatch.setenv('OP_REGION_WORKER_METRICS_PORT', '0')
    monkeypatch.setenv('OP_VLM_URL', 'http://vlm.local:8000')
    return mocks


def _worker_args(
    tmp_path: Path, segmenter_url: str = 'http://segmenter.local:8000'
) -> argparse.Namespace:
    return parse_args(
        [
            '--triton=triton:8001',
            f'--segmenter-url={segmenter_url}',
            '--max-iterations=1',
        ]
    )


@pytest.mark.asyncio
async def test_worker_is_a_noop_without_a_region_profile(
    region_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """B1: the worker now initializes shared infra (Triton pool,
    OpenSearch client) unconditionally -- it can't know upfront whether
    ANY active project will ever have a profile, since projects are
    dynamic. What must still never happen with no profile configured
    anywhere is building a per-project runtime (SegmenterClient etc).
    """
    mocks = _patch_worker_io(region_env, seed_default_project=True)
    rc = await run(_worker_args(tmp_path))
    assert rc == 0
    mocks['SegmenterClient'].assert_not_called()


@pytest.mark.asyncio
async def test_worker_sends_the_profile_segmenter_prompt(
    region_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _register(segmenter_text_prompt='shipping label', segmenter_name='my_segmenter')
    mocks = _patch_worker_io(region_env)
    assert await run(_worker_args(tmp_path)) == 0
    mocks['SegmenterClient'].assert_called_once_with(
        'http://segmenter.local:8000', text_prompt='shipping label', source_name='my_segmenter'
    )


@pytest.mark.asyncio
async def test_worker_disables_segmenter_when_profile_has_no_prompt(
    region_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _register()
    mocks = _patch_worker_io(region_env)
    assert await run(_worker_args(tmp_path)) == 0
    mocks['SegmenterClient'].assert_called_once_with('', text_prompt='', source_name='sam3')


@pytest.mark.asyncio
async def test_secondary_shape_routing_follows_the_profile_groups(
    region_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group resolution comes from the class registry
    (class_name -> group), not the dead ``_ItemTask.group`` field."""
    import scripts.curation.worker.state as worker_state

    _register(secondary_shape_groups=frozenset({'tall_things'}))
    task = _ItemTask(
        crop_id='c',
        storage_key='/x',
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        region_status=None,
        class_name='audi',
    )
    monkeypatch.setattr(worker_state, '_class_group', class_group_answer('tall_things'))
    assert await _is_secondary_shape(task)
    monkeypatch.setattr(worker_state, '_class_group', class_group_answer('unrelated_group'))
    assert not await _is_secondary_shape(task)


@pytest.mark.asyncio
async def test_no_secondary_shape_routing_when_profile_has_no_groups(
    region_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.curation.worker.state as worker_state

    _register()
    task = _ItemTask(
        crop_id='c',
        storage_key='/x',
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        region_status=None,
        class_name='class_b',
    )
    monkeypatch.setattr(worker_state, '_class_group', class_group_answer(None))
    assert not await _is_secondary_shape(task)


def test_retired_empty_class_ids_is_dropped_on_read() -> None:
    body = {'name': 'legacy', 'class_ids': []}
    assert profile_registry.region_profile_from_dict(body).name == 'legacy'


def test_non_empty_class_ids_stays_rejected() -> None:
    with pytest.raises(ValueError, match='unknown field'):
        profile_registry.region_profile_from_dict({'name': 'legacy', 'class_ids': [1]})
