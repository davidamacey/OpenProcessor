"""Every path that stores a detector's rows asks the engine for the floor ``/detect`` uses, unless the user saved one.

A top-k head (YOLO26) answers its best 300 rows whatever their score. A plan with no floor stored about 200
objects per photo on a fresh install, nearly all with a score near zero. The paths: the ingest of a route, the
ingest of a worker (the reprocess jobs), the dataset import, the region detector and the pose model.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from curation.ingest_fakes import project_has_no_stored_choice

import src.main as main_module
from src.clients import frame_engine, pe_encoder
from src.config import DetectionProfile
from src.config.settings import ServedModels
from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
from src.services import engine_inference, serving_router
from src.services.classes import registry
from src.services.curation import (
    ingest,
    ingest_detector,
    ingest_policy_store,
    ingest_service_factory as factory,
)
from src.services.curation.dataset_import import job as import_job
from src.services.detection.cascade_detect.region_detector import RegionDetector
from src.services.models import suppression
from src.tasks.jobs_a_support import WorkerIngest
from tests._suppression_fake import TOPK, write_model


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    Build = Callable[[pytest.MonkeyPatch], Coroutine[Any, Any, Any]]


class _Closable:
    async def close(self) -> None:
        return None


class _Registry:
    async def snapshot(self) -> Any:
        return SimpleNamespace(classes=[])


def _profile(floor: float = 0.4) -> DetectionProfile:
    return DetectionProfile(name='primary', detector_model='det', confidence_floor=floor)


async def _profiles() -> Any:
    return SimpleNamespace(detectors=(_profile(),))


async def _policy() -> Any:
    return None


async def _route(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.app import resources

    app = SimpleNamespace(state=SimpleNamespace(pe_encoder=object()))
    monkeypatch.setattr(main_module, 'app', app)
    monkeypatch.setattr(factory, 'refreshed_ingest_profiles', _profiles)
    monkeypatch.setattr(factory, 'get_ingest_policy', _policy)
    monkeypatch.setattr(factory, 'CurationIngestService', lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(resources, 'get_async_model_pool', object)
    monkeypatch.setattr(resources, 'get_frame_engine_pool', object)
    return await factory.get_ingest_service(_Registry())


async def _worker(monkeypatch: pytest.MonkeyPatch) -> Any:
    async def open_pool(**_kw: Any) -> _Closable:
        return _Closable()

    async def sync_router(_pool: Any) -> None:
        return None

    monkeypatch.setattr(serving_router, 'open_routed_pool', open_pool)
    monkeypatch.setattr(serving_router, 'sync_router', sync_router)
    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    monkeypatch.setattr(pe_encoder, 'PEEncoder', lambda **_kw: object())
    monkeypatch.setattr(registry, 'get_class_registry', _Registry)
    monkeypatch.setattr(ingest, 'CurationIngestService', lambda **kw: SimpleNamespace(**kw))
    worker = WorkerIngest()
    try:
        return await worker.service()
    finally:
        await worker.aclose()


async def _dataset_import(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(import_job, 'get_class_registry', _Registry)
    runtime: Any = SimpleNamespace(pool=object(), engine=object(), pe_encoder=object())
    return await import_job._import_service(runtime, need_detector=True)


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, SuppressionSettings]:
    """The model repository holds the top-k detector ``det``; the returned dict is what the user saved."""
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    suppression._parsed_head.cache_clear()
    write_model(tmp_path, 'det', TOPK)
    project_has_no_stored_choice(monkeypatch)
    monkeypatch.setattr(ingest_detector, 'refreshed_ingest_profiles', _profiles)
    monkeypatch.setattr(ingest_policy_store, 'get_ingest_policy', _policy)
    rows: dict[str, SuppressionSettings] = {}

    async def read(models: list[str]) -> dict[str, SuppressionSettings]:
        return {m: rows[m] for m in models if m in rows}

    monkeypatch.setattr(suppression, 'stored_for', read)
    return rows


@pytest.mark.parametrize('build', [_route, _worker, _dataset_import])
def test_an_ingest_asks_for_the_default_floor_until_the_user_saves_one(
    monkeypatch: pytest.MonkeyPatch, stored: dict[str, SuppressionSettings], build: Build
) -> None:
    service = asyncio.run(build(monkeypatch))
    assert service.suppression['det'].conf == TOPK_DEFAULT_CONF
    stored['det'] = SuppressionSettings(conf=0.02)
    service = asyncio.run(build(monkeypatch))
    assert service.suppression['det'].conf == 0.02


@pytest.mark.parametrize(('profile_floor', 'saved'), [(0.4, None), (0.05, None), (0.4, 0.02)])
def test_the_region_detector_asks_for_its_profiles_floor_until_the_user_saves_one(
    stored: dict[str, SuppressionSettings], profile_floor: float, saved: float | None
) -> None:
    if saved is not None:
        stored['det'] = SuppressionSettings(conf=saved)
    plan = asyncio.run(RegionDetector(_profile(profile_floor))._plan())
    assert plan.region_detector is not None
    assert plan.region_detector.suppression.conf == (profile_floor if saved is None else saved)


def test_the_pose_model_asks_for_the_same_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    async def served(_model: str, _may_load: object = None) -> Any:
        return SimpleNamespace(input_size=640)

    monkeypatch.setattr(engine_inference, '_served_input', served)
    spec = asyncio.run(engine_inference.pose_spec())
    assert spec.model == ServedModels.POSE_MODEL
    assert spec.suppression == SuppressionSettings(conf=TOPK_DEFAULT_CONF)
