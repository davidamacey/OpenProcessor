"""The import's ingest service always holds the frame engine and the model pool: an import that runs
no detector still asks the engine for each photo's size and its grid thumbnail (``size_of_file``),
and the engine is ready only once the frame engine holds its models (``engine_ready``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from curation.ingest_fakes import project_has_no_stored_choice
from src.config import DetectionProfile
from src.services.curation import ingest_detector, ingest_policy_store
from src.services.curation.dataset_import import job as import_job


@pytest.mark.asyncio
@pytest.mark.parametrize('need_detector', [False, True])
async def test_the_import_service_holds_the_engine_and_pool_with_or_without_a_detector(
    monkeypatch: pytest.MonkeyPatch, need_detector: bool
) -> None:
    profile = DetectionProfile(
        name='primary', detector_model='fake_item_detector', assigns_class=False
    )

    async def profiles() -> Any:
        return SimpleNamespace(detectors=(profile,))

    async def policy() -> Any:
        return None

    class _Registry:
        async def snapshot(self) -> Any:
            return None

    monkeypatch.setattr(ingest_detector, 'refreshed_ingest_profiles', profiles)
    monkeypatch.setattr(ingest_policy_store, 'get_ingest_policy', policy)
    monkeypatch.setattr(import_job, 'get_class_registry', _Registry)
    project_has_no_stored_choice(monkeypatch)
    runtime: Any = SimpleNamespace(pool=object(), engine=object(), pe_encoder=object())

    service = await import_job._import_service(runtime, need_detector=need_detector)

    assert service.frame_engine is runtime.engine
    assert service.model_pool is runtime.pool
