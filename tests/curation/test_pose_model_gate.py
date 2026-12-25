"""Where the pose model is required (plan 13 card VC5): by a run that carries the pose branch, not by the recipe.

A project whose choice runs ``pose`` while the model is missing can still read its recipe, which the open-vocab drain,
a detect reprocess and a dataset import all do; only an ingest (the service of a route that stores photos) is refused.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from _switch_sets import faces_switch

from curation.ingest_fakes import project_has_no_stored_choice
from src.core.exceptions import RequestRejectedError
from src.db.repos.settings import SettingsRow
from src.domain.processing_choice import resolve_choice
from src.services.curation import ingest_library_settings, ingest_service_factory, stage_model
from src.services.curation.ingest_recipe import curation_recipe
from src.services.curation.processing_store import StoredProcessing
from tests._fake_args import fake_as


def _pose_recipe() -> Any:
    choice = resolve_choice('workspace', stages={'detect', 'pose'}, allowed=faces_switch(True))
    return curation_recipe(None, choice)


@pytest.fixture
def no_pose_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage_model, '_installed', lambda _stage: False)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything ``get_ingest_service`` reads before the recipe is looked at."""
    import src.main as main_module

    async def profiles() -> Any:
        return SimpleNamespace(detectors=[SimpleNamespace(detector_model='det')])

    async def policy() -> Any:
        return object()

    monkeypatch.setattr(main_module.app.state, 'pe_encoder', object(), raising=False)
    monkeypatch.setattr(ingest_service_factory, 'refreshed_ingest_profiles', profiles)
    monkeypatch.setattr(ingest_service_factory, 'get_ingest_policy', policy)


@pytest.mark.asyncio
async def test_a_recipe_is_read_without_the_pose_model(
    monkeypatch: pytest.MonkeyPatch, no_pose_model: None
) -> None:
    project_has_no_stored_choice(monkeypatch)

    async def read(_session: Any, _project: Any, kind: Any) -> StoredProcessing:
        choice = resolve_choice(kind, stages={'detect', 'pose'}, allowed=faces_switch(True))
        return StoredProcessing(
            choice, 1, fake_as(SettingsRow, SimpleNamespace(library={}, processing=None))
        )

    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)
    recipe = await ingest_library_settings.project_recipe(None)
    assert recipe.runs('pose')
    recipes = await ingest_library_settings.project_recipes(None, [None])
    assert recipes[0].runs('pose')


@pytest.mark.asyncio
async def test_an_ingest_service_whose_recipe_runs_pose_is_refused_without_the_model(
    served: None, no_pose_model: None
) -> None:
    with pytest.raises(RequestRejectedError) as err:
        await ingest_service_factory.get_ingest_service(object(), _pose_recipe())
    assert err.value.status_code == 409
    assert err.value.detail['reason'] == 'model_missing'


@pytest.mark.asyncio
async def test_a_reprocess_service_is_not_refused_for_a_missing_pose_model(
    served: None, no_pose_model: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.app.resources as resources_module

    monkeypatch.setattr(resources_module, 'get_async_model_pool', object)
    monkeypatch.setattr(resources_module, 'get_frame_engine_pool', object)

    class Registry:
        async def snapshot(self) -> Any:
            return object()

    async def stored(_names: Any) -> Any:
        return {}

    monkeypatch.setattr(ingest_service_factory.model_suppression, 'stored_for', stored)
    monkeypatch.setattr(ingest_service_factory, 'CurationIngestService', lambda **kw: kw['recipe'])
    service: Any = await ingest_service_factory.get_ingest_service(
        Registry(), _pose_recipe(), stage_models_required=False
    )
    assert service.runs('pose')
