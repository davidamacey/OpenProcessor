"""P3F item 4 (M5 step 4): delete unloads the project's own promoted
models, and the dry run actually reports them (previously hardcoded
``[]`` even when the project owned promoted, shared models).
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.projects import delete as delete_mod
from src.services.projects.registry import ProjectRegistry, set_project_registry
from src.services.projects.store import get_row
from src.services.training import model_promote
from tests._project_factory import create_project

from . import _promoted_seed as promoted_seed
from .conftest import seed_default_project


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'fake_photo_path')]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    import src.config.curation_accessors as curation_mod

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'projects_data'))
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path / 'served_models'))
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(None)
    yield
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(None)


def _write_promote_json(tmp_path, model_name: str, *, project: str, shared: bool) -> None:
    (tmp_path / 'served_models' / model_name).mkdir(parents=True, exist_ok=True)
    promoted_seed.stage(
        model_name, project=project, shared=shared, origin='uploaded' if shared else 'trained'
    )


def test_dry_run_reports_owned_promoted_model(tmp_path) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=True)

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()

        report = await delete_mod.dry_run_delete(slug='cars')
        assert report['promoted_models'] == ['cars__detector_v1']

    asyncio.run(_run())


def test_dry_run_reports_a_private_promoted_model_too(tmp_path) -> None:
    """P3F pass-3 MA2: promoted_models must report EVERY model this
    project owns, private (shared=False, the common case) included --
    previously this enumerated only `_shared_model_users` (the
    `is_model_shared` subset), so a private-only project always
    reported ``[]`` here even though it owned a promoted model."""
    _write_promote_json(tmp_path, 'cars__private_v1', project='cars', shared=False)

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()

        report = await delete_mod.dry_run_delete(slug='cars')
        assert report['promoted_models'] == ['cars__private_v1']

    asyncio.run(_run())


def test_real_delete_unloads_owned_promoted_model(tmp_path, monkeypatch) -> None:
    """force=True bypasses the in_use block (already covered by
    test_delete_shared_model_in_use.py); this proves the finish step
    actually calls the unload primitive for the owned model, never a
    real model call."""
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=True)

    unload_calls: list[str] = []

    async def _fake_unload(served_name: str, *, promoter=None):
        unload_calls.append(served_name)
        return model_promote.UnloadResult(
            served_name=served_name, frame_engine_unloaded=True, directory_removed=True
        )

    # _unload_owned_models does `from ...model_promote import
    # unload_promoted_model` inside its own function body (a local import,
    # re-resolved on every call), so the fake must replace the name in
    # its DEFINING module, not delete_models.py's (which never binds it at
    # module scope).
    monkeypatch.setattr(model_promote, 'unload_promoted_model', AsyncMock(side_effect=_fake_unload))

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        deleting = await delete_mod.delete_project(slug='cars', confirm='cars', force=True)
        assert deleting.status == 'deleting'
        finished = (await delete_mod.delete_project_finish(slug='cars')).record
        assert finished.status == 'deleted'

    asyncio.run(_run())
    assert unload_calls == ['cars__detector_v1']


def test_real_delete_unloads_a_private_promoted_model_with_no_force(tmp_path, monkeypatch) -> None:
    """P3F pass-3 MA2: a project with ONLY private (non-shared)
    promoted models must have them unloaded on a NORMAL delete (no
    ``force`` needed -- private models never trip the ``in_use``
    refusal in the first place, so the old
    ``_shared_model_users``-only wiring meant unload never ran for
    this, the common, case)."""
    _write_promote_json(tmp_path, 'cars__private_v1', project='cars', shared=False)

    unload_calls: list[str] = []

    async def _fake_unload(served_name: str, *, promoter=None):
        unload_calls.append(served_name)
        return model_promote.UnloadResult(
            served_name=served_name, frame_engine_unloaded=True, directory_removed=True
        )

    monkeypatch.setattr(model_promote, 'unload_promoted_model', AsyncMock(side_effect=_fake_unload))

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        # No force=True: a private model must never trip `in_use`.
        deleting = await delete_mod.delete_project(slug='cars', confirm='cars')
        assert deleting.status == 'deleting'
        finished = (await delete_mod.delete_project_finish(slug='cars')).record
        assert finished.status == 'deleted'

    asyncio.run(_run())
    assert unload_calls == ['cars__private_v1']


def test_a_project_whose_model_the_engine_loads_at_start_is_not_deleted(
    tmp_path, monkeypatch
) -> None:
    """Refused before the project is marked, with ``force`` too, and named by the dry run; a list that changed after
    the delete was asked for stops the finish before anything is removed, and the finish completes once it is fixed."""
    _write_promote_json(tmp_path, 'cars__private_v1', project='cars', shared=False)
    unload = AsyncMock(
        return_value=model_promote.UnloadResult(
            served_name='cars__private_v1', frame_engine_unloaded=True, directory_removed=True
        )
    )
    monkeypatch.setattr(model_promote, 'unload_promoted_model', unload)

    async def _refused(call) -> None:
        with pytest.raises(RequestRejectedError) as refused:
            await call
        assert refused.value.status_code == 409
        assert refused.value.detail['error'] == 'model_in_start_list'
        assert 'cars__private_v1' in refused.value.detail['message']
        unload.assert_not_awaited()

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        monkeypatch.setenv('OP_MODEL_PRELOAD', 'pe_image_encoder,cars__private_v1')
        assert 'model_in_start_list' in (await delete_mod.dry_run_delete(slug='cars'))['blocking']
        for force in (False, True):
            await _refused(delete_mod.delete_project(slug='cars', confirm='cars', force=force))
        assert (await get_row('cars')).status == 'active'

        monkeypatch.setenv('OP_MODEL_PRELOAD', 'pe_image_encoder')
        await delete_mod.delete_project(slug='cars', confirm='cars')
        monkeypatch.setenv('OP_MODEL_PRELOAD', 'pe_image_encoder,cars__private_v1')
        await _refused(delete_mod.delete_project_finish(slug='cars'))
        await _refused(delete_mod.delete_project(slug='cars', confirm='cars'))
        monkeypatch.setenv('OP_MODEL_PRELOAD', 'pe_image_encoder')
        finished = (await delete_mod.delete_project_finish(slug='cars')).record
        assert finished.status == 'deleted'

    asyncio.run(_run())
    unload.assert_awaited_once()
