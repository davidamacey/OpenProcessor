"""P3F item 2: deleting a project that owns a cross-project-shared
promoted model (projects_plan.md §5.5) is refused (409 ``in_use``)
unless ``force=True``, in which case the bypass is logged distinctly.

Sharing on for one of the project's own models blocks the delete; the 409
names the models and the projects whose ACTIVE detection profile uses them;
``force`` still proceeds past an uploaded model, never past a model trained in the project
(its media is what the model was trained on): the share is removed first.
"""

from __future__ import annotations

import asyncio

import psycopg
import pytest
from _accounts_rows import person

from src.core.exceptions import RequestRejectedError
from src.services.accounts import deletion
from src.services.projects import delete as delete_mod, lifecycle
from src.services.projects.registry import ProjectRegistry, set_project_registry
from tests._project_factory import create_project

from . import _promoted_seed as promoted_seed
from .conftest import seed_default_project


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]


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


def _write_promote_json(
    tmp_path, model_name: str, *, project: str, shared: bool, origin: str = 'trained'
) -> None:
    (tmp_path / 'served_models' / model_name).mkdir(parents=True, exist_ok=True)
    promoted_seed.stage(model_name, project=project, shared=shared, origin=origin)


def test_delete_refuses_when_project_owns_a_shared_model(tmp_path) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=True)

    async def _run() -> None:
        # P3F item 3 (B2(a) residual): create_project's registry
        # refresh_strict() needs a real, reachable registry bound during
        # the create itself -- set it before create_project runs.
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='cars', confirm='cars')
        detail = exc_info.value.detail
        assert detail['error'] == 'in_use'
        assert 'cars__detector_v1' in detail['message']
        assert detail['projects'] == []

    asyncio.run(_run())


def test_delete_force_bypasses_shared_model_block_and_logs(tmp_path, monkeypatch) -> None:
    _write_promote_json(
        tmp_path, 'cars__detector_v1', project='cars', shared=True, origin='uploaded'
    )

    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        delete_mod.logger,
        'warning',
        lambda event, **fields: warnings.append((event, fields)),
    )

    async def _run() -> None:
        # P3F item 3 (B2(a) residual): create_project's registry
        # refresh_strict() needs a real, reachable registry bound during
        # the create itself -- set it before create_project runs.
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        record = await delete_mod.delete_project(slug='cars', confirm='cars', force=True)
        assert record.status == 'deleting'

    asyncio.run(_run())

    events = [event for event, _ in warnings]
    assert 'project_delete_forced_past_shared_models' in events
    fields = next(f for e, f in warnings if e == 'project_delete_forced_past_shared_models')
    assert fields['project'] == 'cars'
    assert fields['shared_models'] == ['cars__detector_v1']


def test_delete_allowed_when_project_has_no_shared_models(tmp_path) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=False)

    async def _run() -> None:
        # P3F item 3 (B2(a) residual): create_project's registry
        # refresh_strict() needs a real, reachable registry bound during
        # the create itself -- set it before create_project runs.
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        record = await delete_mod.delete_project(slug='cars', confirm='cars')
        assert record.status == 'deleting'

    asyncio.run(_run())


def test_delete_refusal_names_the_project_whose_active_profile_uses_the_model(
    tmp_path, monkeypatch
) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=True)

    async def _users(model_name):
        assert model_name == 'cars__detector_v1'
        return [('dogs', 'dog_profile'), ('cars', 'own_profile')]

    monkeypatch.setattr('src.services.config_store.project_usage.active_detector_users', _users)

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='cars', confirm='cars')
        detail = exc_info.value.detail
        assert detail['error'] == 'in_use'
        assert detail['projects'] == ['dogs']
        assert detail['used_by'] == [{'project': 'dogs', 'profile': 'dog_profile'}]

    asyncio.run(_run())


def test_delete_fails_closed_when_another_project_cannot_be_read(tmp_path, monkeypatch) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=True)

    async def _broken(_model_name):
        raise ConnectionError('opensearch down')

    monkeypatch.setattr('src.services.config_store.project_usage.active_detector_users', _broken)

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        await create_project(slug='cars', display_name='Cars')
        await promoted_seed.seed()
        await create_project(slug='dogs', display_name='Dogs')

        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='cars', confirm='cars')
        assert exc_info.value.status_code == 503
        assert exc_info.value.detail['error'] == 'config_store_unavailable'

    asyncio.run(_run())


async def _two_projects(tmp_path, *, origin: str, shared: bool = True) -> None:
    _write_promote_json(tmp_path, 'cars__detector_v1', project='cars', shared=shared, origin=origin)
    set_project_registry(ProjectRegistry())
    await seed_default_project()
    await create_project(slug='cars', display_name='Cars')
    await promoted_seed.seed()
    await create_project(slug='dogs', display_name='Dogs')


async def _status(slug: str) -> str:
    record = await lifecycle._resolve_existing(slug)
    assert record is not None
    return record.status


def test_a_shared_trained_model_stops_the_delete_even_with_force(tmp_path) -> None:
    async def _run() -> None:
        await _two_projects(tmp_path, origin='trained')
        for force in (False, True):
            with pytest.raises(RequestRejectedError) as exc_info:
                await delete_mod.delete_project(slug='cars', confirm='cars', force=force)
            assert exc_info.value.status_code == 409
            detail = exc_info.value.detail
            assert detail['error'] == 'in_use'
            assert detail['message'] == (
                'The model "cars__detector_v1" was trained in this project and is shared with '
                'default. Stop sharing it first.'
            )
            assert await _status('cars') != 'deleting'

    asyncio.run(_run())


def test_a_shared_uploaded_model_stops_the_delete_without_force_only(tmp_path) -> None:
    async def _run() -> None:
        await _two_projects(tmp_path, origin='uploaded')
        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='cars', confirm='cars')
        assert 'opted into cross-project sharing' in exc_info.value.detail['message']
        record = await delete_mod.delete_project(slug='cars', confirm='cars', force=True)
        assert record.status == 'deleting'

    asyncio.run(_run())


def test_the_delete_is_allowed_once_the_share_is_removed(tmp_path) -> None:
    from src.db.repos import projects as projects_repo
    from src.db.session import async_session_factory, deployment_tx
    from src.services.training import model_registry

    async def _run() -> None:
        await _two_projects(tmp_path, origin='trained')
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            owner = await projects_repo.get_by_slug(session, 'cars')
        assert owner is not None
        await model_registry.set_sharing(
            owner.id,
            'cars__detector_v1',
            shared=False,
            expected_revision=2,
            consumers=[],
            requested_by='test',
        )
        record = await delete_mod.delete_project(slug='cars', confirm='cars')
        assert record.status == 'deleting'

    asyncio.run(_run())


def test_the_dry_run_names_a_shared_trained_model_as_blocking(tmp_path) -> None:
    async def _run() -> None:
        await _two_projects(tmp_path, origin='trained')
        report = await delete_mod.dry_run_delete(slug='cars')
        assert 'in_use' in report['blocking']
        found = [b for b in report['blocking_detail'] if b['code'] == 'in_use']
        assert 'cars__detector_v1' in found[0]['message']
        assert 'default' in found[0]['message']

    asyncio.run(_run())


def test_the_dry_run_of_a_shared_uploaded_model_does_not_block(tmp_path) -> None:
    async def _run() -> None:
        await _two_projects(tmp_path, origin='uploaded')
        report = await delete_mod.dry_run_delete(slug='cars')
        assert 'in_use' not in report['blocking']

    asyncio.run(_run())


def test_a_retry_of_a_deleting_project_passes_the_guard(tmp_path) -> None:
    async def _run() -> None:
        await _two_projects(tmp_path, origin='trained', shared=False)
        assert (await delete_mod.delete_project(slug='cars', confirm='cars')).status == 'deleting'
        promoted_seed.stage('cars__other_v1', project='cars', shared=True, origin='trained')
        await promoted_seed.seed()
        record = await delete_mod.delete_project(slug='cars', confirm='cars')
        assert record.status == 'deleting'

    asyncio.run(_run())


async def _share(owner: str, name: str, *consumers: str) -> None:
    from src.db.repos import projects as projects_repo
    from src.db.session import async_session_factory, deployment_tx
    from src.services.training import model_registry

    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        ids = {}
        for slug in (owner, *consumers):
            row = await projects_repo.get_by_slug(session, slug)
            assert row is not None, slug
            ids[slug] = row.id
    await model_registry.set_sharing(
        ids[owner],
        name,
        shared=True,
        expected_revision=1,
        consumers=[ids[slug] for slug in consumers],
        requested_by='test',
    )


def _shares(pg) -> tuple[set[tuple[str, str]], dict[str, int]]:
    """Every share as (model, consumer), and each model's sharing revision."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT m.name, p.slug FROM model_shares s JOIN models m ON m.id = s.model_id '
            'JOIN projects p ON p.id = s.consumer_project_id'
        ).fetchall()
        revisions = conn.execute('SELECT name, sharing_revision FROM models').fetchall()
    return set(rows), dict(revisions)


def test_a_deleted_persons_libraries_that_share_with_each_other_are_deleted(
    pg, tmp_path, monkeypatch
) -> None:
    """The guard refuses a library whose trained model is shared, so two libraries of one person that
    share with each other would wait on each other forever. A share with somebody else's library
    stays and still refuses."""
    queued: list[str] = []

    async def queue(_db: object, slug: str) -> None:
        queued.append(slug)

    monkeypatch.setattr(delete_mod, 'start_project_delete', queue)

    async def _run() -> None:
        set_project_registry(ProjectRegistry())
        await seed_default_project()
        for slug in ('alpha', 'beta', 'gamma', 'theirs'):
            await create_project(slug=slug, display_name=slug.title())
        for slug in ('alpha', 'beta', 'gamma'):
            _write_promote_json(tmp_path, f'{slug}__detector_v1', project=slug, shared=False)
        await promoted_seed.seed()
        await _share('alpha', 'alpha__detector_v1', 'beta')
        await _share('beta', 'beta__detector_v1', 'alpha')
        await _share('gamma', 'gamma__detector_v1', 'alpha', 'theirs')
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            leaving = person(conn, state='deleting')
            public_id = conn.execute(
                "UPDATE users SET delete_after = now() - interval '1 minute' "
                'WHERE user_key = %s RETURNING id',
                (leaving,),
            ).fetchall()[0][0]
            staying = person(conn)
            for slug, key in (
                ('alpha', leaving),
                ('beta', leaving),
                ('gamma', leaving),
                ('theirs', staying),
            ):
                # a create gives the library to the install owner; hand it over
                conn.execute(
                    'UPDATE project_members SET user_key = %s '
                    'WHERE project_id = (SELECT id FROM projects WHERE slug = %s)',
                    (key, slug),
                )

        report = await deletion.run_due()

        assert report.started.get(public_id) == ['alpha', 'beta'], report.blocked
        assert queued == ['alpha', 'beta']
        assert report.blocked[public_id] == ['gamma']
        shares, revisions = _shares(pg)
        assert shares == {('gamma__detector_v1', 'theirs')}
        with pytest.raises(RequestRejectedError) as exc_info:
            await delete_mod.delete_project(slug='gamma', confirm='gamma')
        assert 'is shared with theirs. Stop sharing it first.' in exc_info.value.detail['message']

        again = await deletion.run_due()

        assert again.blocked[public_id] == ['gamma']
        assert _shares(pg) == (shares, revisions)

    asyncio.run(_run())
