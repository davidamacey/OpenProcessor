"""``DELETE /query/image`` erases one photo inside the request: the job row is made, claimed, run and
finished by ``core_erase.erase_photo``, with the same audit row a queued erase leaves.

Pending the wave run (``-m db``): they need the test database.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.db.session import async_session_factory
from src.services import core_erase
from src.services.erasure import runner


if TYPE_CHECKING:
    from fixtures.job_fixtures import FakeProducer


pytestmark = pytest.mark.db


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _erase(world: PeopleWorld, photo_key: int) -> runner.ErasureResult:
    async def outer() -> runner.ErasureResult:
        with world.bound():
            async with async_session_factory()() as session:
                return await core_erase.erase_photo(session, world.project, photo_key)

    return asyncio.run(outer())


def test_one_photo_is_erased_and_its_job_row_is_finished(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch, broker: FakeProducer
) -> None:
    async def files_removed(_project: object, row: object, **_kw: object) -> object:
        return row  # the front's file removal is the erasure runner's own test

    monkeypatch.setattr(runner.files, 'remove_pending', files_removed)
    kept = world.photo(1)
    gone = world.photo(2)
    faces = put_faces(world, [(look(0), 1), (look(1), 2), (look(2), 2)])

    result = _erase(world, gone)

    assert (result.n_photos, result.n_faces) == (1, 2)
    assert world.sql('SELECT count(*) FROM photos WHERE photo_key = %s', gone)[0][0] == 0
    assert world.sql('SELECT count(*) FROM photos WHERE photo_key = %s', kept)[0][0] == 1
    assert world.sql('SELECT count(*) FROM faces WHERE face_key = ANY(%s)', faces[1:])[0][0] == 0
    jobs = world.sql(
        "SELECT status, requested_by FROM jobs WHERE kind = 'library_erasure' AND project_id = %s",
        world.project,
    )
    assert jobs == [('completed', 'core_api')]
    sweeps = world.sql(
        'SELECT status, requested_by, parent_job_id IS NOT NULL FROM jobs '
        "WHERE kind = 'library_render_sweep' AND project_id = %s",
        world.project,
    )
    assert sweeps == [('queued', 'erasure_runner', True)], 'one render sweep per erase'
    assert len(broker.sent()) == 1
    assert (
        world.sql(
            'SELECT count(*) FROM erasure_jobs e JOIN jobs j ON j.id = e.job_id WHERE j.project_id = %s',
            world.project,
        )[0][0]
        >= 1
    )


def test_a_queue_that_is_down_does_not_fail_the_erase_and_the_tick_key_is_free(
    world: PeopleWorld,
    monkeypatch: pytest.MonkeyPatch,
    broker: FakeProducer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The photo is gone and the erase answers; the refused sweep row is ``failed`` (not live), so
    the tick's start of the same exclusive group is not blocked and starts the sweep."""

    async def files_removed(_project: object, row: object, **_kw: object) -> object:
        return row

    monkeypatch.setattr(runner.files, 'remove_pending', files_removed)
    broker.fail_send = True
    gone = world.photo(2)

    with caplog.at_level('WARNING', logger=runner.logger.name):
        result = _erase(world, gone)

    assert result.n_photos == 1
    assert world.sql('SELECT count(*) FROM photos WHERE photo_key = %s', gone)[0][0] == 0
    assert 'render_sweep_deferred_to_tick' in caplog.text
    assert world.sql(
        "SELECT status, error_code FROM jobs WHERE kind = 'library_render_sweep' AND project_id = %s",
        world.project,
    ) == [('failed', 'queue_unavailable')]

    broker.fail_send = False
    from src.services.periodic.runner import start_job_or_busy

    async def tick_start() -> bool:
        with world.bound():
            return await start_job_or_busy(
                world.project, runner.RENDER_SWEEP, 'library_render_sweep:slot:1'
            )

    assert asyncio.run(tick_start()) is True
    assert len(broker.sent()) == 1
    statuses = world.sql(
        "SELECT status FROM jobs WHERE kind = 'library_render_sweep' AND project_id = %s ORDER BY status",
        world.project,
    )
    assert statuses == [('failed',), ('queued',)]
