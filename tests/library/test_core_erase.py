"""``DELETE /query/image`` erases one photo inside the request: the job row is made, claimed, run and
finished by ``core_erase.erase_photo``, with the same audit row a queued erase leaves.

Pending the wave run (``-m db``): they need the test database.
"""

from __future__ import annotations

import asyncio

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.db.session import async_session_factory
from src.services import core_erase
from src.services.erasure import runner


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
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def files_removed(_project: object, row: object) -> object:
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
    assert (
        world.sql(
            'SELECT count(*) FROM erasure_jobs e JOIN jobs j ON j.id = e.job_id WHERE j.project_id = %s',
            world.project,
        )[0][0]
        >= 1
    )
