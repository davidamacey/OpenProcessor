"""A combine job must not read terminal while its target is still ``building`` (GH #47): the next
step the job serves would 409 ``project_building`` (needs PostgreSQL 18)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from .scenario import MAPPING, SOURCES, build
from .world import run_job


if TYPE_CHECKING:
    from .world import RecordWorld

pytestmark = pytest.mark.db


@pytest.mark.asyncio
async def test_the_target_is_settled_before_the_result_is_returned(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await build(world)
    order: list[str] = []
    real_settle_log = world.settled

    class Spy(list):  # records the settle call in the same ordered log
        def append(self, ok: bool) -> None:
            order.append(f'settle:{ok}')
            real_settle_log.append(ok)

    world.settled = Spy()
    run = await run_job(world, world.request(SOURCES, MAPPING))
    order.append('returned')
    assert order == ['settle:True', 'returned']
    assert run.status == 'completed', run.error


@pytest.mark.asyncio
async def test_a_failed_settle_fails_the_job_instead_of_completing_it(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await build(world)
    run = await run_job(
        world, world.request(SOURCES, MAPPING), settle_error=RuntimeError('registry down')
    )
    assert run.status == 'failed'
    assert 'could not finish the target' in str(run.error)
    assert world.settled == [True]  # the target was not settled a second time as failed
