"""What a person decided about a class in a source still holds after a real page copy (needs
PostgreSQL 18; pending the wave run): a cleared class, and a frozen test item moved in the target.

Each test seeds a source through the production writers (``record_seed``), copies its page into a new
target (``record_job.Job``) and compares the target's folded state with the source's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from . import record_seed as seed
from .record_job import Job, fold


if TYPE_CHECKING:
    from .world import RecordWorld


pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.5, 0.5]
OTHER_BOX = [0.6, 0.6, 0.9, 0.9]
CLASS_NAME, HOLDOUT = 0, 6  # ``record_job.PARITY``


@pytest.mark.asyncio
async def test_a_cleared_class_stays_cleared_in_the_target(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('clr-a', ['car'])
    _, (ordinary, held) = await world.add_image('clr-a', items=[{'bbox': BOX}, {'bbox': OTHER_BOX}])
    await seed.vlm_opinion(world, 'clr-a', ordinary, 'car')
    await seed.vlm_opinion(world, 'clr-a', held, 'car')
    await seed.freeze(world, 'clr-a', held)
    assert fold(world, 'clr-a')[held][CLASS_NAME] == 'car'
    await seed.clear_class(world, 'clr-a', ordinary)
    await seed.clear_class(world, 'clr-a', held)
    source = fold(world, 'clr-a')
    assert (source[ordinary][CLASS_NAME], source[held][CLASS_NAME]) == (None, None)

    job = Job(world, ['clr-a'], 'clr-t', ['car'])
    await job.start()
    await job.copy(0)

    target = fold(world, 'clr-t')
    assert target[held][HOLDOUT] is True
    assert (target[ordinary][CLASS_NAME], target[held][CLASS_NAME]) == (None, None)


@pytest.mark.asyncio
async def test_a_held_out_item_moved_in_the_target_takes_no_answer_from_after_its_freeze(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('late-a', ['car', 'truck'])
    _, (classed, unclassed) = await world.add_image(
        'late-a', items=[{'bbox': BOX}, {'bbox': OTHER_BOX}]
    )
    await seed.vlm_opinion(world, 'late-a', classed, 'car')
    await seed.freeze(world, 'late-a', classed)
    await seed.freeze(world, 'late-a', unclassed)
    await seed.vlm_opinion(world, 'late-a', classed, 'truck', source='open_vocab_target')
    await seed.vlm_opinion(world, 'late-a', unclassed, 'truck')

    job = Job(world, ['late-a'], 'late-t', ['car', 'truck'])
    await job.start()
    await job.copy(0)
    await seed.move(world, 'late-t', classed)
    await seed.move(world, 'late-t', unclassed)

    target = fold(world, 'late-t')
    assert (target[classed][HOLDOUT], target[unclassed][HOLDOUT]) == (True, True)
    assert (target[classed][CLASS_NAME], target[unclassed][CLASS_NAME]) == ('car', None)
