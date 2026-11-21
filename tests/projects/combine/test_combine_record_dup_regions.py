"""A duplicate photo's region boxes on the record (needs PostgreSQL 18; pending the wave run): they
are added to the first source's copy, never twice, and never into a region set a person validated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from . import record_seed as seed
from .record_job import Job, boxes, fold


if TYPE_CHECKING:
    from .world import RecordWorld


pytestmark = pytest.mark.db

CAR = [0.05, 0.05, 0.95, 0.95]
WHEEL = [0.15, 0.6, 0.3, 0.8]
OTHER_WHEEL = [0.6, 0.6, 0.8, 0.8]
REGION_VALIDATED = 14  # a column of ``record_job.PARITY``


def _boxes_of(world: RecordWorld, slug: str, crop: str) -> list[tuple[float, ...]]:
    """The folded boxes of one item, by place."""
    return sorted(
        tuple(round(float(v), 3) for v in bbox.strip('{}').split(','))
        for (c, _), (_, bbox, _) in boxes(world, slug).items()
        if c == crop
    )


async def _duplicate(
    world: RecordWorld, first: list[dict], second: list[dict], seed: int
) -> tuple[str, list[str]]:
    """The same photo in two projects (wheels are a region class); returns the first's image id
    and the crop ids of both, the first's first."""
    for slug in ('dup-a', 'dup-b'):
        await world.project(slug, ['car', 'wheel'])
    image_a, crops_a = await world.add_image('dup-a', seed=seed, items=first)
    _, crops_b = await world.add_image('dup-b', seed=seed, items=second)
    return image_a, [*crops_a, *crops_b]


@pytest.mark.asyncio
async def test_a_validated_region_box_of_a_duplicate_image_is_kept(
    record_world: RecordWorld,
) -> None:
    world = record_world
    # the cars are machine items: a person's car would lock its region set (D-Q5)
    _, (car, *_) = await _duplicate(
        world,
        [{'bbox': CAR}],
        [{'bbox': CAR}, {'bbox': WHEEL, 'cls': 'wheel'}],
        seed=900,
    )
    await seed.vlm_opinion(world, 'dup-a', car, 'car')
    job = Job(world, ['dup-a', 'dup-b'], 'dup-t', ['car'], region=('wheel',))
    await job.start()
    await job.copy(0)
    await job.copy(1)

    assert set(fold(world, 'dup-t')) == {car}
    assert _boxes_of(world, 'dup-t', car) == [tuple(WHEEL)]
    assert job.counts['regions_attached'] == 1


@pytest.mark.asyncio
async def test_a_box_the_priority_copy_already_holds_is_not_added_twice(
    record_world: RecordWorld,
) -> None:
    world = record_world
    items = [{'bbox': CAR, 'cls': 'car'}, {'bbox': WHEEL, 'cls': 'wheel'}]
    _, (car, *_) = await _duplicate(world, items, items, seed=901)
    job = Job(world, ['dup-a', 'dup-b'], 'dup-t', ['car'], region=('wheel',))
    await job.start()
    await job.copy(0)
    await job.copy(1)

    assert _boxes_of(world, 'dup-t', car) == [tuple(WHEEL)]
    assert job.counts['regions_attached'] == 1
    assert job.counts['regions_already_present'] == 1


@pytest.mark.asyncio
async def test_a_validated_region_set_is_not_rewritten_by_a_duplicates_box(
    record_world: RecordWorld,
) -> None:
    world = record_world
    _, (car, *_) = await _duplicate(
        world,
        [{'bbox': CAR, 'cls': 'car'}],
        [{'bbox': CAR, 'cls': 'car'}, {'bbox': OTHER_WHEEL, 'cls': 'wheel'}],
        seed=902,
    )
    with world.bound('dup-a') as harness:
        await harness.person_region_box([car], WHEEL)  # a person's set: it locks the parent
    assert fold(world, 'dup-a')[car][REGION_VALIDATED] is True

    job = Job(world, ['dup-a', 'dup-b'], 'dup-t', ['car'], region=('wheel',))
    await job.start()
    await job.copy(0)
    await job.copy(1)

    assert _boxes_of(world, 'dup-t', car) == [tuple(WHEEL)]
    assert fold(world, 'dup-t')[car][REGION_VALIDATED] is True
    assert job.counts['regions_standalone'] == 1
    assert 'regions_attached' not in job.counts
