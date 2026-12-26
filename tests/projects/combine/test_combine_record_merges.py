"""Duplicate photos across three sources on the record (needs PostgreSQL 18; pending the wave run):
conflict origins accumulate (B1), a tie keeps the first source (B3), and a later source's import
label over a machine item takes over.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from curation.dataset_import.harness import write_image
from fixtures.job_rows import sql

from . import record_seed as seed
from .record_job import Job, fold


if TYPE_CHECKING:
    from .world import RecordWorld


pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.5, 0.5]
CLASS_NAME, CLASS_SOURCE, LABEL_SOURCE, VALIDATED, HOLDOUT = 0, 1, 2, 3, 6  # ``record_job.PARITY``


def _claims(world: RecordWorld, slug: str, kind: str, where: str = 'true') -> list[tuple]:
    """``(op id, actor, payload)`` of the project's live ``kind`` claims, oldest first."""
    return sql(
        world.pg,
        'SELECT op_id, actor, payload FROM claims WHERE project_id = %s AND kind = %s '  # catalogue
        f'AND {where} ORDER BY claim_id',
        world.records[slug].id,
        kind,
    )


@pytest.mark.asyncio
async def test_conflict_origins_accumulate_over_three_sources(record_world: RecordWorld) -> None:
    world = record_world
    classes = ['car', 'truck', 'bus']
    for slug in ('org-a', 'org-b', 'org-c'):
        await world.project(slug, classes)
    both = await seed.same_photo(
        world,
        {
            'org-a': [{'bbox': BOX, 'cls': 'car'}],
            'org-b': [{'bbox': BOX, 'cls': 'truck'}],
            'org-c': [{'bbox': BOX, 'cls': 'bus'}],
        },
        seed=11,
    )
    (crop_a,), (crop_b,), (crop_c,) = (crops for _, crops in both.values())

    job = Job(world, ['org-a', 'org-b', 'org-c'], 'org-t', classes)
    await job.start()
    for n in range(3):
        await job.copy(n)

    target = fold(world, 'org-t')
    assert set(target) == {crop_a}  # one photo, one item: the duplicates merge into the first
    assert target[crop_a][CLASS_NAME] == 'car'
    assert sql(
        world.pg,
        'SELECT combine_conflict FROM item_state WHERE project_id = %s',
        world.records['org-t'].id,
    ) == [(True,)]
    # each later source adds its own conflict claim under its own operation; none replaces another
    conflicts = _claims(world, 'org-t', 'combine_conflict', "payload->'origins' <> '[]'::jsonb")
    assert [(op, p['origins']) for op, _, p in conflicts] == [
        (job.ctx.op_ids[1], [f'org-a:{crop_a}', f'org-b:{crop_b}']),
        (job.ctx.op_ids[2], [f'org-a:{crop_a}', f'org-c:{crop_c}']),
    ]


@pytest.mark.asyncio
async def test_on_a_tie_the_first_source_wins(record_world: RecordWorld) -> None:
    world = record_world
    for slug in ('tie-a', 'tie-b', 'tie-c'):
        await world.project(slug, ['car'])
    both = await seed.same_photo(
        world,
        {
            'tie-a': [{'bbox': BOX, 'cls': 'car'}],
            'tie-b': [{'bbox': BOX, 'cls': 'car'}],  # two people say the same: a tie
            'tie-c': [{'bbox': BOX}],
        },
        seed=12,
    )
    await seed.vlm_opinion(
        world, 'tie-c', both['tie-c'][1][0], 'car'
    )  # a machine's label: rank below

    job = Job(world, ['tie-a', 'tie-b', 'tie-c'], 'tie-t', ['car'])
    await job.start()
    for n in range(3):
        await job.copy(n)

    (crop,) = fold(world, 'tie-t')
    assert fold(world, 'tie-t')[crop] == fold(world, 'tie-a')[crop]
    # the class claim in the target is source 1's: neither later source wrote a class
    ((op, actor, _),) = _claims(world, 'tie-t', 'class_set')
    assert op == job.ctx.op_ids[0]
    assert actor.endswith('tie-a')
    assert sql(
        world.pg,
        'SELECT count(*) FROM class_opinions WHERE project_id = %s',
        world.records['tie-t'].id,
    ) == [(0,)]
    # each later source still left its merge record, which is no conflict
    merged = _claims(world, 'tie-t', 'combine_conflict', "payload->'origins' = '[]'::jsonb")
    assert [op for op, _, _ in merged] == list(job.ctx.op_ids[1:])
    assert sql(
        world.pg,
        'SELECT combine_conflict FROM item_state WHERE project_id = %s',
        world.records['tie-t'].id,
    ) == [(False,)]


@pytest.mark.asyncio
async def test_a_later_sources_import_label_over_a_machine_item_takes_over(
    record_world: RecordWorld,
) -> None:
    world = record_world
    for slug in ('imp-a', 'imp-b'):
        await world.project(slug, ['car'])
    # the dataset's first image: the same bytes in both projects, the same box
    first = world.tmp / 'first.jpg'
    write_image(first, (100, 100), 'red')
    _, (machine,) = await world.add_image(
        'imp-a', data=first.read_bytes(), items=[{'bbox': [0.4, 0.4, 0.6, 0.6]}]
    )
    await seed.vlm_opinion(world, 'imp-a', machine, 'car')
    await world.import_dataset('imp-b', {'train': {'one': ['0 0.5 0.5 0.2 0.2']}}, ['car'])
    ((labelled, imported),) = fold(world, 'imp-b').items()
    before = fold(world, 'imp-a')[machine]
    assert before[CLASS_NAME] == 'car'
    assert before[VALIDATED] is False
    assert imported[VALIDATED] is True

    job = Job(world, ['imp-a', 'imp-b'], 'imp-t', ['car'])
    await job.start()
    await job.copy(0)
    assert fold(world, 'imp-t')[machine][:4] == before[:4]
    await job.copy(1)

    target = fold(world, 'imp-t')
    assert set(target) == {machine}  # the import's item merged into the machine's
    assert target[machine][CLASS_NAME : VALIDATED + 1] == imported[CLASS_NAME : VALIDATED + 1], (
        labelled
    )
    assert [op for op, _, _ in _claims(world, 'imp-t', 'class_set')] == [job.ctx.op_ids[1]]
    assert sql(
        world.pg,
        'SELECT combine_conflict FROM item_state WHERE project_id = %s',
        world.records['imp-t'].id,
    ) == [(False,)]


@pytest.mark.asyncio
async def test_a_later_source_brings_no_machine_class_onto_a_held_out_item(
    record_world: RecordWorld,
) -> None:
    """The first source's item is held out, and a person clears its class in the target between the two pages.
    The second source's answer is older than the target's freeze, so a copied row would give the held item a
    class."""
    world = record_world
    for slug in ('held-a', 'held-b'):
        await world.project(slug, ['car'])
    _, (crop_b,) = await world.add_image('held-b', seed=23, items=[{'bbox': BOX}])
    await seed.vlm_opinion(world, 'held-b', crop_b, 'car')
    _, (crop_a,) = await world.add_image('held-a', seed=23, items=[{'bbox': BOX, 'holdout': True}])

    job = Job(world, ['held-a', 'held-b'], 'held-t', ['car'])
    await job.start()
    await job.copy(0)
    await seed.clear_class(world, 'held-t', crop_a)
    await job.copy(1)

    assert set(fold(world, 'held-t')) == {crop_a}
    assert sql(
        world.pg,
        "SELECT count(*) FROM class_opinions WHERE project_id = %s AND source = 'vlm'",
        world.records['held-t'].id,
    ) == [(0,)]
    target = fold(world, 'held-t')
    assert target[crop_a][CLASS_NAME] is None
    assert target[crop_a][HOLDOUT] is True
    # the later source still left its merge record on the item it merged into
    merged = _claims(world, 'held-t', 'combine_conflict', "payload->'origins' = '[]'::jsonb")
    assert [op for op, _, _ in merged] == [job.ctx.op_ids[1]]
