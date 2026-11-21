"""A combine page on the record: what the target folds to equals what the source folds to (needs
PostgreSQL 18; pending the wave run).

Sources are seeded through the production paths (``RecordWorld``); a page of each is read with
``source.read_page`` and written with ``record_copy.copy_page`` (``record_job.Job``). The checks are
on the folded state (``item_state``, ``box_state``) of the target against the source, never on the
rows the copy wrote, and on the claims' operations. The paths of the machine results, region items,
files, positions, vectors and merges are in ``test_combine_record_paths.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import sql

from .record_job import Job, boxes, fold, held_out_by_split


if TYPE_CHECKING:
    from .record_world import RecordWorld


pytestmark = pytest.mark.db


@pytest.mark.asyncio
async def test_a_combined_item_folds_in_the_target_as_it_did_in_the_source(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('par-a', ['car', 'truck'])
    image, (labelled, frozen, machine) = await world.add_image(
        'par-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'truck'},
            {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'car', 'holdout': True},
            {'bbox': [0.2, 0.6, 0.4, 0.9]},
        ],
    )
    drawn = await world.draw('par-a', image, [0.6, 0.1, 0.9, 0.3], 'car')
    await world.project('par-b', ['truck', 'car'])
    await world.import_dataset(
        'par-b',
        {
            'train': {'one': ['0 0.5 0.5 0.2 0.2'], 'blank': []},
            'test': {'two': ['1 0.4 0.4 0.2 0.2']},
        },
        ['truck', 'car'],
    )
    before = {s: world.snapshot(s) for s in ('par-a', 'par-b')}

    job = Job(world, ['par-a', 'par-b'], 'par-t', ['car', 'truck'])
    await job.start()
    first = await job.copy(0)
    second = await job.copy(1)

    assert first.counts['images_copied'] == 1
    assert first.counts['items_copied'] == 4
    assert second.counts['images_copied'] == 3
    target = fold(world, 'par-t')
    held_out = held_out_by_split(world, 'par-b')
    assert held_out
    for slug in ('par-a', 'par-b'):
        for crop, row in fold(world, slug).items():
            if crop in held_out:  # the one named difference: a test-split photo is held out (D11)
                assert target[crop][:6] + target[crop][7:] == row[:6] + row[7:]
                assert target[crop][6] is True
            else:
                assert target[crop] == row, (slug, crop)
    assert set(target) >= {labelled, frozen, machine, drawn}
    # a person's label stays a person's: it ranks and locks as one
    assert target[labelled][1] == 'human'
    assert target[frozen][6] is True
    assert boxes(world, 'par-a').items() <= boxes(world, 'par-t').items()
    # the sources are unchanged
    assert {s: world.snapshot(s) for s in ('par-a', 'par-b')} == before
    # one operation per (job, source); every claim of a source sits under its own
    ops = sql(
        world.pg,
        "SELECT op_id, actor_kind, count(*) FROM claims WHERE project_id = %s AND actor_kind = 'combine' "
        'GROUP BY op_id, actor_kind',
        world.records['par-t'].id,
    )
    assert {o[0] for o in ops} <= set(job.ctx.op_ids)
    assert len(job.ctx.op_ids) == len(set(job.ctx.op_ids)) == 2


@pytest.mark.asyncio
async def test_a_page_written_twice_writes_the_same_claims_and_counters(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('rep-a', ['car'])
    await world.add_image(
        'rep-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'car', 'holdout': True},
            {'bbox': [0.5, 0.5, 0.9, 0.9]},
        ],
    )
    job = Job(world, ['rep-a'], 'rep-t', ['car'])
    await job.start()
    first = await job.copy(0)
    target = world.records['rep-t'].id
    claims = sql(world.pg, 'SELECT count(*) FROM claims WHERE project_id = %s', target)
    state = fold(world, 'rep-t')
    again = await job.copy(0)
    assert sql(world.pg, 'SELECT count(*) FROM claims WHERE project_id = %s', target) == claims
    assert fold(world, 'rep-t') == state
    assert again.claims == 0
    assert again.counts['images_copied'] == first.counts['images_copied'] == 1
    assert again.counts['items_copied'] == first.counts['items_copied'] == 2


@pytest.mark.asyncio
async def test_a_duplicate_photo_with_another_class_is_a_conflict_the_first_source_keeps(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('dup-a', ['car', 'truck'])
    await world.project('dup-b', ['car', 'truck'])
    box = [0.1, 0.1, 0.5, 0.5]
    _, (one,) = await world.add_image('dup-a', seed=7, items=[{'bbox': box, 'cls': 'car'}])
    _, (two,) = await world.add_image('dup-b', seed=7, items=[{'bbox': box, 'cls': 'truck'}])
    job = Job(world, ['dup-a', 'dup-b'], 'dup-t', ['car', 'truck'])
    await job.start()
    await job.copy(0)
    second = await job.copy(1)
    assert second.counts['images_duplicate'] == 1
    assert second.counts['items_conflicts'] == 1
    folded = fold(world, 'dup-t')
    assert folded[one][0] == 'car'
    assert two not in folded or two == one
    assert sql(
        world.pg,
        'SELECT combine_conflict FROM item_state WHERE project_id = %s',
        world.records['dup-t'].id,
    ) == [(True,)]
