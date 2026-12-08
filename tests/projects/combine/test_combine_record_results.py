"""What a combine page copies of a source's machine results and region work (needs PostgreSQL 18;
pending the wave run): D-Q2 (dismissals, audit flags, scores, region boxes) and D-Q5 (a region-class
item becomes a box on its parent).

Each test seeds a source through the production writers (``record_seed``), copies its page into a new
target (``record_job.Job``) and compares the target's folded state with the source's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import sql

from . import record_seed as seed
from .record_job import Job, boxes, fold


if TYPE_CHECKING:
    from .world import RecordWorld


pytestmark = pytest.mark.db

MACHINE_ROWS = {
    'class_opinions': 'SELECT i.crop_id::text, t.source, t.class_name, t.outcome',
    'item_scores': 'SELECT i.crop_id::text, t.kind, t.score',
    'item_projections': 'SELECT i.crop_id::text, t.x, t.y',
    'probe_predictions': 'SELECT i.crop_id::text, t.class_name, t.confidence, t.entropy',
}
# the columns of ``record_job.PARITY`` by name
VLM_DISMISSED, PROBE_DISMISSED, NEEDS_NEW_CLASS, AUDIT_SAMPLE = 8, 10, 9, 11
REVIEW_DISMISSED = 7


def _machine_rows(world: RecordWorld, slug: str) -> dict[str, list[tuple[Any, ...]]]:
    """The machine result rows of the project, by table, each as (crop id, columns...)."""
    project = world.records[slug].id
    out: dict[str, list[tuple[Any, ...]]] = {}
    for table, select in MACHINE_ROWS.items():
        rows = sql(
            world.pg,
            f'{select} FROM {table} t JOIN items i USING (item_key) '  # catalogue names
            'WHERE t.project_id = %s ORDER BY 1, 2',
            project,
        )
        out[table] = [(r[0].replace('-', ''), *r[1:]) for r in rows]
    return out


@pytest.mark.asyncio
async def test_dismissals_flags_and_machine_scores_are_copied(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('res-a', ['car', 'truck'])
    _, (vlm, probe, flagged, audited) = await world.add_image(
        'res-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4]},
            {'bbox': [0.5, 0.5, 0.9, 0.9]},
            {'bbox': [0.1, 0.6, 0.3, 0.9]},
            {'bbox': [0.6, 0.1, 0.9, 0.4], 'cls': 'car'},
        ],
    )
    await seed.vlm_opinion(world, 'res-a', vlm, 'car')
    await seed.dismiss_vlm(world, 'res-a', vlm, 'car')
    await seed.scores(world, 'res-a', vlm, uniqueness=0.25, xy=(0.1, 0.2))
    await seed.scores(world, 'res-a', probe, uniqueness=0.75, xy=(0.3, 0.4))
    await seed.dismiss_probe(world, 'res-a', probe, 'truck')
    await seed.flag_new_class(world, 'res-a', flagged, 'a bus')
    await seed.sample_for_audit(world, 'res-a', audited, 'car')
    await seed.dismiss_review(world, 'res-a', audited)
    source = fold(world, 'res-a')
    # the source really holds each decision (a copy of nothing would otherwise pass)
    assert source[vlm][VLM_DISMISSED]
    assert source[probe][PROBE_DISMISSED]
    assert source[flagged][NEEDS_NEW_CLASS]
    assert source[audited][AUDIT_SAMPLE]
    assert source[audited][REVIEW_DISMISSED]
    machine = _machine_rows(world, 'res-a')
    assert all(machine.values())

    job = Job(world, ['res-a'], 'res-t', ['car', 'truck'])
    await job.start()
    await job.copy(0)

    assert fold(world, 'res-t') == source
    assert _machine_rows(world, 'res-t') == machine


@pytest.mark.asyncio
async def test_region_boxes_a_person_accepted_and_a_machine_proposed_are_copied(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('box-a', ['car'])
    await seed.region_profile(world, 'box-a')  # the fold reads box texts through it
    _, (proposed, accepted) = await world.add_image(
        'box-a', items=[{'bbox': [0.1, 0.1, 0.9, 0.5]}, {'bbox': [0.1, 0.55, 0.9, 0.95]}]
    )
    await seed.machine_box(world, 'box-a', proposed, [0.12, 0.12, 0.3, 0.3], 'abc')
    with world.bound('box-a') as harness:
        await harness.person_region_box([accepted], [0.2, 0.6, 0.4, 0.8])
    source = boxes(world, 'box-a')
    assert {s for s, *_ in source.values()} == {'proposed', 'accepted'}
    assert 'abc' in {text for *_, text in source.values()}

    job = Job(world, ['box-a'], 'box-t', ['car'], profile=True)
    await job.start()
    await job.copy(0)

    assert boxes(world, 'box-t') == source
    assert fold(world, 'box-t') == fold(world, 'box-a')


def _by_bbox(world: RecordWorld, slug: str, crop: str) -> dict[tuple[float, ...], str]:
    """The folded state of each box of one item, by its box."""
    return {
        tuple(round(float(v), 3) for v in bbox.strip('{}').split(',')): state
        for (c, _), (state, bbox, _) in boxes(world, slug).items()
        if c == crop
    }


@pytest.mark.asyncio
async def test_region_class_items_become_boxes_on_their_parent(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('reg-a', ['car', 'wheel'])
    _, (parent, validated, unvalidated) = await world.add_image(
        'reg-a',
        items=[
            {'bbox': [0.05, 0.05, 0.95, 0.95]},
            {'bbox': [0.2, 0.6, 0.4, 0.8], 'cls': 'wheel'},
            {'bbox': [0.6, 0.6, 0.8, 0.8]},
        ],
    )
    await seed.vlm_opinion(world, 'reg-a', unvalidated, 'wheel')
    source = fold(world, 'reg-a')
    assert source[validated][3] is True  # class_validated
    assert source[unvalidated][0] == 'wheel'
    assert source[unvalidated][3] is False

    job = Job(world, ['reg-a'], 'reg-t', ['car'], region=('wheel',))
    await job.start()
    await job.copy(0)

    target = fold(world, 'reg-t')
    assert set(target) == {parent}  # a region class is no item class of the target
    assert job.counts['regions_attached'] == 2
    assert 'regions_standalone' not in job.counts
    # D-Q5: a validated item is an accepted box, an unvalidated one a proposed box
    assert _by_bbox(world, 'reg-t', parent) == {
        (0.2, 0.6, 0.4, 0.8): 'accepted',
        (0.6, 0.6, 0.8, 0.8): 'proposed',
    }
    detectors = sql(
        world.pg,
        'SELECT detector, state FROM region_boxes WHERE project_id = %s',
        world.records['reg-t'].id,
    )
    assert detectors == [('combine', 'proposed')]
    # D-H: the box a person validated ranks as a person in the target (the lock rule protects it)
    carried = sql(
        world.pg,
        'SELECT actor_kind, carried_actor_kind FROM claims WHERE project_id = %s '
        "AND kind = 'box_created'",
        world.records['reg-t'].id,
    )
    assert carried == [('combine', 'human')]
