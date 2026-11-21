"""The combine job on the record (needs PostgreSQL 18): copy, class identity by name, duplicates
across sources, provenance, and sources left untouched.

Each test runs ``run_job`` (preview, plan, the body a worker runs) over the two-source scenario of
``scenario.py`` and reads the target's folded state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import sql

from . import record_seed as seed
from .record_job import fold
from .scenario import CLASS_NAME, CLASS_SOURCE, MAPPING, S1, S2, SOURCES, VALIDATED, Scenario, build
from .world import run_job


if TYPE_CHECKING:
    from .world import RecordWorld, Run

pytestmark = pytest.mark.db


def _conflicts(world: RecordWorld, slug: str) -> dict[str, bool]:
    rows = sql(
        world.pg,
        'SELECT i.crop_id::text, s.combine_conflict FROM item_state s JOIN items i USING (item_key) '
        'WHERE s.project_id = %s',
        world.records[slug].id,
    )
    return {r[0].replace('-', ''): r[1] for r in rows}


def _classes(world: RecordWorld, slug: str) -> list[tuple[str, int]]:
    rows = sql(
        world.pg,
        'SELECT name, class_id FROM project_classes WHERE project_id = %s ORDER BY class_id',
        world.records[slug].id,
    )
    return [(r[0], r[1]) for r in rows]


def _origins(world: RecordWorld, slug: str) -> set[tuple[str, str]]:
    """The (source project, source image id) of each combine provenance row of the target."""
    rows = sql(
        world.pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE project_id = %s '
        "AND kind = 'combine'",
        world.records[slug].id,
    )
    return {(r[0], str(r[1]).replace('-', '')) for r in rows}


def _photos(world: RecordWorld, slug: str) -> int:
    return int(
        sql(world.pg, 'SELECT count(*) FROM photos WHERE project_id = %s', world.records[slug].id)[
            0
        ][0]
    )


async def _run(world: RecordWorld) -> tuple[Scenario, Run]:
    scenario = await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING))
    assert run.status == 'completed', run.error
    return scenario, run


@pytest.mark.asyncio
async def test_two_sources_combine_into_one_project(record_world: RecordWorld) -> None:
    world = record_world
    sc, run = await _run(world)
    report = run.report
    assert _photos(world, 'combined') == 5  # 3 + 3 photos, the shared one once
    target = fold(world, 'combined')
    assert len(target) == 5  # a: 1 + 1 + 2, b: 1 + the shared two, which land on a's boxes
    assert report['images_copied'] == 5
    assert report['images_duplicate'] == 1
    assert report['items_merged'] == 1
    assert report['items_conflicts'] == 1
    # class identity is the name: B's sedan and lorry arrive as car and truck
    assert target[sc.crops['b1_sedan']][CLASS_NAME] == 'car'
    assert target[sc.crops['a2_truck']][CLASS_NAME] == 'truck'
    assert {name for name, _ in _classes(world, 'combined')} == {'car', 'truck'}


@pytest.mark.asyncio
async def test_provenance_and_label_source_are_preserved(record_world: RecordWorld) -> None:
    world = record_world
    sc, _ = await _run(world)
    target = fold(world, 'combined')
    assert target[sc.crops['a1_car']][CLASS_SOURCE] == 'human'
    assert target[sc.crops['a1_car']][VALIDATED] is True
    assert target[sc.crops['a2_truck']][CLASS_SOURCE] != 'human'
    assert target[sc.crops['a2_truck']][VALIDATED] is False
    origins = _origins(world, 'combined')
    assert ('cars-a', sc.a1) in origins
    assert ('cars-b', sc.b1) in origins
    # the shared photo has one provenance row per source
    assert {('cars-a', sc.a_shared), ('cars-b', sc.b_shared)} <= origins


@pytest.mark.asyncio
async def test_a_duplicate_merges_keeping_the_more_trusted_label(
    record_world: RecordWorld,
) -> None:
    world = record_world
    sc, _ = await _run(world)
    merged = fold(world, 'combined')[sc.crops['b_s1']]  # B's person label beat A's machine one
    assert merged[CLASS_NAME] == 'car'
    assert merged[CLASS_SOURCE] == 'human'
    assert merged[VALIDATED] is True
    assert _conflicts(world, 'combined')[sc.crops['b_s1']] is False


@pytest.mark.asyncio
async def test_a_conflicting_box_keeps_the_priority_label_and_is_flagged(
    record_world: RecordWorld,
) -> None:
    world = record_world
    sc, _ = await _run(world)
    conflict = fold(world, 'combined')[sc.crops['a_s2']]
    assert conflict[CLASS_NAME] == 'car'  # A is listed first; B said truck
    assert conflict[VALIDATED] is False  # the combine never validates
    assert [crop for crop, flagged in _conflicts(world, 'combined').items() if flagged] == [
        sc.crops['a_s2']
    ]


@pytest.mark.asyncio
async def test_priority_follows_list_order(record_world: RecordWorld) -> None:
    world = record_world
    sc = await build(world)
    swapped = {'cars-b': MAPPING['cars-b'], 'cars-a': MAPPING['cars-a']}
    run = await run_job(world, world.request(['cars-b', 'cars-a'], swapped, target='flipped'))
    assert run.status == 'completed', run.error
    assert fold(world, 'flipped')[sc.crops['b_s2']][CLASS_NAME] == 'truck'  # B first: lorry wins


@pytest.mark.asyncio
async def test_target_classes_set_the_registry_order(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING, target_classes=['truck', 'car']))
    assert run.status == 'completed', run.error
    assert _classes(world, 'combined') == [('truck', 0), ('car', 1)]


@pytest.mark.asyncio
async def test_the_sources_are_unchanged(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    before = {s: world.snapshot(s) for s in SOURCES}
    run = await run_job(world, world.request(SOURCES, MAPPING))
    assert run.status == 'completed', run.error
    assert {s: world.snapshot(s) for s in SOURCES} == before


@pytest.mark.asyncio
async def test_validated_only_copies_validated_items_and_their_frames(
    record_world: RecordWorld,
) -> None:
    world = record_world
    sc = await build(world)
    run = await run_job(
        world, world.request(SOURCES, MAPPING, include={'cars-a': 'validated_only'})
    )
    assert run.status == 'completed', run.error
    target = fold(world, 'combined')
    assert sc.crops['a1_car'] in target  # a person's
    assert sc.crops['a2_truck'] not in target  # a machine's guess, left out
    from_a = {image for project, image in _origins(world, 'combined') if project == 'cars-a'}
    assert from_a == {sc.a1}


@pytest.mark.asyncio
async def test_a_skipped_class_is_dropped_and_the_others_keep_their_vectors(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('psrc', ['car', 'bus'])
    _, (car, bus) = await world.add_image('psrc', items=[{'bbox': S1}, {'bbox': S2}])
    await seed.vlm_opinion(world, 'psrc', car, 'car')
    await seed.vlm_opinion(world, 'psrc', bus, 'bus')
    mapping = {
        'psrc': [
            {'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'},
            {'dataset_class': 'bus', 'action': 'skip'},
        ]
    }
    run = await run_job(world, world.request(['psrc'], mapping))
    assert run.status == 'completed', run.error
    assert set(fold(world, 'combined')) == {car}
    assert world.embedded('combined') == {car}
    assert run.report['items_skipped'] == 1


@pytest.mark.asyncio
async def test_the_result_carries_the_report_and_the_next_step(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING))
    assert run.status == 'completed', run.error
    assert run.result is not None
    assert run.result['next_steps'][0]['action'] == 'recluster'
    assert run.ctx.progress_calls[-1][0] == run.ctx.progress_calls[-1][1]  # done == total
