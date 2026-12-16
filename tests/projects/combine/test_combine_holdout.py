"""Frozen test splits across a combine on the record (owner decision D6, card decision D11); needs
PostgreSQL 18. The job runs through ``run_job``; the checks are on the target's folded ``holdout``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import sql

from src.services.curation.holdout import compute_holdout_sha, select_test_holdout
from src.services.projects.combine import service

from .record_job import fold
from .world import run_job


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

    from .world import RecordWorld

pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.5, 0.5]
MAPPING = {
    'cars-a': [{'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'}],
    'cars-b': [{'dataset_class': 'car', 'action': 'map', 'new_class_name': 'car'}],
}
SHARED = 900
HOLDOUT = 6  # the column of ``record_job.PARITY``


async def build(world: RecordWorld) -> dict[str, str]:
    """The crop id of each seeded item. A: a train photo, a photo a person froze, a photo an import
    filed under the ``test`` split, and a photo B also has (not frozen in A). B: its copy of the
    shared photo is frozen, plus a train photo."""
    await world.project('cars-a', ['car'])
    await world.project('cars-b', ['car'])
    person = {'cls': 'car', 'bbox': BOX}
    crops: dict[str, str] = {}
    _, (crops['a_train'],) = await world.add_image('cars-a', items=[person])
    _, (crops['a_frozen'],) = await world.add_image('cars-a', items=[{**person, 'holdout': True}])
    _, (crops['a_shared'],) = await world.add_image('cars-a', seed=SHARED, items=[person])
    _, (crops['b_shared'],) = await world.add_image(
        'cars-b', seed=SHARED, items=[{**person, 'holdout': True}]
    )
    _, (crops['b_train'],) = await world.add_image('cars-b', items=[person])
    known = set(world.items('cars-a'))
    await world.import_dataset('cars-a', {'test': {'t1': ['0 0.5 0.5 0.2 0.2']}}, ['car'])
    (crops['a_test'],) = set(world.items('cars-a')) - known
    return crops


def _held_out(world: RecordWorld, slug: str) -> set[str]:
    return {crop for crop, row in fold(world, slug).items() if row[HOLDOUT]}


async def _freezes(target: ProjectRecord) -> list[Any]:
    from src.db.session import async_session_factory, project_tx
    from tests.records._holdout_rows import list_holdout_freezes

    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        return await list_holdout_freezes(session, target.id)


def _snapshot(key: str) -> dict:
    from src.clients.storage.roots import build_rooted_store
    from src.config.storage import storage_root_paths

    with build_rooted_store(storage_root_paths()).open_read(key) as handle:
        return json.load(handle)


@pytest.mark.asyncio
async def test_preserve_union_keeps_anything_test_in_any_source(record_world: RecordWorld) -> None:
    world = record_world
    crops = await build(world)
    run = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    assert run.status == 'completed', run.error
    # a_test: the test split of an import; a_frozen: frozen in A; a_shared: B froze its copy
    expect = {crops['a_test'], crops['a_frozen'], crops['a_shared']}
    assert crops['a_shared'] == crops['b_shared']  # one photo, one crop id
    assert _held_out(world, 'combined') == expect
    # nothing a source held out lands in the target's train set
    assert set(fold(world, 'combined')) == {*expect, crops['a_train'], crops['b_train']}

    [freeze] = await _freezes(run.target)
    assert freeze.item_count == len(expect)
    assert freeze.source.startswith('combine:')
    record = _snapshot(freeze.snapshot_storage_key)
    assert {c.replace('-', '') for c in record['crop_ids']} == expect
    assert record['test_holdout_sha'] == compute_holdout_sha(record['crop_ids'])
    assert run.report['holdout_items'] == len(expect)
    assert run.report['per_class_counts'] == {'car': len(expect)}


@pytest.mark.asyncio
async def test_the_non_priority_copy_decides_when_the_priority_copy_was_train(
    record_world: RecordWorld,
) -> None:
    world = record_world
    crops = await build(world)
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    assert crops['a_shared'] in _held_out(world, 'combined')  # A is first, its copy was train
    # Reverse the priority: B first, its (frozen) copy is the one that is copied.
    swapped = {'cars-b': MAPPING['cars-b'], 'cars-a': MAPPING['cars-a']}
    await run_job(world, world.request(['cars-b', 'cars-a'], swapped, target='flipped'))
    assert _held_out(world, 'flipped') == {crops['b_shared'], crops['a_test'], crops['a_frozen']}


@pytest.mark.asyncio
async def test_recompute_warns_and_picks_a_fresh_deterministic_split(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await build(world)
    request = world.request(['cars-a', 'cars-b'], MAPPING, holdout='recompute')
    preview, _ = await service.preview(request)
    assert 'holdout_recompute_contamination' in [w.code for w in preview.warnings]
    run = await run_job(world, request)
    assert run.status == 'completed', run.error
    ids = world.registry_ids('combined')
    validated: dict[int, list[str]] = {}
    for crop, row in fold(world, 'combined').items():
        if row[3]:  # class_validated: a person's label counts, whoever the source was (B2)
            validated.setdefault(ids[row[0]], []).append(crop)
    chosen, _ = select_test_holdout(validated)
    assert {c.replace('-', '') for c in chosen} == _held_out(world, 'combined')
    assert run.report['holdout_items'] == len(chosen)


@pytest.mark.asyncio
async def test_none_clears_every_holdout_flag(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    run = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING, holdout='none'))
    assert run.status == 'completed', run.error
    assert not _held_out(world, 'combined')
    freezes = sql(
        world.pg, 'SELECT count(*) FROM holdout_freezes WHERE project_id = %s', run.target.id
    )
    assert freezes[0][0] == 0
