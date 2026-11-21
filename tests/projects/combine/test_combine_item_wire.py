"""A combined item's provenance reaches the wire: ``origin_*`` says where the copy came from and
``combine_*`` carries the conflict a human must decide."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _embedding_registry_fake import DEFAULT_STATE_FIELDS
from fixtures.job_rows import sql

from src.db.repos.item_records import load_item_records
from src.db.session import async_session_factory, project_tx
from src.routers.curation._item_models import ItemDoc
from src.services.curation.wire import ITEM_WIRE_KEYS, serialize_item, serialize_record

from .scenario import MAPPING, SOURCES, build
from .world import run_job


if TYPE_CHECKING:
    from typing import Any

    from .world import RecordWorld


COMBINE_KEYS = {
    'origin_project',
    'origin_item_id',
    'origin_image_id',
    'origin_split',
    'combine_conflict',
    'combine_conflict_origins',
    'combine_merged_origins',
}


def test_the_keys_are_on_the_wire_contract_and_the_model() -> None:
    assert COMBINE_KEYS <= ITEM_WIRE_KEYS
    assert set(ItemDoc.model_fields) >= COMBINE_KEYS


def test_an_item_that_never_went_through_a_combine_serves_neutral_values() -> None:
    wire = serialize_item({'crop_id': 'c1'}, state_fields=DEFAULT_STATE_FIELDS)
    assert {k: wire[k] for k in COMBINE_KEYS} == {
        'origin_project': None,
        'origin_item_id': None,
        'origin_image_id': None,
        'origin_split': None,
        'combine_conflict': False,
        'combine_conflict_origins': [],
        'combine_merged_origins': [],
    }


async def _target_wire(world: RecordWorld, slug: str) -> dict[str, dict[str, Any]]:
    """The wire of every item of the project, by crop id, read through the record."""
    project = world.records[slug].id
    assert project is not None
    keys = [
        r[0] for r in sql(world.pg, 'SELECT item_key FROM items WHERE project_id = %s', project)
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        records = await load_item_records(session, keys)
    return {r.crop_id.hex: serialize_record(r, api_prefix='/p') for r in records}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_combined_item_serves_its_origin_and_conflict_from_the_record(
    record_world: RecordWorld,
) -> None:
    world = record_world
    sc = await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING))
    assert run.status == 'completed', run.error
    wire = await _target_wire(world, 'combined')
    splits = {
        str(r[0]).replace('-', ''): r[1]
        for r in sql(
            world.pg,
            'SELECT origin_image_id, dataset_split FROM photo_provenance WHERE project_id = %s '
            "AND kind = 'combine'",
            world.records['combined'].id,
        )
    }
    crops = sc.crops

    # a person's label in A: A, its photo, its split
    own = wire[crops['a1_car']]
    assert (own['origin_project'], own['origin_item_id']) == ('cars-a', crops['a1_car'])
    assert (own['origin_image_id'], own['origin_split']) == (sc.a1, splits[sc.a1])
    assert (own['combine_conflict_origins'], own['combine_merged_origins']) == ([], [])
    assert wire[crops['b1_sedan']]['origin_project'] == 'cars-b'
    assert wire[crops['b1_sedan']]['origin_image_id'] == sc.b1
    # a machine-only item names its photo's first source
    assert wire[crops['a2_truck']]['origin_project'] == 'cars-a'
    assert wire[crops['a2_truck']]['origin_image_id'] == sc.a2

    # the duplicate merged: B's person label was carried onto A's item, so the item says B and
    # records the merge; it is not flagged
    merged = wire[crops['b_s1']]
    assert (merged['origin_project'], merged['origin_image_id']) == ('cars-b', sc.b_shared)
    assert merged['combine_merged_origins'] == [f'cars-b:{crops["b_s1"]}']
    assert (merged['combine_conflict'], merged['combine_conflict_origins']) == (False, [])

    # the conflict: both sources are named, the priority label stays, the item is flagged
    conflict = wire[crops['a_s2']]
    assert conflict['combine_conflict'] is True
    assert conflict['combine_conflict_origins'] == [
        f'cars-a:{crops["a_s2"]}',
        f'cars-b:{crops["b_s2"]}',
    ]
    assert conflict['combine_merged_origins'] == []
    assert (conflict['origin_project'], conflict['origin_image_id']) == ('cars-a', sc.a_shared)
