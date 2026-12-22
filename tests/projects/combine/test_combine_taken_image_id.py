"""A combine whose source photo has an image id the target already holds for other bytes (needs
PostgreSQL 18; pending the wave run).

Source ``cars-b``'s photo is given ``cars-a``'s image id, as an in-place edit leaves it: the id
stays, the bytes differ. The target takes ``cars-a`` first, so the id is taken when ``cars-b``'s page
arrives, and that photo gets the SHA-256 id (``changed_file_same_photo_plan.md`` section 4, item 6).
"""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import sql

from src.services.near_duplicates.content_key import content_image_id

from .record_job import fold
from .scenario import S1, S2
from .world import run_job


if TYPE_CHECKING:
    from .world import RecordWorld

pytestmark = pytest.mark.db

SLUGS = ['cars-a', 'cars-b']
MAPPING = {
    slug: [{'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'}] for slug in SLUGS
}


def _bare(value: object) -> str:
    return str(value).replace('-', '')


async def _taken(world: RecordWorld) -> tuple[str, str, str]:
    """``cars-b``'s photo takes ``cars-a``'s id. Returns that id, the SHA-256 id the target should
    give ``cars-b``'s photo, and ``cars-b``'s crop id (derived from the id it had before)."""
    await world.project('cars-a', ['car'])
    await world.project('cars-b', ['car'])
    a_image, _ = await world.add_image('cars-a', items=[{'cls': 'car', 'bbox': S1}])
    _, (b_crop,) = await world.add_image('cars-b', items=[{'cls': 'car', 'bbox': S2}])
    b_id = world.records['cars-b'].id
    sql(world.pg, 'UPDATE photos SET image_id = %s::uuid WHERE project_id = %s', a_image, b_id)
    (row,) = sql(world.pg, 'SELECT content_sha256 FROM photos WHERE project_id = %s', b_id)
    return a_image, content_image_id(bytes(row[0]).hex()), b_crop


def _target_image_ids(world: RecordWorld) -> set[str]:
    rows = sql(
        world.pg, 'SELECT image_id FROM photos WHERE project_id = %s', world.records['combined'].id
    )
    return {_bare(r[0]) for r in rows}


def _origins(world: RecordWorld) -> set[tuple[str, str]]:
    rows = sql(
        world.pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE project_id = %s '
        "AND kind = 'combine'",
        world.records['combined'].id,
    )
    return {(r[0], _bare(r[1])) for r in rows}


@pytest.mark.asyncio
async def test_a_photo_whose_image_id_is_taken_gets_the_sha256_id(
    record_world: RecordWorld,
) -> None:
    world = record_world
    a_image, content_id, b_crop = await _taken(world)
    run = await run_job(world, world.request(SLUGS, MAPPING))
    assert run.status == 'completed', run.error
    assert run.report['images_copied'] == 2
    assert run.report.get('images_failed', 0) == 0
    assert _target_image_ids(world) == {a_image, content_id}
    # the source's id is kept as the origin of the photo that was given a new one
    assert _origins(world) == {('cars-a', a_image), ('cars-b', a_image)}
    crops = set(fold(world, 'combined'))
    new_crop = sha256(f'{content_id}|{b_crop}'.encode()).hexdigest()[:32]
    assert new_crop in crops
    assert b_crop not in crops
    assert len(crops) == 2


@pytest.mark.asyncio
async def test_a_replayed_page_of_that_photo_writes_nothing_twice(
    record_world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = record_world
    a_image, content_id, _ = await _taken(world)
    monkeypatch.setenv('OP_COMBINE_PAGE_SIZE', '1')
    request = world.request(SLUGS, MAPPING)
    # the worker dies after cars-b's page committed and before its checkpoint was written. A page of photos has
    # two checkpoints (what it is about to place, then that it is written) and with a page of one photo each
    # source also ends on an empty page of one, so cars-a's are 1 to 3 and cars-b's photo is 4 and 5
    run = await run_job(world, request, kill_at=5)
    assert run.status == 'failed'
    before = fold(world, 'combined')
    assert len(before) == 2
    resumed = await run_job(world, request, resume=run)
    assert resumed.status == 'completed', resumed.error
    assert fold(world, 'combined') == before
    assert _target_image_ids(world) == {a_image, content_id}
    assert _origins(world) == {('cars-a', a_image), ('cars-b', a_image)}
    photos = sql(
        world.pg, 'SELECT count(*) FROM photos WHERE project_id = %s', world.records['combined'].id
    )
    assert photos[0][0] == 2
    assert resumed.report.get('images_failed', 0) == 0
