"""A combine copies an item of a later detector under an id that still holds its detector, so the
two detectors' items of one box stay two objects in the target; a main detector's item keeps
today's id (``INTERFACE.md`` section 8, "Object ids")."""

from __future__ import annotations

from typing import Any

import pytest

from src.config.region_fields import get_region_fields
from src.domain.detector_ids import detector_id
from src.services.detection.geometry import crop_id
from src.services.projects.combine.regions import attach_regions

from .test_combine_execute import MAPPING, S1
from .world import World, run_job


LATER = detector_id('car-det', '2')


def _origin(name: str, version: str) -> dict[str, Any]:
    return {'box_detector': name, 'box_detector_version': version}


def _add_later_item(world: World, slug: str, main_id: str) -> str:
    """A second item on the box of ``main_id``, the one a later detector gives: its id holds the
    detector."""
    main = world.items(slug)[main_id]
    later_id = crop_id(main['image_id'], main['bbox_norm'], detector=LATER)
    world.items(slug)[later_id] = {**main, 'crop_id': later_id, **_origin('car-det', '2')}
    return later_id


@pytest.mark.asyncio
async def test_two_detectors_items_of_one_box_copy_to_two_ids_and_a_main_item_as_before(
    world: World,
) -> None:
    world.project('cars-a', ['car', 'truck'])
    world.project('cars-b', ['sedan', 'lorry'])
    _, (main_id,) = world.add_image(
        'cars-a', items=[{'cls': 'car', 'bbox': S1, **_origin('main-det', '1')}]
    )
    _add_later_item(world, 'cars-a', main_id)
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    copied = world.items('combined')
    (image_id,) = {d['image_id'] for d in copied.values()}
    assert sorted(copied) == sorted([crop_id(image_id, S1), crop_id(image_id, S1, detector=LATER)])
    assert {cid: d['crop_id'] for cid, d in copied.items()} == {cid: cid for cid in copied}


@pytest.mark.asyncio
async def test_a_main_item_without_an_origin_copies_under_the_plain_id(world: World) -> None:
    world.project('cars-a', ['car', 'truck'])
    world.project('cars-b', ['sedan', 'lorry'])
    world.add_image('cars-a', items=[{'cls': 'car', 'bbox': S1}])
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    (doc,) = world.items('combined').values()
    assert doc['crop_id'] == crop_id(doc['image_id'], S1)


def test_a_region_item_of_a_later_detector_becomes_a_standalone_item_with_its_own_id() -> None:
    F = get_region_fields()
    item = {
        'crop_id': crop_id('src', S1, detector=LATER),
        'image_id': 'src',
        'bbox_norm': S1,
        **_origin('car-det', '2'),
    }
    plain = {'crop_id': crop_id('src', S1), 'image_id': 'src', 'bbox_norm': S1}
    _, _, docs = attach_regions(
        [],
        [item, plain],
        image_id='tgt',
        image_path='/p.jpg',
        fields=F,
        job_id='j',
        origin_project='a',
        containment=0.9,
        iou_min=0.5,
        now='2026-01-01T00:00:00Z',
    )
    assert [d['crop_id'] for d in docs] == [
        crop_id('tgt', S1, detector=LATER),
        crop_id('tgt', S1),
    ]
