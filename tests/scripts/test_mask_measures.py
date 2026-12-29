"""The measures of the mask proof (``scripts/validation/mask_measures.py``), the rule that picks its
objects (``mask_objects.py``) and the list they made (``tests/live/vision_mask_objects.json``), which
``tests/live/test_vision_masks.py`` holds the real model to on a card. Offline."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from scripts.validation.mask_measures import coco_runs, decode, farthest_point, overlap
from scripts.validation.mask_objects import COUNT, MIN_AREA_PX, pick
from tests.compose._helpers import REPO_ROOT


LIST = REPO_ROOT / 'tests/live/vision_mask_objects.json'


def _mask(height: int, width: int, *areas: tuple[slice, slice]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for rows, columns in areas:
        mask[rows, columns] = True
    return mask


def _pixel(mask: np.ndarray, point: tuple[float, float]) -> tuple[int, int]:
    """The row and column of a point given as fractions ``(x, y)``."""
    x, y = point
    return int(y * mask.shape[0]), int(x * mask.shape[1])


def test_the_point_is_on_the_object_where_its_middle_is_not() -> None:
    # two posts and a thin bar: the centre of mass lies in the gap between them
    mask = _mask(
        40,
        60,
        (slice(5, 36), slice(2, 7)),
        (slice(5, 36), slice(45, 58)),
        (slice(5, 7), slice(2, 58)),
    )
    row, column = _pixel(mask, farthest_point(mask))
    assert mask[row, column]
    assert 45 <= column < 58, 'the thicker post holds the point farthest from an edge'


def test_the_edge_of_the_picture_is_an_edge_of_the_object() -> None:
    # an object cut off by the top left corner: without that edge the corner pixel would be the farthest
    mask = _mask(30, 30, (slice(0, 11), slice(0, 11)))
    assert _pixel(mask, farthest_point(mask)) == (5, 5)


def test_the_point_is_the_middle_of_its_pixel_as_fractions_of_width_and_height() -> None:
    mask = _mask(10, 40, (slice(2, 7), slice(20, 25)))
    assert farthest_point(mask) == (22.5 / 40, 4.5 / 10)


def test_an_empty_mask_has_no_point() -> None:
    with pytest.raises(ValueError, match='empty'):
        farthest_point(_mask(4, 4))


def test_the_overlap_is_the_shared_part_of_the_union() -> None:
    a = _mask(4, 8, (slice(0, 4), slice(0, 4)))
    b = _mask(4, 8, (slice(0, 4), slice(2, 6)))
    assert overlap(a, b) == pytest.approx(8 / 24)
    assert overlap(a, a) == 1.0
    assert overlap(a, _mask(4, 8)) == 0.0
    assert overlap(_mask(4, 8), _mask(4, 8)) == 0.0, 'no object is no hit'


def test_masks_of_two_sizes_have_no_overlap_to_state() -> None:
    with pytest.raises(ValueError, match='size'):
        overlap(_mask(4, 8), _mask(8, 4))


def test_runs_are_read_by_columns_with_the_background_first() -> None:
    mask = _mask(2, 3, (slice(0, 1), slice(0, 2)), (slice(1, 2), slice(2, 3)))
    runs = coco_runs(mask)
    assert runs == [0, 1, 1, 1, 2, 1]
    np.testing.assert_array_equal(decode({'size': [2, 3], 'counts': runs}), mask)


def _annotation(number: int, image: int, category: int, **other: Any) -> dict[str, Any]:
    return {
        'id': number,
        'image_id': image,
        'category_id': category,
        'iscrowd': 0,
        'area': float(MIN_AREA_PX),
    } | other


def test_the_rule_takes_images_by_number_and_one_object_of_a_class_that_is_alone() -> None:
    images = [{'id': number} for number in range(COUNT + 6, 0, -1)]
    annotations = [
        _annotation(1, 1, 7, area=MIN_AREA_PX - 1.0),  # too small
        _annotation(2, 2, 7, iscrowd=1),  # a crowd
        _annotation(3, 3, 7),  # two of its class in the photo
        _annotation(4, 3, 7, area=4.0),
        _annotation(6, 4, 8),  # of two that fit, the lower number
        _annotation(5, 4, 9),
        *(_annotation(100 + n, n, 1) for n in range(5, COUNT + 7)),
    ]
    chosen = pick({'images': images, 'annotations': annotations})
    assert [(image['id'], found['id']) for image, found in chosen] == [
        (4, 5),
        *((n, 100 + n) for n in range(5, COUNT + 4)),
    ]


def test_the_rule_says_when_there_are_too_few() -> None:
    with pytest.raises(ValueError, match='only 1'):
        pick({'images': [{'id': 1}], 'annotations': [_annotation(1, 1, 1)]})


def test_the_list_holds_ten_objects_that_fit_the_rule_and_their_clicks() -> None:
    document = json.loads(LIST.read_text(encoding='utf-8'))
    objects = document['objects']
    assert len(objects) == COUNT
    numbers = [o['image_id'] for o in objects]
    assert numbers == sorted(set(numbers)), 'in image number order, one object a photo'
    assert document['annotations_licence']['name'] == 'CC BY 4.0'
    for entry in objects:
        assert entry['mask']['size'] == [entry['height_px'], entry['width_px']]
        assert sum(entry['mask']['counts']) == entry['height_px'] * entry['width_px']
        truth = decode(entry['mask'])
        assert entry['area_px'] >= MIN_AREA_PX, entry['image_id']
        # COCO's area is the polygon's; the raster of it differs by its border pixels
        assert truth.sum() == pytest.approx(entry['area_px'], rel=0.05), entry['image_id']
        assert truth[_pixel(truth, (entry['click']['x'], entry['click']['y']))], entry['image_id']
        assert (entry['click']['x'], entry['click']['y']) == pytest.approx(
            farthest_point(truth), abs=1e-6
        ), entry['image_id']
        assert all(entry['licence'].values()), entry['image_id']
        assert entry['photo_url'].startswith('http://images.cocodataset.org/val2017/')
