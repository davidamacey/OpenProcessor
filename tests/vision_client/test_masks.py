"""The mask helpers against pycocotools itself, on the vectors the engine's run writer is held to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from openprocessor_vision import pb
from openprocessor_vision.masks import mask_to_array, mask_to_coco
from pycocotools import mask as coco_mask


ROOT = Path(__file__).resolve().parents[2]
VECTORS = json.loads((ROOT / 'tests' / 'fixtures' / 'vision' / 'mask_runs.json').read_text())


def _wire(case: dict[str, Any]) -> pb.MaskRuns:
    return pb.MaskRuns(height_px=case['height'], width_px=case['width'], runs=case['counts'])


def _by_pycocotools(mask: pb.MaskRuns) -> np.ndarray:
    rle = mask_to_coco(mask)
    encoded = coco_mask.frPyObjects(rle, *rle['size'])
    return coco_mask.decode(encoded).astype(bool)


@pytest.mark.parametrize('case', VECTORS['cases'], ids=lambda case: case['name'])
def test_a_mask_reads_as_pycocotools_reads_it(case: dict[str, Any]) -> None:
    mask = _wire(case)
    array = mask_to_array(mask)
    assert array.shape == (case['height'], case['width'])
    assert array.dtype == bool
    np.testing.assert_array_equal(array, _by_pycocotools(mask))


def test_the_columns_come_first() -> None:
    # 2 rows by 3 columns: one pixel of background, then two set, down the columns
    mask = pb.MaskRuns(height_px=2, width_px=3, runs=[1, 2, 3])
    assert mask_to_array(mask).tolist() == [[False, True, False], [True, False, False]]


@pytest.mark.parametrize(
    ('height', 'width', 'runs'),
    [(2, 3, [1, 2]), (2, 3, [1, 2, 4]), (0, 3, []), (-2, -3, [6])],
    ids=['short', 'long', 'no-rows', 'negative'],
)
def test_runs_that_are_no_mask_are_refused(height: int, width: int, runs: list[int]) -> None:
    with pytest.raises(ValueError, match='no mask'):
        mask_to_array(pb.MaskRuns(height_px=height, width_px=width, runs=runs))
