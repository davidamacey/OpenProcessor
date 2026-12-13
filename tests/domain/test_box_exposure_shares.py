"""A box's dark and bright shares come from its ``box_exposure`` row, and a row that counts no pixel gives none."""

from __future__ import annotations

import numpy as np
import pytest

from src.domain.quality_signals import exposure_shares
from src.services.curation.ingest_gpu_decode import GpuDecodeFrame
from src.services.curation.item_doc import DetectedItem


def test_the_shares_are_counts_over_pixels() -> None:
    assert exposure_shares(200, 50, 20) == (0.25, 0.1)


@pytest.mark.parametrize('pixels', [0, -1])
def test_a_row_with_no_pixels_has_no_shares(pixels: int) -> None:
    assert exposure_shares(pixels, 0, 0) is None


def test_the_frame_reads_each_item_by_its_row_after_the_frame_row() -> None:
    first = DetectedItem(bbox_pixel=(0.0, 0.0, 1.0, 1.0), score=0.9, class_name='car')
    second = DetectedItem(bbox_pixel=(0.0, 0.0, 1.0, 1.0), score=0.8, class_name='car')
    frame = GpuDecodeFrame(
        width=10,
        height=10,
        whole_embedding=None,
        crop_embeddings=None,
        blur_sums=np.zeros((3, 3), np.int64),
        exposure_sums=np.array([[100, 90, 9], [10, 5, 0], [0, 0, 0]], np.int64),
        det_of={id(first): 0, id(second): 1},
    )
    assert frame.box_exposure(first) == (0.5, 0.0)
    assert frame.box_exposure(second) is None
