"""Tests for src.services.detection.geometry — shared bbox/crop math."""

from __future__ import annotations

import pytest

from src.services.detection.geometry import bbox_norm, box_area, crop_id, iou


class TestBoxArea:
    def test_area_and_inverted_sides_count_as_zero(self) -> None:
        assert box_area((0.1, 0.2, 0.5, 0.4)) == pytest.approx(0.08)
        assert box_area((0.5, 0.2, 0.1, 0.4)) == 0.0
        assert box_area((0.1, 0.4, 0.5, 0.2)) == 0.0


class TestBboxNorm:
    def test_basic(self) -> None:
        assert bbox_norm((10.0, 20.0, 30.0, 40.0), 100, 200) == pytest.approx([0.1, 0.1, 0.3, 0.2])

    def test_clamped_to_bounds(self) -> None:
        result = bbox_norm((-10.0, -5.0, 150.0, 250.0), 100, 200)
        assert result == pytest.approx([0.0, 0.0, 1.0, 1.0])

    def test_zero_size_image_does_not_divide_by_zero(self) -> None:
        result = bbox_norm((0.0, 0.0, 10.0, 10.0), 0, 0)
        assert result == pytest.approx([0.0, 0.0, 1.0, 1.0])


class TestCropId:
    def test_deterministic(self) -> None:
        a = crop_id('img1', [0.1, 0.2, 0.3, 0.4])
        b = crop_id('img1', [0.1, 0.2, 0.3, 0.4])
        assert a == b
        assert len(a) == 32

    def test_differs_by_image_id(self) -> None:
        bbox = [0.1, 0.2, 0.3, 0.4]
        assert crop_id('img1', bbox) != crop_id('img2', bbox)

    def test_differs_by_bbox(self) -> None:
        assert crop_id('img1', [0.1, 0.2, 0.3, 0.4]) != crop_id('img1', [0.1, 0.2, 0.3, 0.5])

    def test_matches_across_list_and_tuple_input(self) -> None:
        assert crop_id('img1', [0.1, 0.2, 0.3, 0.4]) == crop_id('img1', (0.1, 0.2, 0.3, 0.4))


class TestIou:
    def test_identical_boxes(self) -> None:
        box = (0.0, 0.0, 10.0, 10.0)
        assert iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        assert iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0

    def test_partial_overlap(self) -> None:
        a = (0.0, 0.0, 10.0, 10.0)
        b = (5.0, 5.0, 15.0, 15.0)
        # intersection = 5x5=25, union = 100+100-25=175
        assert iou(a, b) == pytest.approx(25.0 / 175.0)

    def test_degenerate_box_is_zero_area_not_error(self) -> None:
        assert iou((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 10.0, 10.0)) == 0.0

    def test_touching_edges_no_overlap(self) -> None:
        assert iou((0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)) == 0.0
