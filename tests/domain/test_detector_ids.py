"""The served detector id: composed and parsed in one place."""

from __future__ import annotations

import pytest

from src.domain.detector_ids import detector_id, parse_detector_id


@pytest.mark.parametrize(
    ('name', 'version'),
    [('yolo11_small_trt', 'v2'), ('face_scrfd', '2026-01-05'), ('yolo11_small_trt', None)],
)
def test_round_trip(name: str, version: str | None) -> None:
    assert parse_detector_id(detector_id(name, version)) == (name, version)


def test_a_version_is_split_at_the_last_at_sign() -> None:
    assert parse_detector_id('a@b@c') == ('a@b', 'c')


def test_no_version_gives_the_bare_name() -> None:
    assert detector_id('yolo11_small_trt', None) == 'yolo11_small_trt'
    assert detector_id('yolo11_small_trt', '') == 'yolo11_small_trt'


@pytest.mark.parametrize('text', ['yolo11', '', '@v1', 'name@'])
def test_a_text_without_a_usable_split_parses_to_itself(text: str) -> None:
    assert parse_detector_id(text) == (text, None)
