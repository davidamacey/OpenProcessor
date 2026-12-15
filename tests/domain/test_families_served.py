"""The one list of detector architectures the engine serves, and what the Python side does with it."""

from __future__ import annotations

import dataclasses

import pytest

from src.domain import model_families
from src.domain.model_families import FAMILIES, SERVED_ARCHITECTURES, FamilySpec


def test_the_served_list_is_the_nine_architectures_the_converters_write() -> None:
    assert SERVED_ARCHITECTURES == (
        'yolo26',
        'yolo11',
        'yolov8',
        'yolov8-p6',
        'yolov5u',
        'yolov5u-p6',
        'yolov5',
        'yolov5-p6',
        'yolov5-v5',
    )


@pytest.mark.parametrize('name', ['yolov3', 'yolov6', 'yolov9', 'yolov10', 'yolo12', 'rtdetr', ''])
def test_a_family_the_engine_has_no_template_for_is_not_served(name: str) -> None:
    assert name not in SERVED_ARCHITECTURES


def test_the_dead_family_fields_and_entries_are_gone() -> None:
    fields = {f.name for f in dataclasses.fields(FamilySpec)}
    assert 'pt_supported' not in fields
    assert 'head_kind' not in fields
    assert {spec.name for spec in FAMILIES}.isdisjoint({'yolov9', 'yolov10', 'yolo12'})


def test_the_probe_architectures_keep_their_order() -> None:
    assert model_families.PROBE_ARCHITECTURES == ('yolo11', 'yolo26', 'yolov5_objectness')
