"""The plate text reader's source (``export/plate_reader_source.py``): the pins and the config check (the download is ``source_fetch.py``)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

exp = importlib.import_module('plate_reader_source')


def _model_config(**over: Any) -> dict[str, Any]:
    return {**exp.EXPECTED_CONFIG, 'region_names': ['Unknown'], **over}


def test_a_config_equal_to_the_plan_constants_is_accepted() -> None:
    assert exp.check_config(_model_config()) is None


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('img_width', 96),
        ('alphabet', 'ABC_'),
        ('pad_char', '-'),
        ('max_plate_slots', 8),
        ('image_color_mode', 'grayscale'),
        ('keep_aspect_ratio', True),
        ('interpolation', 'cubic'),
    ],
)
def test_a_config_that_differs_from_the_plan_constants_is_refused(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=key):
        exp.check_config(_model_config(**{key: value}))


def test_a_missing_key_is_refused() -> None:
    config = _model_config()
    del config['pad_char']
    with pytest.raises(ValueError, match='pad_char'):
        exp.check_config(config)
