"""The identity text reader's source (``export/identity_text_source.py``): the config check and the pinned download."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

exp = importlib.import_module('identity_text_source')


def _model_config(**over: Any) -> dict[str, Any]:
    return {**exp.EXPECTED_CONFIG, 'region_names': ['Unknown'], **over}


def test_a_config_equal_to_the_plan_constants_is_accepted() -> None:
    exp.check_config(_model_config())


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


def test_the_download_refuses_a_file_that_is_not_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Fake:
        def __enter__(self) -> Fake:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, _size: int) -> list[bytes]:
            return [b'not the model']

    monkeypatch.setattr(exp.requests, 'get', lambda *_a, **_k: Fake())
    with pytest.raises(ValueError, match='pinned'):
        exp.download(tmp_path)
    assert list(tmp_path.iterdir()) == [], 'a refused file is not kept'
