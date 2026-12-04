"""The ground under a caption as the Python path measured it before ``op-print ground`` did (Pillow, libjpeg).

Tests only: ``src`` opens no photo. It stands in for the print program where a test is about what the caption
correction decides, and it is the reference ``tests/native/test_op_print_ground.py`` holds the program to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from src.domain.print_contrast import linear


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from src.clients.print_engine import GroundAsk

_LINEAR = tuple(linear(c) for c in range(256))
_RED, _GREEN, _BLUE = 0.2126, 0.7152, 0.0722


def cells(file: Path, ask: GroundAsk) -> list[float]:
    """The relative luminance of each cell of the part ``ask`` names of the crop file ``file``."""
    with Image.open(file) as image:
        width, height = image.size
        left = round(ask.left * width)
        top = round(ask.top * height)
        region = (
            left,
            top,
            max(round(ask.right * width), left + 1),
            max(round(ask.bottom * height), top + 1),
        )
        small = image.convert('RGB').crop(region).resize((ask.cols, ask.rows), Image.Resampling.BOX)
        raw = small.tobytes()
    return [
        _RED * _LINEAR[raw[i]] + _GREEN * _LINEAR[raw[i + 1]] + _BLUE * _LINEAR[raw[i + 2]]
        for i in range(0, len(raw), 3)
    ]


def ground_of(folder: Path) -> Callable[[Sequence[GroundAsk]], list[list[float]]]:
    """A ``Ground`` (``caption_contrast.apply``'s second argument) that reads the crop files in ``folder``."""
    return lambda asks: [cells(folder / ask.file, ask) for ask in asks]
