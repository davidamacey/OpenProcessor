"""The facts a compare pane prints under a photo, as served sentences (plan 17 section 5). Pure.

Each fact is the measured value of one signal in words; a signal nobody measured is left out, never guessed. The
frontend prints the label, value and text it is served and computes nothing from them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


SHARPNESS: Final = 'Sharpness'
FACE_SHARPNESS: Final = 'Face sharpness'
CLIPPED: Final = 'Clipped pixels'


@dataclass(frozen=True)
class Fact:
    label: str
    value: str
    text: str


def _fact(label: str, value: str, sentence: str) -> Fact:
    return Fact(label, value, f'{sentence}: {value}')


def compare_facts(
    sharpness: float | None, exposure: float | None, face_sharpness: float | None
) -> list[Fact]:
    """The facts of one photo in a fixed order: its sharpness, its sharpest face's sharpness (``None`` while no face
    is shown), and the share of its pixels that are pure black or pure white."""
    facts: list[Fact] = []
    if sharpness is not None:
        facts.append(_fact(SHARPNESS, f'{sharpness:.0f}', 'Sharpness of the whole photo'))
    if face_sharpness is not None:
        facts.append(
            _fact(FACE_SHARPNESS, f'{face_sharpness:.0f}', 'Sharpness of its sharpest face')
        )
    if exposure is not None:
        facts.append(
            _fact(CLIPPED, f'{exposure * 100:.0f}%', 'Share of pixels that are pure black or white')
        )
    return facts
