"""The facts a compare pane prints under a photo, as served sentences (plan 17 section 5). Pure.

Each fact is the measured value of one signal in words; a signal nobody measured is left out, never guessed. The
frontend prints the label, value and text it is served and computes nothing from them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.domain.blur_cause import Cause


SHARPNESS: Final = 'Sharpness'
FACE_SHARPNESS: Final = 'Face sharpness'
CLIPPED: Final = 'Clipped pixels'
SMILES: Final = 'Smiles'
WHY_SOFT: Final = 'Why it is soft'
CAUSE_VALUES: Final = {'faces_soft': 'Faces', 'subject_soft': 'Subject', 'all_soft': 'Everywhere'}
"""The short value printed for each blur cause code; the sentence is the fact's text. There is no eyes fact: the
eyes rows missed their bars (plan 17 section 3.3), so closed eyes are served nowhere but the best-pick tier."""


@dataclass(frozen=True)
class Fact:
    label: str
    value: str
    text: str


def _fact(label: str, value: str, sentence: str) -> Fact:
    return Fact(label, value, f'{sentence}: {value}')


def quality_facts(smiles: tuple[int, int] | None, cause: Cause | None) -> list[Fact]:
    """The facts of the expressions and the focus grid: why the photo is soft, then how many of its judged main faces
    smile. ``smiles`` is ``(smiling, judged)``; no fact for a photo with no judged face or no cause."""
    facts: list[Fact] = []
    if cause is not None:
        facts.append(Fact(WHY_SOFT, CAUSE_VALUES[cause.code], cause.sentence))
    if smiles is not None and smiles[1] > 0:
        value = f'{smiles[0]} of {smiles[1]}'
        facts.append(_fact(SMILES, value, 'Smiling faces'))
    return facts


def compare_facts(
    sharpness: float | None,
    exposure: float | None,
    face_sharpness: float | None,
    smiles: tuple[int, int] | None = None,
    cause: Cause | None = None,
) -> list[Fact]:
    """The facts of one photo in a fixed order: its sharpness, why it is soft, its sharpest face's sharpness
    (``None`` while no face is shown), how many faces smile, and the share of its pixels that are pure black or
    white."""
    facts: list[Fact] = []
    if sharpness is not None:
        facts.append(_fact(SHARPNESS, f'{sharpness:.0f}', 'Sharpness of the whole photo'))
    extra = {f.label: f for f in quality_facts(smiles, cause)}
    if WHY_SOFT in extra:
        facts.append(extra[WHY_SOFT])
    if face_sharpness is not None:
        facts.append(
            _fact(FACE_SHARPNESS, f'{face_sharpness:.0f}', 'Sharpness of its sharpest face')
        )
    if SMILES in extra:
        facts.append(extra[SMILES])
    if exposure is not None:
        facts.append(
            _fact(CLIPPED, f'{exposure * 100:.0f}%', 'Share of pixels that are pure black or white')
        )
    return facts
