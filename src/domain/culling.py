"""What assisted culling suggests for one photo, and why. Pure.

A photo is suggested as a reject when it looks like a screenshot or a document (a member of a utility
meaning), is blurrier than the profile's ``blur_max``, or is a near-copy of the better photo of its
stack (``duplicate_of_top``); a clipped-exposure reason is added to a photo that is a reject for another
reason. The top of a stack of near-copies that is not a reject is suggested as a pick. Every reason is a
served sentence with the value measured and the limit it was compared with. Nothing is applied here: a
person applies, and a mark a person already set is never overwritten (``src/services/library/culling``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal


UTILITY_LABEL: Final = 'Looks like a screenshot or a document'
BLUR_LABEL: Final = 'Blurry'
EXPOSURE_LABEL: Final = 'Many clipped dark or bright pixels'
COPY_LABEL: Final = 'A near-copy of the best photo of its stack'
BEST_LABEL: Final = 'The best photo of its stack of near-copies'
_SENTENCES: Final = {
    BLUR_LABEL: 'Blurry: it is less sharp than your culling limit allows',
    EXPOSURE_LABEL: 'Parts of it are pure black or pure white',
}
"""The plain sentence of the reasons that carry a measured value; the others are already a sentence."""

type Role = Literal['top', 'copy'] | None
"""A photo's place in a stack of two or more photos in view; ``None``: in no stack."""
type Suggest = Literal['pick', 'reject', 'none']


@dataclass(frozen=True)
class Reason:
    label: str
    value: float | None = None
    threshold: float | None = None

    @property
    def sentence(self) -> str:
        """The reason in plain words, without the measured value or the limit."""
        return _SENTENCES.get(self.label, self.label)


@dataclass(frozen=True)
class Thresholds:
    blur_max: float
    exposure_max: float
    duplicate_of_top: bool


@dataclass(frozen=True)
class Facts:
    """What the suggestion reads of one photo; ``None`` is a signal nobody measured."""

    utility: bool = False
    sharpness: float | None = None
    exposure: float | None = None
    role: Role = None


@dataclass(frozen=True)
class Verdict:
    suggest: Suggest
    reasons: list[Reason] = field(default_factory=list)

    @property
    def utility(self) -> bool:
        """Found by the utility pass, the first of the list."""
        return any(r.label == UTILITY_LABEL for r in self.reasons)

    @property
    def earlier(self) -> bool:
        """Found by the utility or the blur pass, which come before the stacks in the list."""
        return any(r.label in (UTILITY_LABEL, BLUR_LABEL) for r in self.reasons)


def judge(facts: Facts, limits: Thresholds) -> Verdict:
    """The suggestion for one photo."""
    reasons: list[Reason] = []
    if facts.utility:
        reasons.append(Reason(UTILITY_LABEL))
    if limits.blur_max > 0 and facts.sharpness is not None and facts.sharpness < limits.blur_max:
        reasons.append(Reason(BLUR_LABEL, facts.sharpness, limits.blur_max))
    if limits.duplicate_of_top and facts.role == 'copy':
        reasons.append(Reason(COPY_LABEL))
    if reasons:
        if facts.exposure is not None and facts.exposure > limits.exposure_max:
            reasons.append(Reason(EXPOSURE_LABEL, facts.exposure, limits.exposure_max))
        return Verdict('reject', reasons)
    if facts.role == 'top':
        return Verdict('pick', [Reason(BEST_LABEL)])
    return Verdict('none')
