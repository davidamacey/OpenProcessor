"""What assisted culling suggests for one photo, and why. Pure.

A photo is suggested as a reject when it looks like a screenshot or a document (a member of a utility
meaning), is blurrier than the profile's ``blur_max``, or is a near-copy of the better photo of its
stack (``duplicate_of_top``); a clipped-exposure reason is added to a photo that is a reject for another
reason. The top of a stack of near-copies that is not a reject is suggested as a pick. Every reason is a
served sentence with the value measured and the limit it was compared with. Nothing is applied here: a
person applies, and a mark a person already set is never overwritten (``src/services/library/culling``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Iterable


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
_SUGGESTED_AS: Final = {
    UTILITY_LABEL: 'a screenshot or a document',
    BLUR_LABEL: 'blurry',
    COPY_LABEL: 'a near-copy of a better photo',
    BEST_LABEL: 'the best photo of a stack',
}
"""How the operations list words a reason a person accepted ("Rejected 12 photos suggested as blurry"). The exposure
reason is not here: it is only ever added to a photo that is a reject for another reason, which is the one named."""

type Role = Literal['top', 'copy'] | None
"""A photo's place in a stack of two or more photos in view; ``None``: in no stack."""
type Suggest = Literal['pick', 'reject', 'none']


@dataclass(frozen=True)
class Reason:
    label: str
    value: float | None = None
    threshold: float | None = None
    cause: str | None = None
    """Words for why the photo is blurry (``src/domain/blur_cause.py``), on the blur reason of a photo whose focus
    map says. They only explain: the photo is a reject for the whole-picture sharpness, never for the cause."""

    @property
    def sentence(self) -> str:
        """The reason in plain words, without the measured value or the limit."""
        base = _SENTENCES.get(self.label, self.label)
        return base if self.cause is None else f'{base}. {self.cause}'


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

    def with_blur_cause(self, cause: str) -> Verdict:
        """This verdict with ``cause`` on its blur reason (unchanged when it has none)."""
        return replace(
            self,
            reasons=[replace(r, cause=cause) if r.label == BLUR_LABEL else r for r in self.reasons],
        )


def suggested_as(labels: Iterable[str]) -> str | None:
    """The reasons of ``labels`` that are worded, in the order of :data:`_SUGGESTED_AS`, joined as "a or b"; ``None``
    when none is."""
    asked = set(labels)
    words = [w for label, w in _SUGGESTED_AS.items() if label in asked]
    if not words:
        return None
    return ', '.join(words[:-1]) + (' or ' if len(words) > 1 else '') + words[-1]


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
