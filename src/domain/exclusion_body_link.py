"""The body link of a person rule (``20_p2b_curate.md`` section 2.4, lane L-B5): the pure rules.

An excluded person seen from behind, in the same event and clothes as a photo where their face is
known, is a candidate for review. The anchors are the person-class boxes that hold one of the person's
own faces; a target is a person-class box of the same event with no face in it whose crop vector is at
least :func:`body_cut_for` close to an anchor's. The cut is valid for one crop encoder (vectors of
another model are not comparable), so a model with no entry is refused by name, never given a borrowed
number. Add an entry from the printout of ``scripts/bench/library_fit_body_cut.py``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

PERSON_CLASS: Final = 'person'
"""The class name of a body box, lower case: the project's name for the class, else the detector's."""
ANCHORS_PER_EVENT: Final = 5
"""The best-detected anchors of one event a sweep searches from."""
MAX_ANCHORS: Final = 2_000
"""Anchor boxes read for one rule in one sweep."""
TARGETS_PER_ANCHOR: Final = 100
"""Nearest same-event boxes read for one anchor."""


class NoBodyCutError(LookupError):
    """No fitted cut for this crop encoder."""

    def __init__(self, crop_model: str) -> None:
        super().__init__(
            f'no fitted body-link cut for crop model {crop_model!r}: fit it with '
            'library_fit_body_cut.py and add the entry to BODY_CUTS'
        )
        self.crop_model = crop_model


# One line per crop model, from the printout of
#   .venv/bin/python -I scripts/bench/library_fit_body_cut.py --project <slug>
# Key: the item (crop) space's ``model_key``. Empty until a fit has been run on the live stack: the
# body link refuses by name until then.
BODY_CUTS: Final[tuple[tuple[str, float], ...]] = ()


def body_cut_for(crop_model: str) -> float:
    """The cosine at or above which two same-event body crops are one person, for ``crop_model``.

    Raises:
        NoBodyCutError: the model has no entry in :data:`BODY_CUTS`."""
    found = dict(BODY_CUTS).get(crop_model)
    if found is None:
        raise NoBodyCutError(crop_model)
    return found


@dataclass(frozen=True)
class Anchor:
    """A person-class box that holds one face of the excluded person, in one event."""

    event_key: int
    item_key: int
    photo_key: int


def anchors_by_event(rows: Iterable[tuple[int, int, int]]) -> dict[int, list[Anchor]]:
    """``(event_key, item_key, photo_key)`` rows grouped by event, each event's anchors in item order."""
    out: dict[int, list[Anchor]] = defaultdict(list)
    for event, item, photo in sorted(rows):
        out[event].append(Anchor(event, item, photo))
    return dict(out)


def linked_photos(
    scores: Mapping[int, float], photo_of: Mapping[int, int], cut: float
) -> list[tuple[int, float]]:
    """``(photo_key, score)`` for each photo that has a body box (``scores``: item key to its best
    cosine to an anchor of its own event) at or above ``cut``, the best box of the photo, in photo
    order. A box with no photo in ``photo_of`` is gone and left out."""
    best: dict[int, float] = {}
    for item, score in scores.items():
        photo = photo_of.get(item)
        if photo is not None and score >= cut:
            best[photo] = max(best.get(photo, score), score)
    return sorted(best.items())
