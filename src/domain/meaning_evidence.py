"""When an event's meaning may name it: a title from a theme or event kind is used only on evidence.

An event matches a meaning of mode ``group`` when the mean vector of its photos is close enough to the
meaning's phrases and a share of its photos match alone (``src/services/library/meanings/group.py``). That
test is for finding events by a meaning, not for putting its name in a title: a title says more than a
filter, and a wrong one ("camp" on a scenic drive) is read as a mistake. A claim names the event only when
enough of the photos support it (``min_share`` of them match alone), the match score is above a floor
(``min_score``: the encoder's phrase floor, so a threshold fitted below it never names an event) and it
leads the other claims of its kind by ``margin``. Otherwise the title falls back to the neutral row of the
template table (the date or the place). Pure: no database.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.memories_profile import ThemeEvidence


class Claim(Protocol):
    """What the rule reads of a meaning an event matched."""

    @property
    def score(self) -> float: ...

    @property
    def share(self) -> float | None: ...


def supported[C: Claim](claims: Sequence[C], rule: ThemeEvidence) -> list[C]:
    """The claims that enough photos support and whose score reaches the floor (no share: not supported)."""
    return [
        c
        for c in claims
        if c.share is not None and c.share >= rule.min_share and c.score >= rule.min_score
    ]


def leader[C: Claim](claims: Sequence[C], rule: ThemeEvidence) -> C | None:
    """The best supported claim of ``claims`` (all of one kind) when it leads the second best claim of the
    kind, supported or not, by ``rule.margin``; else ``None``."""
    ranked = sorted(claims, key=lambda c: -c.score)
    good = supported(ranked[:1], rule)
    if not good:
        return None
    if len(ranked) > 1 and ranked[0].score - ranked[1].score < rule.margin:
        return None
    return good[0]
