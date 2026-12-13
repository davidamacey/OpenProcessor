"""The best pick of a stack of near-copies: the tiers, their order and the numbers served with them.

The members of a stack are compared tier by tier in the one order of :data:`TIERS`; the first tier on
which two members differ decides which ranks above the other, and a member the tier does not know
(no face, no signal) ranks below one it knows. The order is fixed (INTERFACE section 5): a library's
``culling_profile`` can turn a tier off (weight 0) but never reorder the rest. The last step, the
lowest photo key, is not a tier a profile can reach: it makes the order total.

A pair of members is decided at exactly one tier, so each tier's share of a member (the part of the
members it beats there) adds up to the member's rank-derived score, ``(size - rank) / (size - 1)``.
Nothing here reads the database: the caller gives the facts of each member.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.domain.edited_copies import EDITED_COPY
from src.domain.raw_pairs import RAW_PAIR


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

TIERS: Final[tuple[str, ...]] = (
    'utility',
    'eyes_open',
    'smiles',
    'face_sharpness',
    'exposure',
    'face_size',
    'sharpness',
    'pixels',
    'taken',
)
"""The tiers a profile weights, in the order they decide. ``eyes_open`` and ``smiles`` count whole faces and so
come before ``face_sharpness``, which is continuous and decides almost every pair (plan 17 section 3.5)."""
LAST_STEP: Final = 'photo_key'
DEFAULT_WEIGHTS: Final[Mapping[str, float]] = {
    'utility': 1.0,
    # Owner decision (12 Dec 2026): a photo with more open eyes is preferred by default, and a person can turn it
    # off (weight 0). Plan 17 section 3.5 set it to 0 unless the burst check QB passed; QB's bursts row measured
    # 0.892 against its bar of 0.95, so the default is the owner's choice, not a measured pass.
    'eyes_open': 1.0,
    # 0: no burst set measures whether more smiling faces is the frame people keep (R5 measured smile
    # classification only), so a person turns it on.
    'smiles': 0.0,
    'face_sharpness': 1.0,
    'exposure': 1.0,
    'face_size': 1.0,
    'sharpness': 1.0,
    'pixels': 1.0,
    'taken': 1.0,
}
"""The weight each tier has when a profile does not name it (0 is off)."""
TIER_LABELS: Final[Mapping[str, str]] = {
    'utility': 'Not a screenshot or a document',
    'eyes_open': 'Eyes open in more faces',
    'smiles': 'More smiling faces',
    'face_sharpness': 'Sharper faces',
    'exposure': 'Fewer clipped pixels',
    'face_size': 'Larger faces',
    'sharpness': 'Sharper picture',
    'pixels': 'More pixels',
    'taken': 'Taken first',
}
"""The sentence served for a tier a member wins at."""
PICKED_LABEL: Final = 'Your pick'
UNRANKED_REASONS: Final = (EDITED_COPY, RAW_PAIR)
"""The stack reasons the tiers never rank: the top of an edit's stack is its original, of a RAW pair's its still."""
"""The sentence served first for a member a person chose as the top."""
TIER_HELP: Final[Mapping[str, str]] = {
    'utility': 'A photo that is a screenshot or a document ranks below one that is not.',
    'eyes_open': 'Fewer faces with closed eyes among the main faces; a photo with no face does not lose to one '
    'with closed eyes. Needs the expressions stage; a photo it has not judged ranks last.',
    'smiles': 'More smiling faces among the main faces. Off by default. Needs the expressions stage.',
    'face_sharpness': 'Higher mean sharpness of the faces; a photo with no face ranks last.',
    'exposure': 'A smaller share of dark or bright clipped pixels.',
    'face_size': 'The larger side of its largest face, in pixels.',
    'sharpness': 'Higher sharpness of the whole picture.',
    'pixels': 'More pixels (width times height).',
    'taken': 'An earlier capture time.',
}
"""What each tier compares, for the profile's served schema."""


@dataclass(frozen=True)
class Member:
    """What the tiers read of one member; ``None`` is a value no signal answered."""

    photo_key: int
    utility: bool = False
    closed_faces: int | None = None
    smiling_faces: int | None = None
    face_sharpness: float | None = None
    exposure: float | None = None
    face_side_px: float | None = None
    sharpness: float | None = None
    pixels: int | None = None
    taken: dt.datetime | None = None


@dataclass(frozen=True)
class Ranked:
    """One member in its place: rank 1 is the top. ``contributions`` is the share of the other members
    it beats at each tier (only tiers it decides at), ``reasons`` their labels in tier order."""

    photo_key: int
    rank: int
    score: float
    contributions: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def active_tiers(weights: Mapping[str, float] | None) -> tuple[str, ...]:
    """The tiers a profile keeps, in the fixed order: a weight of 0 turns a tier off, any other value
    keeps it. A tier the profile does not name has its :data:`DEFAULT_WEIGHTS` weight."""
    given = weights or {}
    return tuple(t for t in TIERS if given.get(t, DEFAULT_WEIGHTS[t]) != 0)


def _stamp(taken: dt.datetime | None) -> float | None:
    if taken is None:
        return None
    return -taken.replace(tzinfo=dt.UTC).timestamp()


def _key(step: str, m: Member) -> tuple[int, float]:
    """The comparable key of ``m`` at ``step``: higher ranks first, a missing value ranks last."""
    value: float | None
    if step == 'utility':
        value = 0.0 if m.utility else 1.0
    elif step == 'eyes_open':
        value = None if m.closed_faces is None else -float(m.closed_faces)
    elif step == 'smiles':
        value = None if m.smiling_faces is None else float(m.smiling_faces)
    elif step == 'face_sharpness':
        value = m.face_sharpness
    elif step == 'exposure':
        value = None if m.exposure is None else -m.exposure
    elif step == 'face_size':
        value = m.face_side_px
    elif step == 'sharpness':
        value = m.sharpness
    elif step == 'pixels':
        value = None if m.pixels is None else float(m.pixels)
    elif step == 'taken':
        value = _stamp(m.taken)
    else:
        value = -float(m.photo_key)
    return (0, 0.0) if value is None else (1, value)


def rank(members: Sequence[Member], weights: Mapping[str, float] | None = None) -> list[Ranked]:
    """The members best first, each with its score, its tier shares and the reasons it ranks there.

    ``score`` is ``(size - rank) / (size - 1)`` (1.0 for a stack of one). The shares of a member are
    the fractions of the other members it beats at each tier and add up to its score.
    """
    n = len(members)
    steps = (*active_tiers(weights), LAST_STEP)
    keys = [tuple(_key(s, m) for s in steps) for m in members]
    order = sorted(range(n), key=lambda i: keys[i], reverse=True)
    beaten: list[dict[str, int]] = [{} for _ in range(n)]
    cells: dict[tuple[tuple[int, float], ...], list[int]] = {(): list(range(n))}
    for at, step in enumerate(steps):
        grown: dict[tuple[tuple[int, float], ...], list[int]] = {}
        for prefix, inside in cells.items():
            values = sorted(keys[i][at] for i in inside)
            for i in inside:
                below = bisect_left(values, keys[i][at])
                if below:
                    beaten[i][step] = below
                grown.setdefault((*prefix, keys[i][at]), []).append(i)
        cells = grown
    others = max(n - 1, 1)
    out: list[Ranked] = []
    for place, i in enumerate(order, start=1):
        shares = {s: beaten[i][s] / others for s in steps if s in beaten[i]}
        out.append(
            Ranked(
                photo_key=members[i].photo_key,
                rank=place,
                score=1.0 if n == 1 else (n - place) / (n - 1),
                contributions=shares,
                reasons=[TIER_LABELS[s] for s in steps if s in shares and s in TIER_LABELS],
            )
        )
    return out


def fixed_top(reason: str, auto_top_key: int | None, shown: Collection[int]) -> int | None:
    """The photo that stands for a stack the tiers never rank (:data:`UNRANKED_REASONS`): its stored
    automatic top while that photo is shown; ``None`` for any other stack (the tiers decide)."""
    if reason in UNRANKED_REASONS and auto_top_key in shown:
        return auto_top_key
    return None
