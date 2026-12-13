"""The rules of "keep the best, merge the rest": which stack is merged, its keeper, and what the keeper takes.

Pure (chapter 9 ``INTERFACE.md`` section 6, "Merge"). A merge acts on whole stacks of reason ``near_copy``;
an ``edited_copy`` or ``raw_pair`` stack is never a candidate (an edit is never "not the best" of its original, nor a RAW of its JPEG). The keeper
is the stack's top as the near-copy category shows it (the person's pick, else the best pick), and the
spares are the members the category lists. Onto the keeper go the union of the spares' albums and keywords,
the favourite when any member is one, the captions joined (distinct, in capture order) and a location only
when the keeper has none and every located member agrees within :data:`AGREE_WITHIN_M`. A stack is skipped
whole, with its reason, when another operation holds it (``locked``), when it holds an edit with its original
or a RAW with its still (``edited_copy``, ``raw_pair``), when a member is in a trained model's
set (``model_used``), when it touches the frozen test holdout (``in_holdout``), or when a spare holds a
person's culling pick (``person_pick``). Only a change is planned: a keeper that already has a value gets
no claim for it, so the merge's undo never reverts something the merge did not set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.domain.library_events import haversine_km


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Collection, Sequence

MERGED_REASON = 'near_copy'
"""The one stack reason a merge acts on (``near_dup_groups.reason``)."""
AGREE_WITHIN_M = 50.0
"""Located members closer than this to each other are one place; farther, no location is copied."""
CAPTION_JOIN = '\n\n'
LARGE_VIDEO_BYTES = 500_000_000
"""A video above this size (500 MB, decimal) is in the clean-up page's large-videos category."""
PERSON_PICK = 'pick'
"""``photo_state.pick`` of a photo a person marked as a pick in culling."""

SkipReason = Literal['locked', 'edited_copy', 'raw_pair', 'model_used', 'in_holdout', 'person_pick']
SKIP_REASONS: tuple[SkipReason, ...] = (
    'locked',
    'edited_copy',
    'raw_pair',
    'model_used',
    'in_holdout',
    'person_pick',
)
"""In the order they are tested: the first that holds is the stack's reason."""


@dataclass(frozen=True)
class Member:
    """What the merge reads of one photo of a stack."""

    photo_key: int
    taken: dt.datetime | None
    favourite: bool
    caption: str | None
    location: tuple[float, float] | None
    pick: str
    collections: frozenset[int]
    """The entity keys of its albums and keywords (a person's edges and those read from its file)."""


@dataclass(frozen=True)
class StackView:
    """One stack as the merge sees it: its keeper and the spares the near-copy category lists."""

    has_holdout: bool
    keeper: Member
    spares: tuple[Member, ...]


@dataclass(frozen=True)
class Gains:
    """What the keeper takes; ``None`` and empty mean nothing changes."""

    favourite: bool = False
    caption: str | None = None
    location: tuple[float, float] | None = None
    collections: tuple[int, ...] = ()

    @property
    def fields(self) -> tuple[str, ...]:
        """The fields that change, as the answer's ``changes`` counts them."""
        return tuple(
            name
            for name, changed in (
                ('favourite', self.favourite),
                ('caption', self.caption is not None),
                ('location', self.location is not None),
                ('collections', bool(self.collections)),
            )
            if changed
        )


def is_candidate(reason: str) -> bool:
    """A stack of this reason may be merged: near copies only, never an edit with its original."""
    return reason == MERGED_REASON


def skip_reason(
    stack: StackView,
    *,
    locked: bool,
    protected: Collection[int],
    holds_edit: bool = False,
    holds_raw_pair: bool = False,
) -> SkipReason | None:
    """Why the stack is left whole, or ``None`` when it may be merged. ``protected`` holds the photo
    keys a trained model used; every member counts, the keeper too (a merge changes it). ``holds_edit``:
    two members are an edit and its original, whatever the group's reason says (an edit that joined a
    near-copy group keeps that group's reason). ``holds_raw_pair``: two members are a camera RAW and its
    still of one shot (:func:`src.domain.raw_pairs.holds_pair`): one photo's two files are no duplicate."""
    members = (stack.keeper, *stack.spares)
    tests: dict[SkipReason, bool] = {
        'locked': locked,
        'edited_copy': holds_edit,
        'raw_pair': holds_raw_pair,
        'model_used': any(m.photo_key in protected for m in members),
        # ``near_dup_groups.has_holdout`` is written by no code today, so this never holds: a library
        # has no holdout (its routes refuse the workspace holdout), so no library photo is in one.
        # Kept fail-closed for the day a library holdout exists; that change must write the column.
        'in_holdout': stack.has_holdout,
        'person_pick': any(m.pick == PERSON_PICK for m in stack.spares),
    }
    return next((reason for reason in SKIP_REASONS if tests[reason]), None)


def _in_capture_order(members: Sequence[Member]) -> list[Member]:
    """Oldest first; an undated photo after the dated ones, then by key, so the order is total."""
    return sorted(
        members,
        key=lambda m: (m.taken is None, m.taken.isoformat() if m.taken else '', m.photo_key),
    )


def joined_caption(keeper: Member, spares: Sequence[Member]) -> str | None:
    """The captions of the stack joined, distinct, in capture order; ``None`` when that is the
    keeper's own caption (nothing changes)."""
    seen: list[str] = []
    for m in _in_capture_order([keeper, *spares]):
        text = (m.caption or '').strip()
        if text and text not in seen:
            seen.append(text)
    joined = CAPTION_JOIN.join(seen)
    return None if joined == (keeper.caption or '').strip() else joined


def agreed_location(keeper: Member, spares: Sequence[Member]) -> tuple[float, float] | None:
    """The location the keeper takes: only when it has none and every located spare is within
    :data:`AGREE_WITHIN_M` of every other; then the oldest located spare's."""
    if keeper.location is not None:
        return None
    located = [m for m in _in_capture_order(spares) if m.location is not None]
    if not located:
        return None
    points = [m.location for m in located if m.location is not None]
    for i, a in enumerate(points):
        for b in points[i + 1 :]:
            if haversine_km(a, b) * 1000.0 > AGREE_WITHIN_M:
                return None
    return points[0]


def gains(keeper: Member, spares: Sequence[Member]) -> Gains:
    """What the keeper takes from the spares (only what changes it)."""
    carried = sorted(set().union(*(m.collections for m in spares)) - keeper.collections)
    return Gains(
        favourite=not keeper.favourite and any(m.favourite for m in spares),
        caption=joined_caption(keeper, spares),
        location=agreed_location(keeper, spares),
        collections=tuple(carried),
    )


__all__ = [
    'AGREE_WITHIN_M',
    'CAPTION_JOIN',
    'LARGE_VIDEO_BYTES',
    'MERGED_REASON',
    'SKIP_REASONS',
    'Gains',
    'Member',
    'SkipReason',
    'StackView',
    'agreed_location',
    'gains',
    'is_candidate',
    'joined_caption',
    'skip_reason',
]
