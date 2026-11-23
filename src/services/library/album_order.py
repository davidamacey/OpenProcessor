"""Where photos go in an album's own order: a position between two neighbours, or a renumbering.

A member's position is a float in the claim (``MemberChange``) and a ``numeric`` in ``membership_state``.
A move writes one position between the new neighbours (fractional indexing: Figma, "Realtime editing of
ordered sequences"). Halving one gap again and again uses a float up after about fifty moves into the same
place, and Figma's own answer to that is arbitrary-precision keys. Here the gap is opened instead, as
Atlassian's LexoRank does when a rank runs out ("rebalancing"): :func:`renumbered` gives every member of
the album the position 1, 2, 3, ... in its order with the moved photos in their new place. The caller
writes that in the same operation as the move, under the album's lock, so it is one operation and one
undo, and it costs at most one claim per member of the album.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from typing import TYPE_CHECKING

from src.db.repos import library_albums as repo


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Placement:
    """Where the moved photos go: the open interval between two positions (``None``: no bound)."""

    low: Decimal | None
    high: Decimal | None


def positions_between(placement: Placement, count: int) -> list[float]:
    """``count`` increasing positions strictly inside the interval, evenly spaced.

    Raises:
        ValueError: the interval is too narrow for a float to tell the positions apart.
    """
    low, high = placement.low, placement.high
    if low is None and high is None:
        return [float(i + 1) for i in range(count)]
    if high is None:
        return [float(low + i + 1) for i in range(count)]  # type: ignore[operator]
    if low is None:
        return [float(high - count + i) for i in range(count)]
    lo, hi = float(low), float(high)
    step = (hi - lo) / (count + 1)
    found = [lo + step * (i + 1) for i in range(count)]
    if not lo < found[0] or not all(a < b for a, b in pairwise(found)) or not found[-1] < hi:
        msg = 'the space between these photos is used up'
        raise ValueError(msg)
    return found


async def placement_of(
    session: AsyncSession, album: int, moved: dict[int, str], anchor: tuple[int, str] | None
) -> Placement:
    """The interval of positions the moved photos take: after the anchor and before the member that
    follows it, or before the first member (the front)."""
    others = list(moved)
    if anchor is None:
        return Placement(None, await repo.end_position(session, album, 'first', others))
    positions = await repo.member_positions(session, album, [anchor[0]])
    low = positions[anchor[0]]
    if low is None:
        return Placement(await repo.end_position(session, album, 'last', others), None)
    return Placement(low, await repo.position_after(session, album, low, anchor[0], others))


def renumbered(
    order: Sequence[tuple[int, Decimal]], moved: Sequence[int], anchor: int | None
) -> dict[int, float]:
    """The new position of every photo whose position changes when ``moved`` (in the asked order) goes
    after ``anchor`` (``None``: to the front) in ``order``, the album's positioned members in their
    order. The positions are 1, 2, 3, ... over the whole album, so each gap is a whole one again; a
    photo that keeps its position is left out. An anchor with no position puts the photos at the end,
    as :func:`placement_of` does."""
    taken = set(moved)
    rest = [key for key, _ in order if key not in taken]
    at = rest.index(anchor) + 1 if anchor in rest else (0 if anchor is None else len(rest))
    final = [*rest[:at], *moved, *rest[at:]]
    old = dict(order)
    return {key: float(i + 1) for i, key in enumerate(final) if old.get(key) != Decimal(i + 1)}


async def renumbering(
    session: AsyncSession, album: int, moved: Sequence[int], anchor: int | None
) -> dict[int, float]:
    """:func:`renumbered` over the album as it stands (read under the album's lock)."""
    return renumbered(await repo.members_in_order(session, album), moved, anchor)
