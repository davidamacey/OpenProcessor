"""The photos each side of one in a list that is already in memory (a ranked search, a track)."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


def around[T](items: Sequence[T], at: int, reach: int) -> tuple[list[T], list[T]]:
    """The up to ``reach`` items before and after ``items[at]``, each side nearest first.

    Raises:
        ValueError: ``reach`` is below 1.
        IndexError: ``at`` is not a place in ``items``.
    """
    if reach < 1:
        msg = f'reach must be at least 1, got {reach}'
        raise ValueError(msg)
    if not 0 <= at < len(items):
        msg = f'{at} is not a place in a list of {len(items)}'
        raise IndexError(msg)
    before = list(items[max(0, at - reach) : at])
    before.reverse()
    return before, list(items[at + 1 : at + 1 + reach])
