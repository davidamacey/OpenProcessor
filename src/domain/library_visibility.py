"""Which list a photo shows in: the one rule behind the timeline counts and the list filters.

A photo is shown, archived, hidden or trashed; trashed beats hidden beats archived beats shown. The
writer of the month counts (kind 11 of ``sum_deltas``) and lane L-A3's query builder both use this module,
so a count and the list it opens cannot disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt

SHOWN, ARCHIVED, HIDDEN, TRASHED = 0, 1, 2, 3

# The same rule over ``photo_state`` columns (trashed_at, hidden, archived), for a statement that counts
# or filters by visibility.
VISIBILITY_SQL = (
    f'(CASE WHEN trashed_at IS NOT NULL THEN {TRASHED} WHEN hidden THEN {HIDDEN} '
    f'WHEN archived THEN {ARCHIVED} ELSE {SHOWN} END)'
)


def visibility(trashed_at: dt.datetime | None, hidden: bool, archived: bool) -> int:
    """The visibility of one photo: 3 trashed, 2 hidden, 1 archived, 0 shown."""
    if trashed_at is not None:
        return TRASHED
    if hidden:
        return HIDDEN
    if archived:
        return ARCHIVED
    return SHOWN
