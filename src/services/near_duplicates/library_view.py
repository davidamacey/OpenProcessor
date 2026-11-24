"""What the near-duplicate routes show of a library: its trashed and hidden photos are left out.

The routes are shared with a workspace and read members by key; a library lists its trashed and hidden
photos only on its own screens. These functions take what the status service read (the stored groups,
members and pins) and what :mod:`src.db.repos.near_dup_visibility` says the library hides, and return
what may be shown: a group counts only its shown members, a hidden representative is replaced by the
shown member closest to it, a group left with fewer than two shown members is gone, and a pin on a
hidden photo is not listed.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from src.db.repos.duplicate_verdicts import VerdictRow
    from src.db.repos.near_dup import GroupSummaryRow
    from src.db.repos.near_dup_visibility import GroupVisibility

MIN_GROUP = 2


def shown_groups(
    rows: Sequence[GroupSummaryRow],
    visibility: Mapping[uuid.UUID, GroupVisibility],
    *,
    min_size: int,
) -> list[GroupSummaryRow]:
    """The page's groups as the library shows them: size and representative of the shown members,
    and only the groups that keep ``min_size`` (at least two) of them."""
    floor = max(min_size, MIN_GROUP)
    out: list[GroupSummaryRow] = []
    for row in rows:
        seen = visibility.get(row.lineage_id)
        if seen is None or seen.shown < floor:
            continue
        out.append(
            dataclasses.replace(
                row, member_count=seen.shown, representative_id=seen.representative_key
            )
        )
    return out


def shown_members(
    summary: GroupSummaryRow,
    keyed: Sequence[tuple[int, bool, float]],
    hidden: Collection[int],
) -> tuple[GroupSummaryRow, list[tuple[int, bool, float]]] | None:
    """One group without its hidden members, or ``None`` when fewer than two are shown. ``keyed``
    comes closest to the representative first, so a hidden representative gives way to the next."""
    shown = [m for m in keyed if m[0] not in hidden]
    if len(shown) < MIN_GROUP:
        return None
    representative = (
        summary.representative_id if summary.representative_id not in hidden else shown[0][0]
    )
    members = [(key, key == representative, cosine) for key, _rep, cosine in shown]
    return dataclasses.replace(
        summary, member_count=len(shown), representative_id=representative
    ), members


def shown_decisions(rows: Sequence[VerdictRow], hidden: Collection[str]) -> list[VerdictRow]:
    """The pinned pairs whose two photos are both shown."""
    return [r for r in rows if r.first not in hidden and r.second not in hidden]
