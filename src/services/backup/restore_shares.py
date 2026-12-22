"""Sharing across a restore and its undo: a copy of another day grants no more than the live library does.

Called by ``restore_accounts.copy_live_security_state`` with the database that is current (``live``, read only) and
the one about to replace it (``restored``): the restore database at the prepare, the kept database at the undo.

- An album share, grant, link, partner share or group the live database no longer grants is removed from the
  restored one; one it does grant takes the live row's limits (role, password, expiry, details, download and
  upload switches, the revocation of a link). An album the live library deleted is shared with nobody.
- A group member live no longer lists is removed. A person who left a shared album, and a person marked never to
  be proposed, stay so.
- Nothing is made: a right given since the dump is not in the restored copy. What the live database holds and the
  restored copy lacks is recorded (``since_the_dump``, in the restore's own row). The undo gets that record and
  leaves those rows of the kept database alone: the restored library never held them, so their absence from it
  does not mean someone ended them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import backup_shares as repo


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.orm import Session

MEMBERS: Final = 'user_group_members'
"""The key of the member pairs in ``since_the_dump``; a table with a public id is keyed by its name."""


@dataclass
class SharesCarried:
    ended: int = 0
    """Shares, grants, links, partner shares and groups removed from the restored copy."""
    members_removed: int = 0
    since_the_dump: dict[str, list[Any]] = field(default_factory=dict)
    """Rows the restored copy lacks: public ids by table, and member pairs as ``[group id, user_key]``."""


# --- the rules, with no database ----------------------------------------------------------------------------


def plan_rows(
    page: Sequence[Mapping[str, Any]],
    granted: Mapping[uuid.UUID, Mapping[str, Any]],
    never_carried: Collection[str],
) -> tuple[list[int], list[dict[str, Any]]]:
    """For a page of restored rows: the keys to remove, and the live limits of the others."""
    gone: list[int] = []
    updates: list[dict[str, Any]] = []
    for row in page:
        if str(row['wire']) in never_carried:
            continue
        limits = granted.get(row['wire'])
        if limits is None:
            gone.append(row['key'])
        elif limits:
            updates.append({'b_key': row['key'], **limits})
    return gone, updates


def plan_members(
    restored: Sequence[Mapping[str, Any]],
    live: Collection[tuple[uuid.UUID, int]],
    key_map: Mapping[int, int],
    never_carried: Collection[tuple[str, int]],
) -> list[dict[str, int]]:
    """The restored memberships ``live`` (group id, live ``user_key``) does not hold. ``key_map`` is live key to
    restored key; ``never_carried`` names restored keys."""
    held = {(group, key_map[user]) for group, user in live if user in key_map}
    return [
        {'b_group': row['group_key'], 'b_user': row['user_key']}
        for row in restored
        if (row['group_id'], row['user_key']) not in held
        and (str(row['group_id']), row['user_key']) not in never_carried
    ]


# --- the carry ----------------------------------------------------------------------------------------------


def _narrow_rows(
    live: Session,
    restored: Session,
    since: Mapping[str, Sequence[Any]],
    out: SharesCarried,
) -> None:
    for shared in repo.SHARED:
        never = set(since.get(shared.table.name, ()))
        for page in repo.row_pages(restored, shared):
            granted = repo.live_rows(live, shared, [r['wire'] for r in page])
            gone, updates = plan_rows(page, granted, never)
            repo.delete_rows(restored, shared, gone)
            repo.set_limits(restored, shared, updates)
            out.ended += len(gone)


def _narrow_members(
    live: Session,
    restored: Session,
    key_map: Mapping[int, int],
    since: Mapping[str, Sequence[Any]],
    out: SharesCarried,
) -> None:
    never = {(group, user) for group, user in since.get(MEMBERS, ())}
    for page in repo.row_pages(restored, repo.USER_GROUPS):
        ids = [r['wire'] for r in page]
        pairs = {(r['group_id'], r['user_key']) for r in repo.members_of(live, ids)}
        removed = plan_members(repo.members_of(restored, ids), pairs, key_map, never)
        repo.remove_members(restored, removed)
        out.members_removed += len(removed)


def _add_restrictions(live: Session, restored: Session, key_map: Mapping[int, int]) -> None:
    for page in repo.exit_pages(live):
        repo.add_exits(
            restored,
            [
                {'share_id': r['share_id'], 'user_key': key_map[r['user_key']]}
                for r in page
                if r['user_key'] in key_map
            ],
        )
    for page in repo.optout_pages(live):
        repo.add_optouts(restored, page)


def _left_out(live: Session, restored: Session, key_map: Mapping[int, int]) -> dict[str, list[Any]]:
    """What ``live`` holds and the narrowed ``restored`` copy does not."""
    found: dict[str, list[Any]] = {}
    for shared in repo.SHARED:
        missing: list[str] = []
        for page in repo.row_pages(live, shared):
            wires = [r['wire'] for r in page]
            present = repo.wires_present(restored, shared, wires)
            missing += [str(w) for w in wires if w not in present]
        if missing:
            found[shared.table.name] = missing
    members: list[Any] = []
    for page in repo.row_pages(live, repo.USER_GROUPS):
        ids = [r['wire'] for r in page]
        held = {(r['group_id'], r['user_key']) for r in repo.members_of(restored, ids)}
        members += [
            [str(r['group_id']), r['user_key']]
            for r in repo.members_of(live, ids)
            if (r['group_id'], key_map.get(r['user_key'])) not in held
        ]
    if members:
        found[MEMBERS] = members
    return found


def carry_shares(
    live: Session,
    restored: Session,
    key_map: Mapping[int, int],
    since_the_dump: Mapping[str, Sequence[Any]] | None,
) -> SharesCarried:
    """Narrow ``restored``'s sharing to what ``live`` grants (``since_the_dump``: the restore's record, given by
    its undo)."""
    out = SharesCarried()
    since = since_the_dump or {}
    _narrow_rows(live, restored, since, out)
    _narrow_members(live, restored, key_map, since, out)
    _add_restrictions(live, restored, key_map)
    out.since_the_dump = _left_out(live, restored, key_map)
    return out
