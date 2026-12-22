"""Sharing and other grants across a restore and its undo: a copy of another day grants no more than the live
library does.

Called by ``restore_accounts.copy_live_security_state`` with the database that is current (``live``, read only) and
the one about to replace it (``restored``): the restore database at the prepare, the kept database at the undo.

- An album share, grant, link, partner share or group the live database no longer grants is removed from the
  restored one; one it does grant takes the live row's limits (role, password, expiry, details, download and
  upload switches, the revocation of a link). An album the live library deleted is shared with nobody.
- A group member live no longer lists is removed. A person who left a shared album, and a person marked never to
  be proposed, stay so.
- A comment or like deleted since stays deleted.
- A source folder an admin took from a person, and a model share ended between libraries, stay gone.
- A calendar account the live database holds no secret for loses the restored copy's (the account and its entries
  stay, ``disabled``); one it does hold a secret for takes the live one.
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
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from sqlalchemy.orm import Session

MEMBERS: Final = 'user_group_members'
"""With the three below, a key of ``since_the_dump``; a table with a public id is keyed by its name."""
SOURCE_ROOTS: Final = 'user_source_roots'
MODEL_SHARES: Final = 'model_shares'
CALENDARS: Final = 'calendar_accounts'
_NO_SECRET: Final[dict[str, Any]] = {
    **dict.fromkeys(('secret_ciphertext', 'secret_key_id')),
    'scopes': [],
    'status': 'disabled',
}
"""A calendar account that holds no secret, as a disconnect that keeps the entries leaves it."""


@dataclass
class SharesCarried:
    ended: int = 0
    """Rights removed from the restored copy: shares, grants, links, partner shares, groups, source folders,
    model shares, calendar secrets, comments and likes."""
    members_removed: int = 0
    since_the_dump: dict[str, list[Any]] = field(default_factory=dict)
    """What the restored copy lacks, by table: public ids, and for a row without one the pair that names it
    (``[group id, user_key]``, ``[root name, user_key]``, ``[model id, project id]``)."""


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


def plan_held(
    restored: Iterable[Mapping[str, Any]],
    what: str,
    live: Collection[tuple[Any, int]],
    key_map: Mapping[int, int],
    never_carried: Collection[tuple[str, int]],
) -> list[Mapping[str, Any]]:
    """The restored rows ``{what, user_key}`` that ``live`` pairs ``(what, live user_key)`` do not hold.
    ``key_map`` is live key to restored key; ``never_carried`` names restored keys."""
    held = {(item, key_map[user]) for item, user in live if user in key_map}
    return [
        row
        for row in restored
        if (row[what], row['user_key']) not in held
        and (str(row[what]), row['user_key']) not in never_carried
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


def _pairs(
    pages: Iterable[Sequence[Mapping[str, Any]]], first: str, second: str
) -> set[tuple[Any, Any]]:
    return {(row[first], row[second]) for page in pages for row in page}


def _calendar_secrets(session: Session) -> dict[uuid.UUID, dict[str, Any]]:
    return {
        row['account_id']: {column: row[column] for column in _NO_SECRET}
        for page in repo.calendar_secret_pages(session)
        for row in page
    }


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
        held = {(r['group_id'], r['user_key']) for r in repo.members_of(live, ids)}
        gone = plan_held(repo.members_of(restored, ids), 'group_id', held, key_map, never)
        repo.remove_members(
            restored, [{'b_group': r['group_key'], 'b_user': r['user_key']} for r in gone]
        )
        out.members_removed += len(gone)


def _narrow_source_roots(
    live: Session,
    restored: Session,
    key_map: Mapping[int, int],
    since: Mapping[str, Sequence[Any]],
    out: SharesCarried,
) -> None:
    never = {(name, user) for name, user in since.get(SOURCE_ROOTS, ())}
    held = _pairs(repo.source_grant_pages(live), 'root_name', 'user_key')
    for page in repo.source_grant_pages(restored):
        gone = plan_held(page, 'root_name', held, key_map, never)
        repo.remove_source_grants(
            restored, [{'b_user': r['user_key'], 'b_root': r['root_name']} for r in gone]
        )
        out.ended += len(gone)


def _narrow_model_shares(
    live: Session, restored: Session, since: Mapping[str, Sequence[Any]], out: SharesCarried
) -> None:
    never = {(model, consumer) for model, consumer in since.get(MODEL_SHARES, ())}
    held = _pairs(repo.model_share_pages(live), 'model_id', 'consumer_project_id')
    for page in repo.model_share_pages(restored):
        gone = [
            {'b_model': r['model_id'], 'b_consumer': r['consumer_project_id']}
            for r in page
            if (r['model_id'], r['consumer_project_id']) not in held
            and (str(r['model_id']), str(r['consumer_project_id'])) not in never
        ]
        repo.remove_model_shares(restored, gone)
        out.ended += len(gone)


def _narrow_calendars(
    live: Session, restored: Session, since: Mapping[str, Sequence[Any]], out: SharesCarried
) -> None:
    granted = _calendar_secrets(live)
    never = set(since.get(CALENDARS, ()))
    for page in repo.calendar_secret_pages(restored):
        rows = [{'key': r['account_key'], 'wire': r['account_id']} for r in page]
        gone, updates = plan_rows(rows, granted, never)
        repo.set_calendar_secrets(restored, updates + [{'b_key': k, **_NO_SECRET} for k in gone])
        out.ended += len(gone)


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


def _rows_left_out(live: Session, restored: Session) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for shared in repo.SHARED:
        missing: list[str] = []
        for page in repo.row_pages(live, shared):
            wires = [r['wire'] for r in page]
            present = repo.wires_present(restored, shared, wires)
            missing += [str(w) for w in wires if w not in present]
        found[shared.table.name] = missing
    return found


def _members_left_out(
    live: Session, restored: Session, key_map: Mapping[int, int]
) -> list[list[Any]]:
    members: list[list[Any]] = []
    for page in repo.row_pages(live, repo.USER_GROUPS):
        ids = [r['wire'] for r in page]
        held = {(r['group_id'], r['user_key']) for r in repo.members_of(restored, ids)}
        members += [
            [str(r['group_id']), r['user_key']]
            for r in repo.members_of(live, ids)
            if (r['group_id'], key_map.get(r['user_key'])) not in held
        ]
    return members


def _left_out(live: Session, restored: Session, key_map: Mapping[int, int]) -> dict[str, list[Any]]:
    """What ``live`` holds and the narrowed ``restored`` copy does not."""
    kept_roots = _pairs(repo.source_grant_pages(restored), 'root_name', 'user_key')
    live_roots = _pairs(repo.source_grant_pages(live), 'root_name', 'user_key')
    live_models = _pairs(repo.model_share_pages(live), 'model_id', 'consumer_project_id')
    kept_models = _pairs(repo.model_share_pages(restored), 'model_id', 'consumer_project_id')
    calendars = set(_calendar_secrets(live)) - set(_calendar_secrets(restored))
    found: dict[str, list[Any]] = {
        **_rows_left_out(live, restored),
        MEMBERS: _members_left_out(live, restored, key_map),
        SOURCE_ROOTS: sorted(
            [name, user] for name, user in live_roots if (name, key_map.get(user)) not in kept_roots
        ),
        MODEL_SHARES: sorted(
            [str(model), str(consumer)] for model, consumer in live_models - kept_models
        ),
        CALENDARS: sorted(str(account) for account in calendars),
    }
    return {name: missing for name, missing in found.items() if missing}


def carry_shares(
    live: Session,
    restored: Session,
    key_map: Mapping[int, int],
    since_the_dump: Mapping[str, Sequence[Any]] | None,
) -> SharesCarried:
    """Narrow ``restored``'s sharing and other grants to what ``live`` grants (``since_the_dump``: the restore's
    record, given by its undo)."""
    out = SharesCarried()
    since = since_the_dump or {}
    _narrow_rows(live, restored, since, out)
    _narrow_members(live, restored, key_map, since, out)
    _narrow_source_roots(live, restored, key_map, since, out)
    _narrow_model_shares(live, restored, since, out)
    _narrow_calendars(live, restored, since, out)
    _add_restrictions(live, restored, key_map)
    out.since_the_dump = _left_out(live, restored, key_map)
    return out
