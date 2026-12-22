"""The statements that carry sharing, and the other grants of access, across a restore and its undo.

The two sessions of ``backup_accounts``: both as the superuser, one read, one written, by
``src/services/backup/restore_shares.py``, which holds the rules. A row is the same row on both sides when its
public id is (``uq_album_shares_share_id``, ``uq_share_grants_grant_id``, ``uq_share_links_link_id``,
``uq_partner_shares_partner_id``, ``uq_user_groups_group_id``); group members, exit rows and opt-outs have none
and are matched on what they name, as are source-folder grants, model shares and stored calendar secrets. Reads
are keyset pages or one set read per page, writes are batched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import bindparam, delete, exists, or_, select, text, update

from src.db.models.accounts import UserSourceRoot
from src.db.models.gallery import Entity, EntityState
from src.db.models.library_advanced import CalendarAccount
from src.db.models.sharing import (
    AlbumShare,
    PartnerShare,
    PersonShareOptout,
    ShareActivity,
    ShareGrant,
    ShareGrantExit,
    ShareLink,
    UserGroup,
    UserGroupMember,
)
from src.db.models.training import ModelShare
from src.db.repos.backup_accounts import PAGE


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Mapping, Sequence

    from sqlalchemy import Column, ColumnElement, Select, Table
    from sqlalchemy.orm import Session

_ALBUMS: Final = cast('Table', AlbumShare.__table__)
_GRANTS: Final = cast('Table', ShareGrant.__table__)
_LINKS: Final = cast('Table', ShareLink.__table__)
_PARTNERS: Final = cast('Table', PartnerShare.__table__)
_GROUPS: Final = cast('Table', UserGroup.__table__)
_MEMBERS: Final = cast('Table', UserGroupMember.__table__)
_ACTIVITY: Final = cast('Table', ShareActivity.__table__)
_EXITS: Final = cast('Table', ShareGrantExit.__table__)
_OPTOUTS: Final = cast('Table', PersonShareOptout.__table__)
_ENTITIES: Final = cast('Table', Entity.__table__)
_STATE: Final = cast('Table', EntityState.__table__)
_ROOTS: Final = cast('Table', UserSourceRoot.__table__)
_MODEL_SHARES: Final = cast('Table', ModelShare.__table__)
_CALENDARS: Final = cast('Table', CalendarAccount.__table__)


@dataclass(frozen=True)
class Shared:
    """One table of rights: its integer key, its public id and the columns that say how far a right goes."""

    table: Table
    key: str
    wire: str
    limits: tuple[str, ...] = ()
    granted: ColumnElement[bool] | None = None
    """What a live row must still be to grant anything."""


ALBUM_SHARES: Final = Shared(
    _ALBUMS,
    'share_key',
    'share_id',
    ('details', 'allow_download', 'comments_enabled', 'include_plate_text'),
    # deleting an album hides it and leaves its share rows: a deleted album is shared with nobody
    granted=~exists().where(
        _STATE.c.entity_key == _ALBUMS.c.album_entity_key, _STATE.c.hidden.is_(True)
    ),
)
SHARE_GRANTS: Final = Shared(_GRANTS, 'grant_key', 'grant_id', ('role',))
SHARE_LINKS: Final = Shared(
    _LINKS,
    'link_key',
    'link_id',
    (
        'key_hash',
        'slug',
        'password_hash',
        'password_changed_at',
        'expires_at',
        'revoked_at',
        'details',
        'allow_download',
        'include_plate_text',
        'allow_upload',
        'upload_max_files',
        'upload_max_bytes',
        'uploaded_files',
        'uploaded_bytes',
    ),
)
PARTNER_SHARES: Final = Shared(
    _PARTNERS, 'partner_key', 'partner_id', ('details', 'allow_download', 'include_plate_text')
)
USER_GROUPS: Final = Shared(_GROUPS, 'group_key', 'group_id')
SHARE_ACTIVITY: Final = Shared(_ACTIVITY, 'activity_key', 'activity_id')
"""Comments and likes: one deleted since the dump is not shown again."""
SHARED: Final = (
    ALBUM_SHARES,
    SHARE_GRANTS,
    SHARE_LINKS,
    PARTNER_SHARES,
    USER_GROUPS,
    SHARE_ACTIVITY,
)
"""Album shares first: ending one takes its grants and links with it (the foreign keys cascade)."""

_ADD_EXITS_SQL: Final = text(
    'INSERT INTO share_grant_exits (share_key, user_key, project_id) '
    'SELECT s.share_key, :user_key, s.project_id FROM album_shares s WHERE s.share_id = :share_id '
    'ON CONFLICT DO NOTHING'
)
_ADD_OPTOUTS_SQL: Final = text(
    'INSERT INTO person_share_optouts (project_id, person_entity_key) '
    'SELECT e.project_id, e.entity_key FROM entities e '
    'WHERE e.project_id = :project_id AND e.entity_id = :entity_id ON CONFLICT DO NOTHING'
)


def keyset_pages(
    session: Session, statement: Select[*tuple[Any, ...]], major: Column[Any], *minor: Column[Any]
) -> Iterator[list[dict[str, Any]]]:
    """Keyset pages of ``statement`` over one or two columns it selects under their own names."""
    keys = (major, *minor)
    after: list[Any] | None = None
    while True:
        page_of = statement.order_by(*keys).limit(PAGE)
        if after is not None:
            if minor:
                page_of = page_of.where(
                    major >= after[0], or_(major > after[0], minor[0] > after[1])
                )
            else:
                page_of = page_of.where(major > after[0])
        page = [dict(r) for r in session.execute(page_of).mappings()]
        if not page:
            return
        yield page
        after = [page[-1][key.name] for key in keys]


# --- the rows with a public id ------------------------------------------------------------------------------


def row_pages(session: Session, shared: Shared) -> Iterator[list[dict[str, Any]]]:
    """Every row as ``{key, wire}``, with the integer key also under its own name (the keyset)."""
    key, wire = shared.table.c[shared.key], shared.table.c[shared.wire]
    statement = select(key, key.label('key'), wire.label('wire'))
    return keyset_pages(session, statement, key)


def _live_rows_stmt(shared: Shared, wires: Sequence[uuid.UUID]) -> Select[*tuple[Any, ...]]:
    wire = shared.table.c[shared.wire]
    statement = select(wire.label('wire'), *(shared.table.c[c] for c in shared.limits)).where(
        wire.in_(wires)
    )
    return statement if shared.granted is None else statement.where(shared.granted)


def live_rows(
    session: Session, shared: Shared, wires: Sequence[uuid.UUID]
) -> dict[uuid.UUID, dict[str, Any]]:
    """The limits of those of ``wires`` the database still grants."""
    return {
        row['wire']: {c: row[c] for c in shared.limits}
        for row in session.execute(_live_rows_stmt(shared, wires)).mappings()
    }


def wires_present(session: Session, shared: Shared, wires: Sequence[uuid.UUID]) -> set[uuid.UUID]:
    wire = shared.table.c[shared.wire]
    return set(session.execute(select(wire).where(wire.in_(wires))).scalars())


def delete_rows(session: Session, shared: Shared, keys: Sequence[int]) -> None:
    if keys:
        session.execute(delete(shared.table).where(shared.table.c[shared.key].in_(keys)))


def set_limits(session: Session, shared: Shared, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_key`` and the columns to set."""
    if rows:
        statement = update(shared.table).where(shared.table.c[shared.key] == bindparam('b_key'))
        session.execute(statement, [dict(r) for r in rows])


# --- group members ------------------------------------------------------------------------------------------


def members_of(session: Session, group_ids: Sequence[uuid.UUID]) -> list[dict[str, Any]]:
    """The members of these groups (``uq_user_groups_group_id``, then the members' primary key); a group holds
    at most ``MAX_GROUP_MEMBERS``."""
    statement = (
        select(_GROUPS.c.group_id, _MEMBERS.c.group_key, _MEMBERS.c.user_key)
        .join(_GROUPS, _GROUPS.c.group_key == _MEMBERS.c.group_key)
        .where(_GROUPS.c.group_id.in_(group_ids))
    )
    return [dict(r) for r in session.execute(statement).mappings()]


def remove_members(session: Session, rows: Sequence[Mapping[str, int]]) -> None:
    """Each row holds ``b_group`` and ``b_user`` (the members' primary key)."""
    if rows:
        statement = delete(_MEMBERS).where(
            _MEMBERS.c.group_key == bindparam('b_group'),
            _MEMBERS.c.user_key == bindparam('b_user'),
        )
        session.execute(statement, [dict(r) for r in rows])


# --- restrictions that are only ever added ------------------------------------------------------------------


def exit_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """Who left a shared album they reached through a group."""
    statement = select(_EXITS.c.share_key, _EXITS.c.user_key, _ALBUMS.c.share_id).join(
        _ALBUMS, _ALBUMS.c.share_key == _EXITS.c.share_key
    )
    return keyset_pages(session, statement, _EXITS.c.share_key, _EXITS.c.user_key)


def add_exits(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``share_id`` and ``user_key``; a share the database lacks takes none."""
    if rows:
        session.execute(_ADD_EXITS_SQL, [dict(r) for r in rows])


def optout_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The people kept out of sharing, by library and the person's public id."""
    statement = select(
        _OPTOUTS.c.project_id, _OPTOUTS.c.person_entity_key, _ENTITIES.c.entity_id
    ).join(_ENTITIES, _ENTITIES.c.entity_key == _OPTOUTS.c.person_entity_key)
    return keyset_pages(session, statement, _OPTOUTS.c.project_id, _OPTOUTS.c.person_entity_key)


def add_optouts(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``project_id`` and ``entity_id``; a person the database lacks takes none."""
    if rows:
        session.execute(_ADD_OPTOUTS_SQL, [dict(r) for r in rows])


# --- grants with no public-id row of their own --------------------------------------------------------------


def source_grant_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The source folders each person may import from (``pk_user_source_roots``)."""
    statement = select(_ROOTS.c.user_key, _ROOTS.c.root_name)
    return keyset_pages(session, statement, _ROOTS.c.user_key, _ROOTS.c.root_name)


def remove_source_grants(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_user`` and ``b_root``."""
    if rows:
        statement = delete(_ROOTS).where(
            _ROOTS.c.user_key == bindparam('b_user'), _ROOTS.c.root_name == bindparam('b_root')
        )
        session.execute(statement, [dict(r) for r in rows])


def model_share_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The libraries each model is shared with (``pk_model_shares``)."""
    statement = select(_MODEL_SHARES.c.model_id, _MODEL_SHARES.c.consumer_project_id)
    return keyset_pages(
        session, statement, _MODEL_SHARES.c.model_id, _MODEL_SHARES.c.consumer_project_id
    )


def remove_model_shares(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_model`` and ``b_consumer``."""
    if rows:
        statement = delete(_MODEL_SHARES).where(
            _MODEL_SHARES.c.model_id == bindparam('b_model'),
            _MODEL_SHARES.c.consumer_project_id == bindparam('b_consumer'),
        )
        session.execute(statement, [dict(r) for r in rows])


def calendar_secret_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The calendar accounts that hold a stored password, token or secret address."""
    c = _CALENDARS.c
    statement = select(
        c.account_key, c.account_id, c.secret_ciphertext, c.secret_key_id, c.scopes, c.status
    ).where(c.secret_ciphertext.is_not(None))
    return keyset_pages(session, statement, c.account_key)


def set_calendar_secrets(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_key`` and the secret's columns."""
    if rows:
        statement = update(_CALENDARS).where(_CALENDARS.c.account_key == bindparam('b_key'))
        session.execute(statement, [dict(r) for r in rows])
