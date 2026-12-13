"""The album share and its grants: the statements of the owner's dialog and of a recipient's acts (chapter 15
INTERFACE section 4, statements S4 and S5, and the writes under them).

Every function takes a session inside a ``project_tx`` of the share's library and never commits. The owner reads
and writes under their own actor; a recipient's acts (leave, remove) run under the album's share actor. A role is
never worked out here: ``op_share_role`` is the one place the grant rule is written, so these statements read
the grants as rows (S4) and nothing judges them.

* S5 the album share of an album: ``uq_album_shares_album``.
* S4 the grants of one share, with the group each names and how many people it holds: ``ix_share_grants_share``,
  the primary keys of ``user_groups`` and ``user_group_members``.

A person's name and wire id are not read here: the ``users`` rows of other people are the system's, so the
service asks the people directory for them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Uuid,
    any_,
    bindparam,
    case,
    delete,
    func,
    literal_column,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.sharing import (
    AlbumShare,
    ShareContribution,
    ShareGrant,
    ShareGrantExit,
    UserGroup,
    UserGroupMember,
)
from src.db.rowcount import rows_affected
from src.schemas.curation.sharing import MAX_GRANTS


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_ALBUM_KEY = 'uq_album_shares_album'
_USER_GRANT_KEY = 'uq_share_grants_user'
_GROUP_GRANT_KEY = 'uq_share_grants_group'


class ShareRow(NamedTuple):
    """An album share as its owner edits it."""

    share_key: int
    share_id: uuid.UUID
    album_entity_key: int
    details: str
    allow_download: bool
    comments_enabled: bool
    include_plate_text: bool


class GrantRow(NamedTuple):
    """One grant of a share. A person is named by key (their name is the directory's), a group by its own row."""

    grant_id: uuid.UUID
    grantee_user_key: int | None
    group_id: uuid.UUID | None
    group_name: str | None
    n_members: int | None
    role: str
    created_at: dt.datetime


class GrantWrite(NamedTuple):
    """A grant made or changed: its wire id and whether the grantee had none before."""

    grant_id: uuid.UUID
    created: bool


_SHARE_COLUMNS = (
    AlbumShare.share_key,
    AlbumShare.share_id,
    AlbumShare.album_entity_key,
    AlbumShare.details,
    AlbumShare.allow_download,
    AlbumShare.comments_enabled,
    AlbumShare.include_plate_text,
)


# --- the share ----------------------------------------------------------------------------------


def share_of_album_stmt(project: uuid.UUID, album_entity_key: int) -> Select[*tuple[Any, ...]]:
    return select(*_SHARE_COLUMNS).where(
        AlbumShare.project_id == project, AlbumShare.album_entity_key == album_entity_key
    )


async def share_of_album(
    session: AsyncSession, project: uuid.UUID, album_entity_key: int
) -> ShareRow | None:
    """S5: the share of an album, or ``None`` when the album is not shared."""
    row = (await session.execute(share_of_album_stmt(project, album_entity_key))).one_or_none()
    return None if row is None else ShareRow(*row)


async def ensure_share(
    session: AsyncSession,
    project: uuid.UUID,
    album_entity_key: int,
    *,
    details: str,
    created_by: int | None,
    allow_download: bool | None = None,
) -> ShareRow:
    """The album's share, made with ``details`` and the default switches (``allow_download`` when given: an album
    link made first gives the share its own download switch) when there is none (S5). Two callers at once end
    with one row: the second insert does nothing and reads the first; an existing share keeps its own settings."""
    switches = {} if allow_download is None else {'allow_download': allow_download}
    await session.execute(
        pg_insert(AlbumShare)
        .values(
            project_id=project,
            album_entity_key=album_entity_key,
            details=details,
            created_by_user_key=created_by,
            **switches,
        )
        .on_conflict_do_nothing(constraint=_ALBUM_KEY)
    )
    found = await share_of_album(session, project, album_entity_key)
    if found is None:
        msg = 'the album share vanished between its insert and its read'
        raise RuntimeError(msg)
    return found


async def update_settings(
    session: AsyncSession,
    share_key: int,
    *,
    details: str,
    allow_download: bool,
    comments_enabled: bool,
    include_plate_text: bool,
) -> None:
    """Set what every person of the share is allowed (they read it at their next request)."""
    await session.execute(
        update(AlbumShare)
        .where(AlbumShare.share_key == share_key)
        .values(
            details=details,
            allow_download=allow_download,
            comments_enabled=comments_enabled,
            include_plate_text=include_plate_text,
        )
    )


async def delete_share(session: AsyncSession, share_key: int) -> None:
    """Stop sharing the album: the share row goes, and with it (the foreign keys cascade) its grants, exit
    rows, links and their sessions, activity and contributions."""
    await session.execute(delete(AlbumShare).where(AlbumShare.share_key == share_key))


# --- the grants ---------------------------------------------------------------------------------


def grants_of_share_stmt(share_key: int) -> Select[*tuple[Any, ...]]:
    members = (
        select(func.count())
        .select_from(UserGroupMember)
        .where(UserGroupMember.group_key == ShareGrant.grantee_group_key)
        .correlate(ShareGrant)
        .scalar_subquery()
    )
    return (
        select(
            ShareGrant.grant_id,
            ShareGrant.grantee_user_key,
            UserGroup.group_id,
            UserGroup.name,
            case((ShareGrant.grantee_group_key.is_not(None), members)).label('n_members'),
            ShareGrant.role,
            ShareGrant.created_at,
        )
        .select_from(ShareGrant)
        .outerjoin(UserGroup, UserGroup.group_key == ShareGrant.grantee_group_key)
        .where(ShareGrant.share_key == share_key)
        .order_by(ShareGrant.grant_key)
        .limit(MAX_GRANTS)
    )


async def grants_of_share(session: AsyncSession, share_key: int) -> list[GrantRow]:
    """S4: the grants of a share in the order they were made (at most ``MAX_GRANTS``)."""
    rows = await session.execute(grants_of_share_stmt(share_key))
    return [GrantRow(*row) for row in rows]


async def grant_of_share(
    session: AsyncSession, share_key: int, grant_id: uuid.UUID
) -> GrantRow | None:
    """One grant of the share by its wire id, or ``None`` (a grant of another share is none of this one's)."""
    stmt = grants_of_share_stmt(share_key).where(ShareGrant.grant_id == grant_id)
    row = (await session.execute(stmt)).one_or_none()
    return None if row is None else GrantRow(*row)


async def put_grant(
    session: AsyncSession,
    project: uuid.UUID,
    share_key: int,
    *,
    user_key: int | None,
    group_key: int | None,
    role: str,
    created_by: int | None,
) -> GrantWrite:
    """Give a person or a group a role. A second grant to the same grantee changes the role and keeps the
    grant (one grant per share and grantee), so two owners' tabs at once end with one row."""
    constraint = _USER_GRANT_KEY if user_key is not None else _GROUP_GRANT_KEY
    # upsert kept as written: it answers whether the grant was created (xmax = 0), which upsert_distinct does not return
    stmt: Any = (
        pg_insert(ShareGrant)
        .values(
            project_id=project,
            share_key=share_key,
            grantee_user_key=user_key,
            grantee_group_key=group_key,
            role=role,
            created_by_user_key=created_by,
        )
        .on_conflict_do_update(constraint=constraint, set_={'role': role})
        .returning(ShareGrant.grant_id, literal_column('(xmax = 0)').label('created'))
    )
    row = (await session.execute(stmt)).one()
    return GrantWrite(row.grant_id, bool(row.created))


async def set_grant_role(
    session: AsyncSession, share_key: int, grant_id: uuid.UUID, role: str
) -> bool:
    """Change a grant's role; ``False`` when the share has no such grant."""
    result = await session.execute(
        update(ShareGrant)
        .where(ShareGrant.share_key == share_key, ShareGrant.grant_id == grant_id)
        .values(role=role)
    )
    return bool(rows_affected(result))


async def delete_grant(session: AsyncSession, share_key: int, grant_id: uuid.UUID) -> bool:
    """End a grant; ``False`` when the share has no such grant."""
    result = await session.execute(
        delete(ShareGrant).where(ShareGrant.share_key == share_key, ShareGrant.grant_id == grant_id)
    )
    return bool(rows_affected(result))


# --- leaving ------------------------------------------------------------------------------------


async def delete_direct_grant(session: AsyncSession, share_key: int, user_key: int) -> bool:
    """End the person's own grant; ``False`` when they held none."""
    result = await session.execute(
        delete(ShareGrant).where(
            ShareGrant.share_key == share_key, ShareGrant.grantee_user_key == user_key
        )
    )
    return bool(rows_affected(result))


def group_grant_exists_stmt(share_key: int, user_key: int) -> Select[*tuple[Any, ...]]:
    return (
        select(ShareGrant.grant_key)
        .join(UserGroupMember, UserGroupMember.group_key == ShareGrant.grantee_group_key)
        .where(ShareGrant.share_key == share_key, UserGroupMember.user_key == user_key)
        .limit(1)
    )


async def holds_group_grant(session: AsyncSession, share_key: int, user_key: int) -> bool:
    """Whether the person reaches the share through a group they are in (the group member rows are theirs)."""
    return (await session.execute(group_grant_exists_stmt(share_key, user_key))).first() is not None


async def put_exit(
    session: AsyncSession, project: uuid.UUID, share_key: int, user_key: int
) -> None:
    """Record that the person left the share they reached through a group: the group grant stops reaching
    them while they stay in the group, and a grant made to them later still does."""
    await session.execute(
        pg_insert(ShareGrantExit)
        .values(project_id=project, share_key=share_key, user_key=user_key)
        .on_conflict_do_nothing()
    )


# --- who added what -----------------------------------------------------------------------------

# The asked photos first, by the unique index of the image id, as one materialised set: left to itself the
# planner may merge-join the whole of ``photos`` against the album's members.
_REMOVABLE = (
    'WITH asked AS MATERIALIZED (SELECT p.photo_key, p.image_id FROM photos p '
    'WHERE p.project_id = :p AND p.image_id = ANY(:ids)) '
    'SELECT a.photo_key, a.image_id FROM asked a JOIN photo_state s ON s.photo_key = a.photo_key '
    "JOIN membership_state m ON m.entity_key = :album AND m.subject_kind = 'photo' "
    'AND m.subject_key = s.photo_key AND m.project_id = s.project_id '
    '{own}WHERE s.project_id = :p{rule}{mine}'
)
_OWN_JOIN = 'JOIN share_contributions c ON c.share_key = :share AND c.photo_key = s.photo_key '
_MINE = ' AND c.contributor_user_key = :user'


def removable_stmt(where_shared: Sequence[str], *, only_mine: bool) -> Any:
    """The members of the album among ``:ids`` that pass the share rule now and, for a contributor
    (``only_mine``), that the person added: the unique image index of ``photos`` first, then the primary keys
    of ``photo_state`` and ``membership_state``, and for a contributor the primary key of
    ``share_contributions``."""
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(
        _REMOVABLE.format(  # nosec B608  constant text; every value is bound
            own=_OWN_JOIN if only_mine else '', rule=rule, mine=_MINE if only_mine else ''
        )
    ).bindparams(bindparam('ids', type_=ARRAY(Uuid())))


async def removable_photos(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    album: int,
    share_key: int,
    user_key: int,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
    image_ids: Collection[uuid.UUID],
    only_mine: bool,
) -> dict[uuid.UUID, int]:
    """``{image id: photo key}`` of the photos among ``image_ids`` the person may take out of the album."""
    bound = {
        **params,
        'p': project,
        'album': album,
        'share': share_key,
        'user': user_key,
        'ids': list(image_ids),
    }
    rows = await session.execute(removable_stmt(where_shared, only_mine=only_mine), bound)
    return {r.image_id: int(r.photo_key) for r in rows}


async def forget_contributions(
    session: AsyncSession, share_key: int, photo_keys: Collection[int]
) -> None:
    """Drop who-added-it for photos that left the album, so a photo put back later is not credited to the
    person who first added it."""
    if not photo_keys:
        return
    keys = bindparam('keys', sorted(photo_keys), type_=_KEYS)
    await session.execute(
        delete(ShareContribution).where(
            ShareContribution.share_key == share_key, ShareContribution.photo_key == any_(keys)
        )
    )
