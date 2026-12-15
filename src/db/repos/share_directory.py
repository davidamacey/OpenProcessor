"""The lookups a share request makes before any share is bound, and the visitor session rows (chapter 15
INTERFACE section 4, statements S1 to S3 and S14, with S4 and the link-session writes).

Every function takes a session inside a deployment transaction of ``src.services.sharing.credentials`` (the
system actor) and never commits: a link, a visitor's cookie, an album share or a partner share is looked up
before anyone is bound to a library. Each lookup is by a unique key and returns the library's slug with it
(one join on the primary key of ``projects``), because a request binds a library by its slug.

* S1 a link by the SHA-256 of its key (``uq_share_links_key``) or by its slug (``uq_share_links_slug``).
* S2 a visitor session by the SHA-256 of its token (``uq_share_link_sessions_token``), with its link.
* S3 a person's shares: the candidates are the person's direct grants and the grants of their groups (the two
  partial indexes and ``ix_user_group_members_user``); each candidate is then judged by ``op_share_role``,
  the one place the grant rule is written, so this statement holds no second copy of it.
* S22 the people an album share reaches, a page of candidate keys at a time (:func:`grantees_of_share`), each
  judged by ``op_share_role``.
* S4 an album share by its wire id (``uq_album_shares_share_id``), S14 a partner share by its wire id
  (``uq_partner_shares_partner_id``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import (
    ARRAY,
    BigInteger,
    any_,
    bindparam,
    delete,
    func,
    insert,
    literal,
    select,
    true,
    union,
)

from src.db.models.accounts import ProjectMember, User
from src.db.models.projects import Project
from src.db.models.sharing import (
    AlbumShare,
    PartnerShare,
    ShareGrant,
    ShareLink,
    ShareLinkSession,
    UserGroupMember,
)
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.sharing import ShareRole


class LinkRecord(NamedTuple):
    """A link as the guard reads it. ``password_hash`` is for the gate (``share_links.password_hash``)."""

    link_key: int
    link_id: uuid.UUID
    project_id: uuid.UUID
    project_slug: str
    share_key: int | None
    target: str
    details: str
    allow_download: bool
    allow_upload: bool
    password_hash: str | None
    expires_at: dt.datetime
    revoked_at: dt.datetime | None
    include_plate_text: bool = False


class LinkSessionRecord(NamedTuple):
    """A visitor session with the link it belongs to (S2)."""

    session_key: int
    token_hash: bytes
    state: str
    guest_name: str | None
    session_expires_at: dt.datetime
    link: LinkRecord


class AlbumShareRecord(NamedTuple):
    share_key: int
    share_id: uuid.UUID
    project_id: uuid.UUID
    project_slug: str
    album_entity_key: int
    details: str
    allow_download: bool
    comments_enabled: bool
    include_plate_text: bool = False


class PartnerRecord(NamedTuple):
    partner_key: int
    partner_id: uuid.UUID
    project_id: uuid.UUID
    project_slug: str
    owner_user_key: int
    partner_user_key: int
    details: str
    allow_download: bool
    include_plate_text: bool = False


class SharedWithPerson(NamedTuple):
    """An album share a person may open and their role in it (S3)."""

    share: AlbumShareRecord
    role: str


_LINK_COLUMNS = (
    ShareLink.link_key,
    ShareLink.link_id,
    ShareLink.project_id,
    Project.slug.label('project_slug'),
    ShareLink.share_key,
    ShareLink.target,
    ShareLink.details,
    ShareLink.allow_download,
    ShareLink.allow_upload,
    ShareLink.password_hash,
    ShareLink.expires_at,
    ShareLink.revoked_at,
    ShareLink.include_plate_text,
)
_ALBUM_COLUMNS = (
    AlbumShare.share_key,
    AlbumShare.share_id,
    AlbumShare.project_id,
    Project.slug.label('project_slug'),
    AlbumShare.album_entity_key,
    AlbumShare.details,
    AlbumShare.allow_download,
    AlbumShare.comments_enabled,
    AlbumShare.include_plate_text,
)


def link_by_key_hash_stmt(key_hash: bytes) -> Select[*tuple[Any, ...]]:
    return (
        select(*_LINK_COLUMNS)
        .join(Project, Project.id == ShareLink.project_id)
        .where(ShareLink.key_hash == key_hash)
    )


def link_by_slug_stmt(slug: str) -> Select[*tuple[Any, ...]]:
    return (
        select(*_LINK_COLUMNS)
        .join(Project, Project.id == ShareLink.project_id)
        .where(ShareLink.slug == slug)
    )


def session_by_token_hash_stmt(token_hash: bytes) -> Select[*tuple[Any, ...]]:
    return (
        select(
            ShareLinkSession.session_key,
            ShareLinkSession.token_hash,
            ShareLinkSession.state,
            ShareLinkSession.guest_name,
            ShareLinkSession.expires_at.label('session_expires_at'),
            *_LINK_COLUMNS,
        )
        .join(ShareLink, ShareLink.link_key == ShareLinkSession.link_key)
        .join(Project, Project.id == ShareLink.project_id)
        .where(ShareLinkSession.token_hash == token_hash)
    )


def album_share_by_id_stmt(share_id: uuid.UUID) -> Select[*tuple[Any, ...]]:
    return (
        select(*_ALBUM_COLUMNS)
        .join(Project, Project.id == AlbumShare.project_id)
        .where(AlbumShare.share_id == share_id)
    )


def partner_by_id_stmt(partner_id: uuid.UUID) -> Select[*tuple[Any, ...]]:
    return (
        select(
            PartnerShare.partner_key,
            PartnerShare.partner_id,
            PartnerShare.project_id,
            Project.slug.label('project_slug'),
            PartnerShare.owner_user_key,
            PartnerShare.partner_user_key,
            PartnerShare.details,
            PartnerShare.allow_download,
            PartnerShare.include_plate_text,
        )
        .join(Project, Project.id == PartnerShare.project_id)
        .where(PartnerShare.partner_id == partner_id)
    )


def shares_of_person_stmt(
    user_key: int, *, after: int | None, limit: int
) -> Select[*tuple[Any, ...]]:
    """The candidates come from the grant indexes; ``op_share_role`` then judges each (an exit row, a
    disabled owner or person leave it out), so this statement holds no second copy of the grant rule."""
    candidates = union(
        select(ShareGrant.share_key).where(ShareGrant.grantee_user_key == user_key),
        select(ShareGrant.share_key)
        .join(UserGroupMember, UserGroupMember.group_key == ShareGrant.grantee_group_key)
        .where(UserGroupMember.user_key == user_key),
    ).subquery('candidates')
    judged = (
        select(
            func.op_share_role(AlbumShare.share_key, literal(user_key, BigInteger)).label('role')
        )
        .correlate(AlbumShare)
        .lateral('judged')
    )
    stmt = (
        select(*_ALBUM_COLUMNS, judged.c.role)
        .select_from(AlbumShare)
        .join(candidates, candidates.c.share_key == AlbumShare.share_key)
        .join(Project, Project.id == AlbumShare.project_id)
        .join(judged, true())
        .where(judged.c.role.is_not(None))
        .order_by(AlbumShare.share_key.desc())
        .limit(limit)
    )
    return stmt if after is None else stmt.where(AlbumShare.share_key < after)


async def link_by_key_hash(session: AsyncSession, key_hash: bytes) -> LinkRecord | None:
    """S1: the link whose key hashes to ``key_hash``."""
    row = (await session.execute(link_by_key_hash_stmt(key_hash))).one_or_none()
    return None if row is None else LinkRecord._make(row)


async def link_by_slug(session: AsyncSession, slug: str) -> LinkRecord | None:
    """S1: the link with this custom address."""
    row = (await session.execute(link_by_slug_stmt(slug))).one_or_none()
    return None if row is None else LinkRecord._make(row)


async def session_by_token_hash(
    session: AsyncSession, token_hash: bytes
) -> LinkSessionRecord | None:
    """S2: the visitor session whose token hashes to ``token_hash``, with its link."""
    row = (await session.execute(session_by_token_hash_stmt(token_hash))).one_or_none()
    if row is None:
        return None
    return LinkSessionRecord._make((*row[:5], LinkRecord._make(row[5:])))


async def album_share_by_id(session: AsyncSession, share_id: uuid.UUID) -> AlbumShareRecord | None:
    """S4: the album share with this wire id."""
    row = (await session.execute(album_share_by_id_stmt(share_id))).one_or_none()
    return None if row is None else AlbumShareRecord._make(row)


async def partner_by_id(session: AsyncSession, partner_id: uuid.UUID) -> PartnerRecord | None:
    """S14: the partner share with this wire id."""
    row = (await session.execute(partner_by_id_stmt(partner_id))).one_or_none()
    return None if row is None else PartnerRecord._make(row)


async def share_role(session: AsyncSession, share_key: int, user_key: int) -> ShareRole | None:
    """The role the person holds in the album share, or ``None``: the database's ``op_share_role``, which answers
    one of the three album roles."""
    stmt = select(func.op_share_role(literal(share_key, BigInteger), literal(user_key, BigInteger)))
    role: ShareRole | None = (await session.execute(stmt)).scalar_one_or_none()
    return role


def grantees_of_share_stmt(share_key: int, *, after: int, limit: int) -> Select[*tuple[Any, ...]]:
    """S22: ``limit`` candidates after the person key ``after``, in key order: the people the share's direct
    grants name and the members of the groups it names (``ix_share_grants_share``, then the grantee keys and
    ``pk_user_group_members``), each with the role ``op_share_role`` gives them in the share, ``NULL`` for a
    candidate the grant rule leaves out (an exit row, a person who is not active, a library whose owner is
    not). The cut is made before the rule is applied, so one page judges at most ``limit`` people."""
    candidates = union(
        select(ShareGrant.grantee_user_key.label('user_key')).where(
            ShareGrant.share_key == share_key, ShareGrant.grantee_user_key.is_not(None)
        ),
        select(UserGroupMember.user_key.label('user_key'))
        .join(ShareGrant, ShareGrant.grantee_group_key == UserGroupMember.group_key)
        .where(ShareGrant.share_key == share_key),
    ).subquery('candidates')
    page = (
        select(candidates.c.user_key)
        .where(candidates.c.user_key > after)
        .order_by(candidates.c.user_key)
        .limit(limit)
        .subquery('page')
    )
    return select(
        page.c.user_key,
        func.op_share_role(literal(share_key, BigInteger), page.c.user_key).label('role'),
    ).order_by(page.c.user_key)


async def grantees_of_share(
    session: AsyncSession, share_key: int, *, after: int, limit: int
) -> list[tuple[int, str | None]]:
    """S22: see :func:`grantees_of_share_stmt`; ``(person key, role or None)`` for each candidate of the page."""
    rows = await session.execute(grantees_of_share_stmt(share_key, after=after, limit=limit))
    return [(row[0], row[1]) for row in rows]


async def shares_of_person(
    session: AsyncSession, user_key: int, *, after: int | None, limit: int
) -> list[SharedWithPerson]:
    """S3: the album shares the person may open, newest first, at most ``limit`` after the share key
    ``after`` (keyset paging)."""
    rows = await session.execute(shares_of_person_stmt(user_key, after=after, limit=limit))
    return [SharedWithPerson(AlbumShareRecord._make(r[:-1]), r[-1]) for r in rows]


async def own_library(session: AsyncSession, user_key: int) -> uuid.UUID | None:
    """The first library (by id) the person owns: the one whose names a share's linked people carry."""
    stmt = (
        select(ProjectMember.project_id)
        .join(Project, Project.id == ProjectMember.project_id)
        .where(
            ProjectMember.user_key == user_key,
            ProjectMember.role == 'owner',
            Project.kind == 'library',
        )
        .order_by(ProjectMember.project_id)
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def lock_open_link(session: AsyncSession, link_key: int) -> bool:
    """Lock a link that is not revoked, so two sessions of it are made one after the other and a revoke
    cannot slip between the check and the insert. ``False`` when it is revoked or gone."""
    stmt = (
        select(ShareLink.link_key)
        .where(ShareLink.link_key == link_key, ShareLink.revoked_at.is_(None))
        .with_for_update()
    )
    return (await session.execute(stmt)).scalar_one_or_none() is not None


async def insert_link_session(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    link_key: int,
    token_hash: bytes,
    state: str,
    expires_at: dt.datetime,
) -> int:
    """Add a visitor session; the answer is its key."""
    result = await session.execute(
        insert(ShareLinkSession)
        .values(
            project_id=project_id,
            link_key=link_key,
            token_hash=token_hash,
            state=state,
            expires_at=expires_at,
        )
        .returning(ShareLinkSession.session_key)
    )
    return int(result.scalar_one())


async def trim_link_sessions(session: AsyncSession, link_key: int, keep: int) -> int:
    """Delete a link's oldest sessions beyond the newest ``keep``; the number deleted."""
    ranked = (
        select(
            ShareLinkSession.session_key,
            func.row_number().over(order_by=ShareLinkSession.session_key.desc()).label('rank'),
        )
        .where(ShareLinkSession.link_key == link_key)
        .subquery('ranked')
    )
    stale = select(ranked.c.session_key).where(ranked.c.rank > keep)
    result = await session.execute(
        delete(ShareLinkSession).where(ShareLinkSession.session_key.in_(stale))
    )
    return rows_affected(result)


async def delete_link_sessions(session: AsyncSession, link_key: int) -> int:
    """End every session of a link (a revoke, a password change, a rotated key); the number ended."""
    result = await session.execute(
        delete(ShareLinkSession).where(ShareLinkSession.link_key == link_key)
    )
    return rows_affected(result)


def display_names_stmt(user_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """The names of some people by the primary key of ``users``."""
    keys = bindparam('keys', sorted(set(user_keys)), type_=ARRAY(BigInteger()))
    return select(User.user_key, User.display_name).where(
        User.user_key == any_(keys), User.state != 'deleted'
    )


async def display_names(session: AsyncSession, user_keys: Sequence[int]) -> dict[int, str]:
    """The display names of some people by key, for the names a shared album shows next to a photo, an activity
    line or the album itself. A person who left (a tombstone) has none."""
    if not user_keys:
        return {}
    rows = await session.execute(display_names_stmt(user_keys))
    return {int(key): name for key, name in rows if name}
