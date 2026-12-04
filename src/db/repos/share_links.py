"""The statements behind public links (chapter 15 INTERFACE section 4, statements S11 to S13, and the writes of a
link, its photos and its visitor sessions).

Every function takes a session inside a transaction the caller opened and never commits. The owner's side
(create, list, edit, rotate, revoke) runs inside the library's ``project_tx``; the visitor-side writes that
happen before a library is bound (accepting a password, the once-a-minute ``last_opened_at``) and the sweep run
inside the deployment transactions of ``src.services.sharing.credentials`` and ``src.services.periodic``.

* S11 a library's links, newest first (``ix_share_links_recent``); S12 the links of one album share
  (``ix_share_links_share``); a link by its wire id (``uq_share_links_link_id``).
* S13 the visitor sessions to delete: past their ``expires_at`` (``ix_share_link_sessions_expires``) and those of
  a revoked link.
* The photos a link serves now, counted under the share rule in one grouped read (``share_link_photos`` by the
  link, ``membership_state`` by the album, ``photo_state`` by its primary key); each count stops at a cap.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import (
    ARRAY,
    BigInteger,
    bindparam,
    delete,
    exists,
    func,
    insert,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.jobs import Job
from src.db.models.sharing import AlbumShare, ShareLink, ShareLinkPhoto, ShareLinkSession


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

PHOTO_CHUNK: Final = 500
"""Rows of ``share_link_photos`` one insert statement takes."""
_KEYS = ARRAY(BigInteger())


class LinkRow(NamedTuple):
    """One link as the owner reads it. It holds no key (only its hash is stored) and no password hash: whether a
    password is set is ``has_password``."""

    link_key: int
    link_id: uuid.UUID
    share_key: int | None
    album_entity_key: int | None
    target: str
    title: str | None
    slug: str | None
    has_password: bool
    is_key_link: bool
    expires_at: dt.datetime
    details: str
    allow_download: bool
    allow_upload: bool
    upload_max_files: int
    upload_max_bytes: int
    uploaded_files: int
    uploaded_bytes: int
    revoked_at: dt.datetime | None
    created_at: dt.datetime
    last_opened_at: dt.datetime | None
    password_hash: str | None


_COLUMNS = (
    ShareLink.link_key,
    ShareLink.link_id,
    ShareLink.share_key,
    AlbumShare.album_entity_key,
    ShareLink.target,
    ShareLink.title,
    ShareLink.slug,
    ShareLink.password_hash.is_not(None).label('has_password'),
    ShareLink.key_hash.is_not(None).label('is_key_link'),
    ShareLink.expires_at,
    ShareLink.details,
    ShareLink.allow_download,
    ShareLink.allow_upload,
    ShareLink.upload_max_files,
    ShareLink.upload_max_bytes,
    ShareLink.uploaded_files,
    ShareLink.uploaded_bytes,
    ShareLink.revoked_at,
    ShareLink.created_at,
    ShareLink.last_opened_at,
    ShareLink.password_hash,
)


def _links() -> Select[*tuple[Any, ...]]:
    """The link columns with the album of an album link (the share's own primary key)."""
    return (
        select(*_COLUMNS)
        .select_from(ShareLink)
        .outerjoin(AlbumShare, AlbumShare.share_key == ShareLink.share_key)
    )


# --- reads ------------------------------------------------------------------------------------------


def links_page_stmt(
    project: uuid.UUID, *, share_key: int | None, after: int | None, limit: int
) -> Select[*tuple[Any, ...]]:
    """S11 (a library's links, newest first) or S12 (one album share's): a keyset page by the link key."""
    stmt = _links().where(ShareLink.project_id == project)
    if share_key is not None:
        stmt = stmt.where(ShareLink.share_key == share_key)
    if after is not None:
        stmt = stmt.where(ShareLink.link_key < after)
    return stmt.order_by(ShareLink.link_key.desc()).limit(limit)


async def links_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    share_key: int | None,
    after: int | None,
    limit: int,
) -> list[LinkRow]:
    """S11 and S12: up to ``limit`` links of the library after the link key ``after``, newest first."""
    rows = await session.execute(
        links_page_stmt(project, share_key=share_key, after=after, limit=limit)
    )
    return [LinkRow._make(r) for r in rows]


def link_by_id_stmt(project: uuid.UUID, link_id: uuid.UUID) -> Select[*tuple[Any, ...]]:
    return _links().where(ShareLink.project_id == project, ShareLink.link_id == link_id)


async def link_by_id(
    session: AsyncSession, project: uuid.UUID, link_id: uuid.UUID
) -> LinkRow | None:
    """The link with this wire id in the library (``uq_share_links_link_id``)."""
    row = (await session.execute(link_by_id_stmt(project, link_id))).one_or_none()
    return None if row is None else LinkRow._make(row)


async def share_key_by_id(
    session: AsyncSession, project: uuid.UUID, share_id: uuid.UUID
) -> int | None:
    """The key of the album share with this wire id in the library (``uq_album_shares_share_id``)."""
    stmt = select(AlbumShare.share_key).where(
        AlbumShare.project_id == project, AlbumShare.share_id == share_id
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def title_of(session: AsyncSession, link_key: int) -> str | None:
    """A link's title by its primary key (the visitor's gate shows it once the link is open)."""
    stmt = select(ShareLink.title).where(ShareLink.link_key == link_key)
    return (await session.execute(stmt)).scalar_one_or_none()


async def media_photos(session: AsyncSession, keys: Sequence[int]) -> set[int]:
    """The keys among ``keys`` that are photos (not videos), one read by the primary key of ``photo_state``."""
    if not keys:
        return set()
    rows = await session.execute(
        text(
            'SELECT s.photo_key FROM photo_state s WHERE s.photo_key = ANY(:keys) '
            "AND s.media_kind = 'photo'"
        ).bindparams(bindparam('keys', type_=_KEYS)),
        {'keys': sorted(set(keys))},
    )
    return {int(r[0]) for r in rows}


def _rule(where_shared: Sequence[str]) -> str:
    return ''.join(f' AND {conjunct}' for conjunct in where_shared)


_PHOTO_COUNTS = (
    'SELECT l.link_key, count(*) AS n FROM share_link_photos l '
    'JOIN photo_state s ON s.photo_key = l.photo_key '
    'WHERE l.link_key = ANY(:links) AND s.project_id = :p{rule} GROUP BY l.link_key'
)
# each album counted up to :cap members that pass the rule, through the album's membership entries
_ALBUM_COUNTS = (
    'SELECT a.share_key, (SELECT count(*) FROM (SELECT 1 FROM membership_state m '
    'JOIN photo_state s ON s.photo_key = m.subject_key AND s.project_id = m.project_id '
    "WHERE m.entity_key = a.album_entity_key AND m.subject_kind = 'photo' "
    'AND m.project_id = :p{rule} LIMIT :cap) t) AS n '
    'FROM album_shares a WHERE a.share_key = ANY(:shares) AND a.project_id = :p'
)


def photo_counts_stmt(where_shared: Sequence[str]) -> Any:
    return text(_PHOTO_COUNTS.format(rule=_rule(where_shared))).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('links', type_=_KEYS)
    )


def album_counts_stmt(where_shared: Sequence[str]) -> Any:
    return text(_ALBUM_COUNTS.format(rule=_rule(where_shared))).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('shares', type_=_KEYS)
    )


async def photo_counts(
    session: AsyncSession,
    project: uuid.UUID,
    link_keys: Sequence[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    """The photos of each ``photos`` link that pass the share rule now (a link with none is absent)."""
    if not link_keys:
        return {}
    rows = await session.execute(
        photo_counts_stmt(where_shared), {**params, 'p': project, 'links': sorted(set(link_keys))}
    )
    return {int(r.link_key): int(r.n) for r in rows}


async def album_counts(
    session: AsyncSession,
    project: uuid.UUID,
    share_keys: Sequence[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
    cap: int,
) -> dict[int, int]:
    """The members of each album share's album that pass the share rule now, each counted up to ``cap``."""
    if not share_keys:
        return {}
    rows = await session.execute(
        album_counts_stmt(where_shared),
        {**params, 'p': project, 'shares': sorted(set(share_keys)), 'cap': cap},
    )
    return {int(r.share_key): int(r.n) for r in rows}


_STILL_SHARED = (
    'SELECT count(*) FROM photo_state s WHERE s.photo_key = ANY(:keys) AND s.project_id = :p{rule}'
)


def still_shared_stmt(where_shared: Sequence[str]) -> Any:
    return text(_STILL_SHARED.format(rule=_rule(where_shared))).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('keys', type_=_KEYS)
    )


async def still_shared(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> int:
    """How many of ``photo_keys`` pass the share rule now, in one set statement (the primary key of ``photo_state``)."""
    if not photo_keys:
        return 0
    stmt = still_shared_stmt(where_shared)
    return int(
        (
            await session.execute(stmt, {**params, 'p': project, 'keys': sorted(set(photo_keys))})
        ).scalar_one()
    )


def zips_made_stmt(
    project: uuid.UUID, link_id: uuid.UUID, since: dt.datetime
) -> Select[*tuple[Any, ...]]:
    """The ``share_zip`` jobs of one link started since ``since`` (``ix_jobs_project_recent`` by library,
    kind and time, then the link as the job's scope)."""
    return select(func.count()).where(
        Job.project_id == project,
        Job.kind == 'share_zip',
        Job.created_at >= since,
        Job.scope == str(link_id),
    )


def share_zip_files_stmt(
    project: uuid.UUID, before: dt.datetime | None
) -> Select[*tuple[Any, ...]]:
    """The jobs whose files a library may hold: with ``before``, the share zips finished before it (the window
    stops a week back: the owner's expiry tick has cleared that folder after 72 hours); without it, every share zip
    of the library, finished or not (an erasure). ``ix_jobs_project_recent``: library, kind, time."""
    stmt = select(Job.id).where(Job.project_id == project, Job.kind == 'share_zip')
    if before is not None:
        stmt = stmt.where(Job.finished_at < before, Job.created_at >= before - dt.timedelta(days=7))
    return stmt


async def share_zip_files(
    session: AsyncSession, project: uuid.UUID, *, before: dt.datetime | None
) -> list[uuid.UUID]:
    """The ids of the library's share zip jobs (their files are named by the id)."""
    return list((await session.execute(share_zip_files_stmt(project, before))).scalars())


async def zips_made(
    session: AsyncSession, project: uuid.UUID, link_id: uuid.UUID, since: dt.datetime
) -> int:
    return int((await session.execute(zips_made_stmt(project, link_id, since))).scalar_one())


# --- writes: a link and its photos ----------------------------------------------------------------------


async def ensure_album_share(
    session: AsyncSession,
    project: uuid.UUID,
    album_entity_key: int,
    *,
    details: str,
    allow_download: bool,
    created_by: int | None,
) -> int:
    """The album share of an album (``uq_album_shares_album``), made when the album has none: an album link
    belongs to its album's share, which holds no grant until the owner adds one."""
    made = await session.execute(
        pg_insert(AlbumShare)
        .values(
            project_id=project,
            album_entity_key=album_entity_key,
            details=details,
            allow_download=allow_download,
            created_by_user_key=created_by,
        )
        .on_conflict_do_nothing(index_elements=['project_id', 'album_entity_key'])
        .returning(AlbumShare.share_key)
    )
    key = made.scalar_one_or_none()
    if key is not None:
        return int(key)
    found = await session.execute(
        select(AlbumShare.share_key).where(
            AlbumShare.project_id == project, AlbumShare.album_entity_key == album_entity_key
        )
    )
    return int(found.scalar_one())


async def insert_link(
    session: AsyncSession, values: Mapping[str, Any]
) -> tuple[int, uuid.UUID] | None:
    """Add a link; ``(link_key, link_id)``, or ``None`` when its ``slug`` is taken (``uq_share_links_slug``)."""
    stmt = pg_insert(ShareLink).values(**values)
    if values.get('slug') is not None:
        stmt = stmt.on_conflict_do_nothing(index_elements=['slug'])
    row = (
        await session.execute(stmt.returning(ShareLink.link_key, ShareLink.link_id))
    ).one_or_none()
    return None if row is None else (int(row.link_key), row.link_id)


async def insert_link_photos(
    session: AsyncSession, project: uuid.UUID, link_key: int, photo_keys: Sequence[int]
) -> None:
    """The photos of a ``photos`` link in the order given (position 0, 1, ...), in chunks of one statement each."""
    for start in range(0, len(photo_keys), PHOTO_CHUNK):
        await session.execute(
            insert(ShareLinkPhoto).values(
                [
                    {
                        'link_key': link_key,
                        'photo_key': key,
                        'project_id': project,
                        'position': start + offset,
                    }
                    for offset, key in enumerate(photo_keys[start : start + PHOTO_CHUNK])
                ]
            )
        )


async def update_link(session: AsyncSession, link_key: int, values: Mapping[str, Any]) -> bool:
    """Change fields of a link that is not revoked; ``False`` when it is revoked or gone."""
    result = await session.execute(
        update(ShareLink)
        .where(ShareLink.link_key == link_key, ShareLink.revoked_at.is_(None))
        .values(**values)
    )
    return int(result.rowcount) == 1  # type: ignore[attr-defined]  # CursorResult of a DML statement


async def revoke_link(session: AsyncSession, link_key: int, now: dt.datetime) -> bool:
    """Revoke a link that is not revoked yet; ``False`` when it already is (the answer is the same)."""
    result = await session.execute(
        update(ShareLink)
        .where(ShareLink.link_key == link_key, ShareLink.revoked_at.is_(None))
        .values(revoked_at=now)
    )
    return int(result.rowcount) == 1  # type: ignore[attr-defined]  # CursorResult of a DML statement


# --- the visitor's side: before a library is bound ---------------------------------------------------------


def open_link_session_stmt(
    session_key: int, *, token_hash: bytes, expires_at: dt.datetime, now: dt.datetime
) -> Any:
    live = exists().where(
        ShareLink.link_key == ShareLinkSession.link_key,
        ShareLink.revoked_at.is_(None),
        ShareLink.expires_at > now,
    )
    return (
        update(ShareLinkSession)
        .where(
            ShareLinkSession.session_key == session_key,
            ShareLinkSession.state == 'gate',
            ShareLinkSession.expires_at > now,
            live,
        )
        .values(state='open', token_hash=token_hash, expires_at=expires_at)
    )


async def open_link_session(
    session: AsyncSession,
    session_key: int,
    *,
    token_hash: bytes,
    expires_at: dt.datetime,
    now: dt.datetime,
) -> bool:
    """Open a visitor session at the gate once its password was accepted, under a new token: the gate's
    token is replaced, so a token seen before the password is worth nothing after it. ``False`` when the
    session is no longer at the gate or its link was revoked or expired meanwhile."""
    result = await session.execute(
        open_link_session_stmt(session_key, token_hash=token_hash, expires_at=expires_at, now=now)
    )
    return int(result.rowcount) == 1  # type: ignore[attr-defined]  # CursorResult of a DML statement


async def set_guest_name(session: AsyncSession, session_key: int, name: str) -> bool:
    """Keep the guest's name on their session (the name their uploads are shown under)."""
    result = await session.execute(
        update(ShareLinkSession)
        .where(ShareLinkSession.session_key == session_key)
        .values(guest_name=name)
    )
    return int(result.rowcount) == 1  # type: ignore[attr-defined]  # CursorResult of a DML statement


def touch_link_stmt(link_key: int, now: dt.datetime, every: dt.timedelta) -> Any:
    return (
        update(ShareLink)
        .where(
            ShareLink.link_key == link_key,
            or_(ShareLink.last_opened_at.is_(None), ShareLink.last_opened_at <= now - every),
        )
        .values(last_opened_at=now)
    )


async def touch_link(
    session: AsyncSession, link_key: int, now: dt.datetime, every: dt.timedelta
) -> bool:
    """Write ``last_opened_at`` unless it was written within ``every``: a busy link is one write a minute, and
    two requests of one minute write once (the row's own value decides)."""
    result = await session.execute(touch_link_stmt(link_key, now, every))
    return int(result.rowcount) == 1  # type: ignore[attr-defined]  # CursorResult of a DML statement


# --- the sweep (S13) -------------------------------------------------------------------------------------


def delete_expired_sessions_stmt(now: dt.datetime, limit: int) -> Any:
    oldest = (
        select(ShareLinkSession.session_key)
        .where(ShareLinkSession.expires_at <= now)
        .order_by(ShareLinkSession.expires_at)
        .limit(limit)
    )
    return delete(ShareLinkSession).where(ShareLinkSession.session_key.in_(oldest))


def delete_revoked_link_sessions_stmt(limit: int) -> Any:
    stale = (
        select(ShareLinkSession.session_key)
        .join(ShareLink, ShareLink.link_key == ShareLinkSession.link_key)
        .where(ShareLink.revoked_at.is_not(None))
        .limit(limit)
    )
    return delete(ShareLinkSession).where(ShareLinkSession.session_key.in_(stale))


async def delete_expired_sessions(session: AsyncSession, now: dt.datetime, limit: int) -> int:
    """S13: up to ``limit`` visitor sessions past their ``expires_at`` (``ix_share_link_sessions_expires``)."""
    result = await session.execute(delete_expired_sessions_stmt(now, limit))
    return int(result.rowcount)  # type: ignore[attr-defined]  # CursorResult of a DML statement


async def delete_revoked_link_sessions(session: AsyncSession, limit: int) -> int:
    """S13: up to ``limit`` visitor sessions of a revoked link. A revoke deletes them in its own transaction and
    no session is made for a revoked link, so this only clears what a crash between the two could leave."""
    result = await session.execute(delete_revoked_link_sessions_stmt(limit))
    return int(result.rowcount)  # type: ignore[attr-defined]  # CursorResult of a DML statement


def delete_all_sessions_sync(session: Session) -> int:
    """Delete every visitor session (a restored database holds the sessions of another moment: a cookie
    issued after the backup names no session, and one before it names a stranger's). The caller's session is the
    restore's, past row-level security."""
    result = session.execute(delete(ShareLinkSession))
    return int(result.rowcount)  # type: ignore[attr-defined]  # CursorResult of a DML statement


__all__ = [
    'LinkRow',
    'album_counts',
    'delete_all_sessions_sync',
    'delete_expired_sessions',
    'delete_revoked_link_sessions',
    'ensure_album_share',
    'insert_link',
    'insert_link_photos',
    'link_by_id',
    'links_page',
    'media_photos',
    'open_link_session',
    'photo_counts',
    'revoke_link',
    'set_guest_name',
    'share_key_by_id',
    'still_shared',
    'touch_link',
    'update_link',
    'zips_made',
]
