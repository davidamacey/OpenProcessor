"""The statements behind uploads into a shared album (chapter 15 INTERFACE section 8, statement S16).

Every function takes a session inside a transaction the caller opened and never commits.

* What a link holds: ``share_links`` counts finished uploads only, an upload in progress holds its place with a row
  of ``share_upload_reservations``, which counts while it is younger than :data:`RESERVATION_MAX_S`, so a server
  that dies in between leaves nothing that lasts. :func:`reserve` locks the link's row (``FOR NO KEY UPDATE``) and
  then sums the live rows in a statement of its own, which in ``READ COMMITTED`` sees what was committed before it
  began: the second of two uploads at once waits for the first and sees its row
  (https://www.postgresql.org/docs/18/transaction-iso.html#XACT-READ-COMMITTED). :func:`settle` counts what was
  stored and removes the row; :func:`delete_stale_reservations` removes what a dead server left.
* Locks are taken in the order of a share's delete (the share, its links, their rows), so an upload and that delete
  may wait for one another, never both at once (no deadlock,
  https://www.postgresql.org/docs/18/explicit-locking.html#LOCKING-DEADLOCKS). Before it writes a contribution an
  upload takes the share's row itself (:func:`keep_share`): the row's foreign keys lock the share and the link in
  the order of their triggers' names, which is the order the constraints were created in and, after a restore from
  a dump, the link's first (https://www.postgresql.org/docs/18/trigger-definition.html).
* Who added a photo: :func:`add_contributions` writes ``share_contributions`` (the primary key of the table makes a
  second write of one photo a no-op); S16 is :func:`guests_of_link` (``ix_share_contributions_link``) and
  :func:`photo_keys_of_link`, the photos one link's guests added, a keyset page at a time.
* :func:`passing` answers which of some photos pass the share rule now, in one set statement over the primary key of
  ``photo_state``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import (
    ARRAY,
    BigInteger,
    and_,
    bindparam,
    delete,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.sharing import AlbumShare, ShareContribution, ShareLink, ShareUploadReservation
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

RESERVATION_MAX_S: Final = 7200
"""How long an upload in progress holds its places on a link: longer than any ingest of one request, so only a
server that died leaves a row this old."""


class LinkAlbum(NamedTuple):
    """The album a link takes uploads into: its share (wire id and key) and the album's entity key."""

    share_key: int
    share_id: uuid.UUID
    album_entity_key: int


class Guest(NamedTuple):
    """The photos one guest name added through a link."""

    guest_name: str | None
    n_photos: int
    last_at: dt.datetime


class Counters(NamedTuple):
    """What a link may still take: its limits, and what finished uploads and uploads in progress hold."""

    max_files: int
    max_bytes: int
    taken_files: int
    taken_bytes: int


def album_of_link_stmt(project: uuid.UUID, link_key: int) -> Select[*tuple[Any, ...]]:
    return (
        select(AlbumShare.share_key, AlbumShare.share_id, AlbumShare.album_entity_key)
        .join(ShareLink, ShareLink.share_key == AlbumShare.share_key)
        .where(ShareLink.link_key == link_key, ShareLink.project_id == project)
    )


async def album_of_link(
    session: AsyncSession, project: uuid.UUID, link_key: int
) -> LinkAlbum | None:
    """The album share of an album link (the primary keys of ``share_links`` and ``album_shares``)."""
    row = (await session.execute(album_of_link_stmt(project, link_key))).one_or_none()
    return None if row is None else LinkAlbum(*row)


def _live(project: uuid.UUID, link_key: int) -> tuple[Any, ...]:
    """The rows of a link's uploads in progress (``ix_share_upload_reservations_link``)."""
    return (
        ShareUploadReservation.link_key == link_key,
        ShareUploadReservation.project_id == project,
        ShareUploadReservation.created_at > _stale_at(),
    )


def _stale_at() -> Any:
    """A row made at or before this moment, by the database's clock, holds nothing."""
    return func.now() - dt.timedelta(seconds=RESERVATION_MAX_S)


def _held(column: Any) -> Any:
    return func.coalesce(func.sum(column), 0)


def counters_stmt(project: uuid.UUID, link_key: int) -> Select[*tuple[Any, ...]]:
    return (
        select(
            ShareLink.upload_max_files,
            ShareLink.upload_max_bytes,
            ShareLink.uploaded_files + _held(ShareUploadReservation.files),
            ShareLink.uploaded_bytes + _held(ShareUploadReservation.bytes),
        )
        .outerjoin(ShareUploadReservation, and_(*_live(project, link_key)))
        .where(ShareLink.link_key == link_key, ShareLink.project_id == project)
        .group_by(ShareLink.link_key)
    )


async def counters(session: AsyncSession, project: uuid.UUID, link_key: int) -> Counters | None:
    """The limits of a link and what is taken of them, or ``None`` when there is no such link."""
    row = (await session.execute(counters_stmt(project, link_key))).one_or_none()
    return None if row is None else Counters(*(int(value) for value in row))


def lock_link_stmt(project: uuid.UUID, link_key: int) -> Select[*tuple[Any, ...]]:
    """The link's limits and finished counts, its row locked, only while it takes uploads and is not revoked."""
    return (
        select(
            ShareLink.upload_max_files,
            ShareLink.upload_max_bytes,
            ShareLink.uploaded_files,
            ShareLink.uploaded_bytes,
        )
        .where(
            ShareLink.link_key == link_key,
            ShareLink.project_id == project,
            ShareLink.allow_upload,
            ShareLink.revoked_at.is_(None),
        )
        .with_for_update(key_share=True)
    )


def held_stmt(project: uuid.UUID, link_key: int) -> Select[*tuple[Any, ...]]:
    return select(_held(ShareUploadReservation.files), _held(ShareUploadReservation.bytes)).where(
        *_live(project, link_key)
    )


async def reserve(
    session: AsyncSession, project: uuid.UUID, link_key: int, files: int, nbytes: int
) -> int | None:
    """Hold ``files`` and ``nbytes`` on the link for an upload in progress: the reservation's key, or ``None``
    when they do not fit (or the link takes no uploads) and nothing was held."""
    link = (await session.execute(lock_link_stmt(project, link_key))).one_or_none()
    if link is None:
        return None
    # a statement of its own, after the lock: it sees the row of an upload that held the lock before this one
    held_files, held_bytes = (await session.execute(held_stmt(project, link_key))).one()
    max_files, max_bytes, done_files, done_bytes = link
    if done_files + held_files + files > max_files or done_bytes + held_bytes + nbytes > max_bytes:
        return None
    made = await session.execute(
        insert(ShareUploadReservation)
        .values(project_id=project, link_key=link_key, files=files, bytes=nbytes)
        .returning(ShareUploadReservation.reservation_key)
    )
    return int(made.scalar_one())


def add_uploaded_stmt(project: uuid.UUID, link_key: int, files: int, nbytes: int) -> Any:
    return (
        update(ShareLink)
        .where(ShareLink.link_key == link_key, ShareLink.project_id == project)
        .values(
            uploaded_files=ShareLink.uploaded_files + files,
            uploaded_bytes=ShareLink.uploaded_bytes + nbytes,
        )
    )


def release_stmt(project: uuid.UUID, reservation_key: int) -> Any:
    return delete(ShareUploadReservation).where(
        ShareUploadReservation.reservation_key == reservation_key,
        ShareUploadReservation.project_id == project,
    )


async def release(session: AsyncSession, project: uuid.UUID, reservation_key: int) -> None:
    await session.execute(release_stmt(project, reservation_key))


async def settle(
    session: AsyncSession,
    project: uuid.UUID,
    link_key: int,
    reservation_key: int,
    files: int,
    nbytes: int,
) -> None:
    """End an upload in progress: count the ``files`` and ``nbytes`` it stored (none for one that failed) and
    remove its reservation. The link's row first, as a delete of the share takes them."""
    if files:
        await session.execute(add_uploaded_stmt(project, link_key, files, nbytes))
    await release(session, project, reservation_key)


async def delete_stale_reservations(session: AsyncSession, limit: int) -> int:
    """Up to ``limit`` reservations that hold nothing any more (``ix_share_upload_reservations_created_at``)."""
    stale = (
        select(ShareUploadReservation.reservation_key)
        .where(ShareUploadReservation.created_at <= _stale_at())
        .order_by(ShareUploadReservation.created_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    result = await session.execute(
        delete(ShareUploadReservation).where(ShareUploadReservation.reservation_key.in_(stale))
    )
    return rows_affected(result)


def keep_share_stmt(project: uuid.UUID, share_key: int) -> Select[*tuple[Any, ...]]:
    return (
        select(AlbumShare.share_key)
        .where(AlbumShare.share_key == share_key, AlbumShare.project_id == project)
        .with_for_update(read=True, key_share=True)
    )


async def keep_share(session: AsyncSession, project: uuid.UUID, share_key: int) -> bool:
    """Whether the album is still shared. If it is, the share stays until this transaction ends: a delete of it
    waits."""
    row = await session.execute(keep_share_stmt(project, share_key))
    return row.one_or_none() is not None


async def add_contributions(
    session: AsyncSession,
    project: uuid.UUID,
    share_key: int,
    photo_keys: Collection[int],
    *,
    contributor: int | None,
    link_key: int | None,
    guest_name: str | None,
) -> None:
    """Record who added each photo (a person by key, or a link and the name its guest typed). A photo already
    recorded for the share keeps its first sender."""
    if not photo_keys:
        return
    rows = [
        {
            'share_key': share_key,
            'photo_key': key,
            'project_id': project,
            'contributor_user_key': contributor,
            'link_key': link_key,
            'guest_name': guest_name,
        }
        for key in sorted(photo_keys)
    ]
    await session.execute(
        pg_insert(ShareContribution)
        .values(rows)
        .on_conflict_do_nothing(index_elements=['share_key', 'photo_key'])
    )


_PASSING = 'SELECT s.photo_key FROM photo_state s WHERE s.photo_key = ANY(:keys) AND s.project_id = :p{rule}'


def passing_stmt(where_shared: Sequence[str]) -> Any:
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(_PASSING.format(rule=rule)).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('keys', type_=_KEYS)
    )


async def passing(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Collection[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """The photos among ``photo_keys`` that pass the share rule now (the primary key of ``photo_state``)."""
    if not photo_keys:
        return set()
    rows = await session.execute(
        passing_stmt(where_shared), {**params, 'p': project, 'keys': sorted(set(photo_keys))}
    )
    return {int(r[0]) for r in rows}


def guests_of_link_stmt(project: uuid.UUID, link_key: int, limit: int) -> Select[*tuple[Any, ...]]:
    return (
        select(
            ShareContribution.guest_name,
            func.count().label('n_photos'),
            func.max(ShareContribution.created_at).label('last_at'),
        )
        .where(ShareContribution.link_key == link_key, ShareContribution.project_id == project)
        .group_by(ShareContribution.guest_name)
        .order_by(func.max(ShareContribution.created_at).desc())
        .limit(limit)
    )


async def guests_of_link(
    session: AsyncSession, project: uuid.UUID, link_key: int, limit: int
) -> list[Guest]:
    """S16: what each guest name added through the link, the latest sender first
    (``ix_share_contributions_link``)."""
    rows = await session.execute(guests_of_link_stmt(project, link_key, limit))
    return [Guest(r.guest_name, int(r.n_photos), r.last_at) for r in rows]


def photo_keys_of_link_stmt(
    project: uuid.UUID, link_key: int, after: int, limit: int
) -> Select[*tuple[Any, ...]]:
    return (
        select(ShareContribution.photo_key)
        .where(
            ShareContribution.link_key == link_key,
            ShareContribution.project_id == project,
            ShareContribution.photo_key > after,
        )
        .order_by(ShareContribution.photo_key)
        .limit(limit)
    )


async def photo_keys_of_link(
    session: AsyncSession, project: uuid.UUID, link_key: int, after: int, limit: int
) -> list[int]:
    """S16: the photos the link's guests added, by photo key after ``after`` (``ix_share_contributions_link``)."""
    rows = await session.execute(photo_keys_of_link_stmt(project, link_key, after, limit))
    return [int(r[0]) for r in rows]
