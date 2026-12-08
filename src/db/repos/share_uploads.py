"""The statements behind uploads into a shared album (chapter 15 INTERFACE section 8, statement S16).

Every function takes a session inside a transaction the caller opened and never commits.

* The link's counters: :func:`reserve` is the counted ``UPDATE ... RETURNING`` that two uploads at once cannot both
  pass (a row lock on the link's primary key serialises them, and the second one re-reads the first one's counts);
  :func:`refund` gives back what an upload did not use.
* Who added a photo: :func:`add_contributions` writes ``share_contributions`` (the primary key of the table makes a
  second write of one photo a no-op); S16 is :func:`guests_of_link` (``ix_share_contributions_link``) and
  :func:`photo_keys_of_link`, the photos one link's guests added, a keyset page at a time.
* :func:`passing` answers which of some photos pass the share rule now, in one set statement over the primary key of
  ``photo_state``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import ARRAY, BigInteger, bindparam, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.sharing import AlbumShare, ShareContribution, ShareLink


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())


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
    """What a link may still take: its limits and what it holds now."""

    max_files: int
    max_bytes: int
    uploaded_files: int
    uploaded_bytes: int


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


def counters_stmt(project: uuid.UUID, link_key: int) -> Select[*tuple[Any, ...]]:
    return select(
        ShareLink.upload_max_files,
        ShareLink.upload_max_bytes,
        ShareLink.uploaded_files,
        ShareLink.uploaded_bytes,
    ).where(ShareLink.link_key == link_key, ShareLink.project_id == project)


async def counters(session: AsyncSession, project: uuid.UUID, link_key: int) -> Counters | None:
    """The limits and the counts of a link (its primary key), or ``None`` when it has none."""
    row = (await session.execute(counters_stmt(project, link_key))).one_or_none()
    return None if row is None else Counters(*row)


def reserve_stmt(project: uuid.UUID, link_key: int, files: int, nbytes: int) -> Any:
    """Add ``files`` and ``nbytes`` to the link's counts only while the link takes uploads, is not revoked and
    both stay within its limits: one statement, so the check and the write cannot be separated."""
    return (
        update(ShareLink)
        .where(
            ShareLink.link_key == link_key,
            ShareLink.project_id == project,
            ShareLink.allow_upload,
            ShareLink.revoked_at.is_(None),
            ShareLink.uploaded_files + files <= ShareLink.upload_max_files,
            ShareLink.uploaded_bytes + nbytes <= ShareLink.upload_max_bytes,
        )
        .values(
            uploaded_files=ShareLink.uploaded_files + files,
            uploaded_bytes=ShareLink.uploaded_bytes + nbytes,
        )
        .returning(ShareLink.link_key)
    )


async def reserve(
    session: AsyncSession, project: uuid.UUID, link_key: int, files: int, nbytes: int
) -> bool:
    """Count ``files`` and ``nbytes`` against the link; ``False`` when they do not fit and nothing was counted."""
    stmt = reserve_stmt(project, link_key, files, nbytes)
    return (await session.execute(stmt)).scalar_one_or_none() is not None


def refund_stmt(project: uuid.UUID, link_key: int, files: int, nbytes: int) -> Any:
    return (
        update(ShareLink)
        .where(ShareLink.link_key == link_key, ShareLink.project_id == project)
        .values(
            uploaded_files=func.greatest(ShareLink.uploaded_files - files, 0),
            uploaded_bytes=func.greatest(ShareLink.uploaded_bytes - nbytes, 0),
        )
    )


async def refund(
    session: AsyncSession, project: uuid.UUID, link_key: int, files: int, nbytes: int
) -> None:
    """Give back what an upload counted and did not use (a photo the ingest refused, an upload that failed)."""
    if files or nbytes:
        await session.execute(refund_stmt(project, link_key, files, nbytes))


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
