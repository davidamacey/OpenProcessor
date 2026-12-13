"""The statements of the share read path (chapter 15 INTERFACE section 4, S7 to S10, and the tiles they feed).

Every function takes a session inside the share's ``project_tx`` (read-only) and never commits. A page of an
album or of a partner's library is read by the one query builder (``src/services/library/query.py``); the
statements here are the ones that builder does not hold: a link's photos by position (S7), whether one photo is
in the share and shared now (S9), what an album share leaves out (S10), a partner's photos by month, and the
tiles of a page. Each takes the share rule as the conjuncts and values of ``SharedEligibility`` (``{rule}`` is
those conjuncts over ``photo_state s``, each led by ``AND``); every value is bound.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.queries.item_filter.scope import Binder
from src.db.queries.keyset import range_after
from src.db.queries.library_filter import summary_buckets_sql
from src.db.queries.library_filter.exclusions import (
    hidden_months_sql,
    rules_of,
    shared_left_out_keys_sql,
)
from src.db.queries.library_filter.visibility import summary_vis, visibility_clause
from src.domain.derived_keys import cache_key


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.domain.library_visibility import ActiveRule

_KEYS = ARRAY(BigInteger())


def _rule(where_shared: Sequence[str]) -> str:
    return ''.join(f' AND {conjunct}' for conjunct in where_shared)


# --- S7: a page of a link's photos by position ------------------------------------------------------
# The link's photos by ix_share_link_photos_position (link, position), each photo by the primary key of
# photo_state; the keyset is (position, photo_key).
_LINK_PAGE = (
    'SELECT l.photo_key, l.position FROM share_link_photos l '
    'JOIN photo_state s ON s.photo_key = l.photo_key '
    'WHERE l.link_key = :link AND s.project_id = :p{after}{rule} '
    'ORDER BY l.position, l.photo_key LIMIT :limit'
)
_LINK_AFTER = ' AND ' + range_after(
    [('l.position', ':after_position')], ('l.photo_key', ':after_key')
)
_LINK_COUNT = (
    'SELECT count(*) FROM (SELECT 1 FROM share_link_photos l '
    'JOIN photo_state s ON s.photo_key = l.photo_key '
    'WHERE l.link_key = :link AND s.project_id = :p{rule} LIMIT :cap) t'
)


def link_page_stmt(where_shared: Sequence[str], *, after: bool) -> Any:
    """S7: up to ``:limit`` photos of ``:link`` after ``(:after_position, :after_key)`` in the link's order."""
    return text(
        _LINK_PAGE.format(after=_LINK_AFTER if after else '', rule=_rule(where_shared))  # nosec B608  constant text; every value is bound
    )


def link_count_stmt(where_shared: Sequence[str]) -> Any:
    """The link's photos that pass the rule, counted up to ``:cap`` rows."""
    return text(_LINK_COUNT.format(rule=_rule(where_shared)))  # nosec B608  constant text; every value is bound


_READ_ONLY = text('SET TRANSACTION READ ONLY')


async def set_read_only(session: AsyncSession) -> None:
    """Make the rest of the transaction read-only: the database refuses a write, whatever a statement says."""
    await session.execute(_READ_ONLY)


async def link_page(
    session: AsyncSession,
    project: uuid.UUID,
    link: int,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
    after: tuple[int, int] | None,
    limit: int,
) -> list[tuple[int, int]]:
    """``(photo key, position)`` of the link's shared photos after ``after`` (position, photo key)."""
    bound: dict[str, Any] = {**params, 'p': project, 'link': link, 'limit': limit}
    if after is not None:
        bound.update(after_position=after[0], after_key=after[1])
    rows = await session.execute(link_page_stmt(where_shared, after=after is not None), bound)
    return [(int(r.photo_key), int(r.position)) for r in rows]


async def link_count(
    session: AsyncSession,
    project: uuid.UUID,
    link: int,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
    cap: int,
) -> int:
    """How many of the link's photos pass the rule, to ``cap`` rows."""
    bound = {**params, 'p': project, 'link': link, 'cap': cap}
    return int((await session.execute(link_count_stmt(where_shared), bound)).scalar_one())


# --- S9: is this photo in this share, and shared now ------------------------------------------------
# One photo by uq_photos_image_id, its state by the primary key; the join term names the share's membership by
# a primary key (membership_state, share_link_photos, album_shares) or none for a whole library.
_IN_ALBUM = (
    "JOIN membership_state m ON m.entity_key = :album AND m.subject_kind = 'photo' "
    'AND m.subject_key = s.photo_key AND m.project_id = s.project_id'
)
_IN_LINK = 'JOIN share_link_photos l ON l.link_key = :link AND l.photo_key = s.photo_key'
_IN_LINK_ALBUM = (
    'JOIN album_shares a ON a.share_key = :share '
    "JOIN membership_state m ON m.entity_key = a.album_entity_key AND m.subject_kind = 'photo' "
    'AND m.subject_key = s.photo_key AND m.project_id = s.project_id'
)
JOINS: Final = {'album': _IN_ALBUM, 'link': _IN_LINK, 'link_album': _IN_LINK_ALBUM, 'library': ''}
_PHOTO_IN_SHARE = (
    'SELECT p.photo_key FROM photos p JOIN photo_state s ON s.photo_key = p.photo_key {join} '
    'WHERE p.project_id = :p AND p.image_id = :image_id AND s.project_id = :p{rule}'
)


def photo_in_share_stmt(source: str, where_shared: Sequence[str]) -> Any:
    """S9 for one kind of source (a key of :data:`JOINS`)."""
    return text(
        _PHOTO_IN_SHARE.format(join=JOINS[source], rule=_rule(where_shared))  # nosec B608  constant text; every value is bound
    )


async def photo_in_share(
    session: AsyncSession,
    project: uuid.UUID,
    source: str,
    refs: Mapping[str, int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
    image_id: uuid.UUID,
) -> int | None:
    """The key of the photo ``image_id`` when it is in the share and passes the rule now, else ``None``."""
    bound = {**params, **refs, 'p': project, 'image_id': image_id}
    found = (await session.execute(photo_in_share_stmt(source, where_shared), bound)).first()
    return None if found is None else int(found.photo_key)


_PHOTOS_IN_ALBUM = (
    'SELECT s.photo_key FROM photo_state s {join} '
    'WHERE s.project_id = :p AND s.photo_key = ANY(:keys){rule}'
)


def photos_in_album_stmt(where_shared: Sequence[str]) -> Any:
    """S9 for a set of photos of an album share."""
    return text(
        _PHOTOS_IN_ALBUM.format(join=JOINS['album'], rule=_rule(where_shared))  # nosec B608  constant text; every value is bound
    ).bindparams(bindparam('keys', type_=_KEYS))


async def photos_in_album(
    session: AsyncSession,
    project: uuid.UUID,
    album: int,
    keys: Sequence[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """Which of ``keys`` are members of the album and pass the rule now: S9 for a set, by the primary keys
    of ``photo_state`` and ``membership_state``."""
    if not keys:
        return set()
    bound = {**params, 'album': album, 'p': project, 'keys': sorted(set(keys))}
    found = await session.execute(photos_in_album_stmt(where_shared), bound)
    return {int(k) for k in found.scalars()}


# --- the album behind a link --------------------------------------------------------------------------
_ALBUM_OF_SHARE = text('SELECT album_entity_key FROM album_shares WHERE share_key = :share')


async def album_of_share(session: AsyncSession, share: int) -> int | None:
    """The album an album share is of (its primary key)."""
    return (await session.execute(_ALBUM_OF_SHARE, {'share': share})).scalar_one_or_none()


# --- S10: what an album share leaves out ---------------------------------------------------------------
# Each member that fails the share rule, by the reason it fails first (shown, kept in, processed);
# the members first (a read of the album's index entries), then their states by the primary key of photo_state
# as one array condition, so the planner cannot start from the few photos that fail the rule and scan the library.
_NOT_SHARED = (
    'WITH members AS MATERIALIZED (SELECT m.subject_key FROM membership_state m '
    "WHERE m.entity_key = :album AND m.subject_kind = 'photo' AND m.project_id = :p) "
    "SELECT CASE WHEN NOT ({shown}) THEN 'not_shown' WHEN NOT ({kept}) THEN 'kept_out' "
    "WHEN NOT ({processed}) THEN 'unprocessed' END AS reason, count(*) AS n "
    'FROM photo_state s WHERE s.project_id = :p '
    'AND s.photo_key = ANY (ARRAY(SELECT subject_key FROM members)) '
    'AND NOT ({shared}) GROUP BY 1'
)


def not_shared_stmt(shown: str, kept: str, processed: str, shared: str) -> Any:
    """S10: the album's members the share rule leaves out, counted by reason; each argument is a test over ``s``."""
    return text(
        _NOT_SHARED.format(shown=shown, kept=kept, processed=processed, shared=shared)  # nosec B608  constant text; every value is bound
    )


# --- a partner's library by month -----------------------------------------------------------------------
# The month summary of the shown photos (``sum_timeline_now``, exact: it equals a ``GROUP BY`` of ``photo_state``)
# less, per month, the shown photos the share rule leaves out. Those are read as the library's own views read
# what a rule hides: from the photos the rule may cover (:func:`shared_left_out_keys_sql`), one primary-key probe
# of ``photo_state`` each, so the cost follows what the rule leaves out and never the size of the library.


def left_out_months_stmt(
    rules: Sequence[ActiveRule],
    scope: FilterScope,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """The statement counting, per month (the first day; ``0001-01-01`` for no date), the shown photos the share
    rule leaves out, and its bound values (the rule's own and the candidates')."""
    b = Binder(prefix='shl')
    candidates = shared_left_out_keys_sql(rules, scope, b)
    shared = ' AND '.join(where_shared) or 'TRUE'
    where = (visibility_clause('default'), f'NOT ({shared})')
    return text(hidden_months_sql(candidates, where)), {**params, **b.params}


async def months(
    session: AsyncSession,
    project: uuid.UUID,
    scope: FilterScope,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> dict[dt.date, int]:
    """The shared photos by month, newest month first (an undated photo is in the bucket ``UNDATED_BUCKET``)."""
    vis = summary_vis('default')
    assert vis is not None  # the default list is a visibility list the summary counts
    shown = await session.execute(
        text(summary_buckets_sql('vis')), {'sum_project': project, 'vis': list(vis)}
    )
    statement, bound = left_out_months_stmt(rules_of(scope), scope, where_shared, params)
    left = {bucket: int(n) for bucket, n in await session.execute(statement, bound)}
    counts = {bucket: int(n) - left.get(bucket, 0) for bucket, n in shown}
    return dict(sorted(((m, n) for m, n in counts.items() if n > 0), reverse=True))


# --- the tiles of a page --------------------------------------------------------------------------------
@dataclass(frozen=True)
class TileRow:
    photo_key: int
    image_id: uuid.UUID
    cache_key: str
    width: int
    height: int
    taken: dt.datetime | None
    town: str | None
    contributor: int | None
    guest_name: str | None
    contributed: bool
    """A ``share_contributions`` row exists for the photo in the share."""
    mine: bool
    """The photo was added by the person the transaction acts as."""
    media_kind: str = 'photo'
    duration_s: float | None = None
    """A video's length from its ``library_videos`` row; ``None`` for a photo."""


# A page of photos by the primary keys of photos and photo_state; the town by the primary key of
# photo_places; who added the photo by the primary key of share_contributions (the share is :share, or none).
_TILES = text(
    'SELECT s.photo_key, p.image_id, p.content_sha256, p.imohash, p.width, p.height, s.taken_local, '
    'pl.locality, '
    'c.contributor_user_key, c.guest_name, c.photo_key IS NOT NULL AS contributed, '
    'COALESCE(c.contributor_user_key = (SELECT op_scope_user()), false) AS mine, '
    's.media_kind, lv.duration_s '
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
    'LEFT JOIN library_videos lv ON lv.photo_key = s.photo_key '
    'LEFT JOIN photo_places pl ON pl.photo_key = s.photo_key '
    'LEFT JOIN share_contributions c ON c.share_key = :share AND c.photo_key = s.photo_key '
    'WHERE s.photo_key = ANY(:keys) AND s.project_id = :p'
).bindparams(bindparam('keys', type_=_KEYS))


async def tiles(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], share: int | None
) -> dict[int, TileRow]:
    """The tile facts of ``keys`` by key; ``share`` (an album share's key) names whose contributions to read."""
    if not keys:
        return {}
    rows = await session.execute(_TILES, {'keys': sorted(set(keys)), 'p': project, 'share': share})
    return {
        int(r.photo_key): TileRow(
            int(r.photo_key),
            r.image_id,
            cache_key(r.content_sha256, r.imohash),
            r.width,
            r.height,
            r.taken_local,
            r.locality,
            r.contributor_user_key,
            r.guest_name,
            r.contributed,
            r.mine,
            r.media_kind,
            r.duration_s,
        )
        for r in rows
    }


# --- what the person does with a photo ----------------------------------------------------------------
# One like per (share, photo, author): uq_share_activity_like. The author is the person the transaction acts as.
_LIKED_BY_ME = text(
    "SELECT EXISTS (SELECT 1 FROM share_activity WHERE share_key = :share AND kind = 'like' "
    'AND photo_key = :photo AND author_user_key = (SELECT op_scope_user()))'
)


async def liked_by_me(session: AsyncSession, share: int, photo: int) -> bool:
    """Whether the person the transaction acts as likes the photo in the album share."""
    return bool(
        (await session.execute(_LIKED_BY_ME, {'share': share, 'photo': photo})).scalar_one()
    )


# --- the plate text of a photo (a share whose owner turned plate text on) --------------------------------
# The text of the photo's boxes that were not rejected: ``items`` by its photo key, ``box_state`` by the unique
# (item, box). The library's region text is its plate text (a library marks every region's text as such).
PLATE_TEXTS_MAX: Final = 64
_PLATE_TEXTS = text(
    'SELECT bs.text FROM items it JOIN box_state bs ON bs.item_key = it.item_key '
    "WHERE it.photo_key = :photo AND bs.text IS NOT NULL AND bs.state <> 'rejected' "
    'ORDER BY bs.item_key, bs.ordinal LIMIT :cap'
)


async def plate_texts(session: AsyncSession, photo: int) -> list[str]:
    """The photo's stored plate text, in reading order, at most :data:`PLATE_TEXTS_MAX` readings."""
    rows = await session.execute(_PLATE_TEXTS, {'photo': photo, 'cap': PLATE_TEXTS_MAX})
    return [str(r.text) for r in rows]


# --- the name a photo came with ----------------------------------------------------------------------------
_FILE_NAME = text('SELECT source_identifier, storage_key FROM photos WHERE photo_key = :key')


async def file_name_parts(session: AsyncSession, photo: int) -> tuple[str | None, str]:
    """``(source_identifier, storage_key)`` of a photo by its primary key: what its own file name is made from."""
    row = (await session.execute(_FILE_NAME, {'key': photo})).one()
    return row.source_identifier, row.storage_key
