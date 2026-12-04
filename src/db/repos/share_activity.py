"""The activity of an album share: comments, likes and who added photos (chapter 15 INTERFACE section 4, S15).

Every function takes a session inside the share's ``project_tx`` and never commits. The writes (a comment, a like,
a delete) run in a transaction that may write; the reads run in the share's read-only one.

The list is two streams read by one order, newest first: the comments and likes of ``share_activity`` and the
"added photos" lines made at read time from ``share_contributions``, one per author and day. Every line is ordered
by ``(at, rank, tie)``: its time, then rank 1 for a comment or like and 0 for an added-photos line, then its
unique key (the activity key; the first photo's key for an added-photos line, whose groups never share a photo). The
cursor is the library's one keyset (:mod:`src.db.queries.keyset`) over those three values, so a page of each stream
is cut by the same row comparison and the two are merged by the service.

A line about a photo is read only while that photo is in the album and passes ``where_shared`` *now* (the share
read path's S9 conjuncts, each led by ``AND``, over ``photo_state s``): the test is one ``EXISTS`` over the
album's members, never a read per line. Index use: ``ix_share_activity_share`` for a share's comments and likes,
the primary keys of ``share_contributions``, ``photo_state`` and ``membership_state`` for the rest.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import text

from src.db.queries.keyset import SortKey, SortSpec, keyset_clause, order_terms, sort_spec
from src.db.repos import share_reads
from src.domain.derived_keys import cache_key


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SORT_ID: Final = 'share_activity'
_DESC: Final = 'desc'
_AT: Final = SortKey('a.created_at', 'timestamptz', _DESC)
_RANK: Final = 'bigint'

ACTIVITY_SORT: Final = sort_spec(
    SORT_ID,
    [_AT, SortKey('1::bigint', _RANK, _DESC)],
    tiebreak='a.activity_key',
    tiebreak_kind='bigint',
)
"""The order of the comments and likes: time, rank 1, activity key."""
ADDED_SORT: Final = sort_spec(
    SORT_ID,
    [SortKey('g.at', 'timestamptz', _DESC), SortKey('0::bigint', _RANK, _DESC)],
    tiebreak='g.tie',
    tiebreak_kind='bigint',
)
"""The order of the added-photos lines: time, rank 0, first photo key."""


class Written(NamedTuple):
    """The row a comment or a like became."""

    activity_key: int
    activity_id: uuid.UUID
    created_at: Any


class ActivityRow(NamedTuple):
    """One comment or like of a page, with the wire id of its photo and the keys of the cursor."""

    activity_id: uuid.UUID
    kind: str
    author: int | None
    body: str | None
    created_at: Any
    image_id: uuid.UUID | None
    cache_key: str | None
    keys: Mapping[str, Any]


class AddedRow(NamedTuple):
    """Photos one person (or guest) added on one day, with the newest of them as the picture."""

    author: int | None
    guest_name: str | None
    n_photos: int
    at: Any
    image_id: uuid.UUID
    cache_key: str
    keys: Mapping[str, Any]


# --- writes ---------------------------------------------------------------------------------------------

_INSERT_COMMENT = text(
    'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key, body) '
    "VALUES (:p, :share, :photo, 'comment', :me, :body) RETURNING activity_key, activity_id, created_at"
)
# One like per (share, photo, author): uq_share_activity_like, a partial unique index over an expression, so the
# conflict target repeats the expression and the predicate.
_INSERT_LIKE = text(
    'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key) '
    "VALUES (:p, :share, :photo, 'like', :me) "
    "ON CONFLICT (share_key, (coalesce(photo_key, 0)), author_user_key) WHERE kind = 'like' DO NOTHING "
    'RETURNING activity_key, activity_id, created_at'
)
_THE_LIKE = text(
    'SELECT activity_key, activity_id, created_at FROM share_activity '
    "WHERE share_key = :share AND kind = 'like' AND photo_key = :photo AND author_user_key = :me"
)
_DELETE = text(
    'DELETE FROM share_activity WHERE share_key = :share AND activity_id = :id '
    'AND (author_user_key = :me OR CAST(:owner AS boolean)) RETURNING activity_key'
)


async def insert_comment(
    session: AsyncSession,
    project: uuid.UUID,
    share: int,
    photo: int | None,
    author: int,
    body: str,
) -> Written:
    """Add a comment on the album (``photo`` ``None``) or on one of its photos."""
    row = (
        await session.execute(
            _INSERT_COMMENT,
            {'p': project, 'share': share, 'photo': photo, 'me': author, 'body': body},
        )
    ).one()
    return Written(*row)


async def insert_like(
    session: AsyncSession, project: uuid.UUID, share: int, photo: int, author: int
) -> tuple[Written, bool]:
    """Like a photo. A second like by the same person answers the first: ``(row, False)``."""
    bound = {'p': project, 'share': share, 'photo': photo, 'me': author}
    made = (await session.execute(_INSERT_LIKE, bound)).first()
    if made is not None:
        return Written(*made), True
    # The conflict means a like committed first (or this transaction wrote it): read it back.
    return Written(*(await session.execute(_THE_LIKE, bound)).one()), False


async def delete_activity(
    session: AsyncSession, share: int, activity_id: uuid.UUID, me: int, *, owner: bool
) -> bool:
    """Delete one line of the share's activity: the author's own, or any when ``owner``. ``False`` when there is
    no such line or it is not the person's to delete (the caller answers both the same way)."""
    found = await session.execute(
        _DELETE, {'share': share, 'id': activity_id, 'me': me, 'owner': owner}
    )
    return found.first() is not None


# --- S15: a page of the list ----------------------------------------------------------------------------

_ACTIVITY = (
    'SELECT a.activity_id, a.kind, a.author_user_key, a.body, a.created_at, p.image_id, '
    'p.content_sha256, p.imohash, {keys} '
    'FROM share_activity a LEFT JOIN photos p ON p.photo_key = a.photo_key '
    'WHERE a.share_key = :share AND a.project_id = :p{after} '
    'AND (a.photo_key IS NULL OR EXISTS (SELECT 1 FROM photo_state s {join} '
    'WHERE s.photo_key = a.photo_key AND s.project_id = :p{rule})) '
    'ORDER BY {order} LIMIT :limit'
)
# The contributions of the share that are shared now, grouped by author and day (UTC); the keyset is applied to
# the groups, so a page is cut after the aggregate.
_ADDED = (
    'WITH g AS (SELECT c.contributor_user_key AS author, c.guest_name AS guest, '
    "(c.created_at AT TIME ZONE 'UTC')::date AS day, count(*) AS n, max(c.created_at) AS at, "
    'min(c.photo_key) AS tie, (array_agg(p.image_id ORDER BY c.created_at DESC, c.photo_key DESC))[1] AS image_id, '
    '(array_agg(p.content_sha256 ORDER BY c.created_at DESC, c.photo_key DESC))[1] AS content_sha256, '
    '(array_agg(p.imohash ORDER BY c.created_at DESC, c.photo_key DESC))[1] AS imohash '
    'FROM share_contributions c JOIN photo_state s ON s.photo_key = c.photo_key '
    'JOIN photos p ON p.photo_key = c.photo_key {join} '
    'WHERE c.share_key = :share AND c.project_id = :p AND s.project_id = :p{rule} '
    "GROUP BY c.contributor_user_key, c.guest_name, (c.created_at AT TIME ZONE 'UTC')::date) "
    'SELECT g.author, g.guest, g.n, g.at, g.image_id, g.content_sha256, g.imohash, {keys} '
    'FROM g WHERE true{after} '
    'ORDER BY {order} LIMIT :limit'
)


def _rule(where_shared: Sequence[str]) -> str:
    return ''.join(f' AND {conjunct}' for conjunct in where_shared)


def _after(sort: SortSpec, state: Sequence[Any] | None) -> tuple[str, dict[str, Any]]:
    keyset = keyset_clause(sort, state)
    return (f' AND {keyset.sql}' if keyset.sql else ''), keyset.params


def activity_stmt(
    where_shared: Sequence[str], after: Sequence[Any] | None
) -> tuple[Any, dict[str, Any]]:
    """S15: up to ``:limit`` comments and likes of ``:share`` after the cursor ``after`` (typed key values)."""
    clause, params = _after(ACTIVITY_SORT, after)
    sql = _ACTIVITY.format(  # nosec B608  constant text; every value is bound
        keys=ACTIVITY_SORT.select_list(),
        after=clause,
        join=share_reads.JOINS['album'],
        rule=_rule(where_shared),
        order=order_terms(ACTIVITY_SORT, labelled=True),
    )
    return text(sql), params


def added_stmt(
    where_shared: Sequence[str], after: Sequence[Any] | None
) -> tuple[Any, dict[str, Any]]:
    """S15: up to ``:limit`` added-photos lines of ``:share`` after the cursor ``after``."""
    clause, params = _after(ADDED_SORT, after)
    sql = _ADDED.format(  # nosec B608  constant text; every value is bound
        keys=ADDED_SORT.select_list(),
        after=clause,
        join=share_reads.JOINS['album'],
        rule=_rule(where_shared),
        order=order_terms(ADDED_SORT, labelled=True),
    )
    return text(sql), params


def _keys(row: Any) -> dict[str, Any]:
    return {name: row._mapping[name] for name in ('k0', 'k1', 'k2')}


async def activity_page(
    session: AsyncSession,
    project: uuid.UUID,
    share: int,
    album: int,
    where_shared: Sequence[str],
    values: Mapping[str, Any],
    after: Sequence[Any] | None,
    limit: int,
) -> list[ActivityRow]:
    """Comments and likes of the share after ``after``, newest first, each about a photo only while shared now."""
    statement, keyset = activity_stmt(where_shared, after)
    bound = {**values, **keyset, 'p': project, 'share': share, 'album': album, 'limit': limit}
    rows = await session.execute(statement, bound)
    return [
        ActivityRow(
            r.activity_id,
            r.kind,
            r.author_user_key,
            r.body,
            r.created_at,
            r.image_id,
            None if r.image_id is None else cache_key(r.content_sha256, r.imohash),
            _keys(r),
        )
        for r in rows
    ]


async def added_page(
    session: AsyncSession,
    project: uuid.UUID,
    share: int,
    album: int,
    where_shared: Sequence[str],
    values: Mapping[str, Any],
    after: Sequence[Any] | None,
    limit: int,
) -> list[AddedRow]:
    """The added-photos lines of the share after ``after``, newest first: photos shared now only."""
    statement, keyset = added_stmt(where_shared, after)
    bound = {**values, **keyset, 'p': project, 'share': share, 'album': album, 'limit': limit}
    rows = await session.execute(statement, bound)
    return [
        AddedRow(
            r.author,
            r.guest,
            int(r.n),
            r.at,
            r.image_id,
            cache_key(r.content_sha256, r.imohash),
            _keys(r),
        )
        for r in rows
    ]
