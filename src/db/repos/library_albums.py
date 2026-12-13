"""Albums: their rows, the page of the album list, the members and their positions.

Every function takes a session inside ``project_tx`` and never commits. An album is an entity of kind
``album`` (``entity_state`` folds its title, description, cover and sort from claims); a photo in it is a
``membership_state`` row of subject kind ``photo`` whose ``position`` is the person's order. Reads are by
set or by keyset on an index: the list on ``ix_entity_state_list`` (project, kind, member count, key),
a member by the primary key of ``membership_state``, and the order of the members, their first, last and
neighbours on ``ix_membership_state_position`` (album, position, photo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.queries.cover_ready import COVER_READY
from src.db.queries.totals import scalar_in_budget
from src.db.repos.entity_words import title_match
from src.domain.derived_keys import cache_key
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
# The cover is the person's pick, else the album's first photo in the person's order that the
# library shows and that has a picture to show (a lateral probe of ix_membership_state_position, then the photo by its key); either
# only when the exclusion rules keep it in view ({pick_kept} and {kept}: empty, or their test of the
# photo by the primary key of photo_state).
_ROWS = """SELECT es.entity_key, e.entity_id, es.name, es.description, es.sort, es.member_count,
       es.revision, es.hidden, es.state, es.merged_into, COALESCE(cp.image_id, first.image_id) AS cover,
       CASE WHEN cp.photo_key IS NULL THEN first.content_sha256 ELSE cp.content_sha256 END AS cover_sha256,
       CASE WHEN cp.photo_key IS NULL THEN first.imohash ELSE cp.imohash END AS cover_imohash
FROM {source} es
JOIN entities e ON e.entity_key = es.entity_key
LEFT JOIN photos cp ON cp.photo_key = es.cover_photo_key{pick_kept}
LEFT JOIN LATERAL (
  SELECT p.image_id, p.content_sha256, p.imohash FROM membership_state m
  JOIN photo_state s ON s.photo_key = m.subject_key AND s.project_id = es.project_id
  JOIN photos p ON p.photo_key = m.subject_key
  WHERE m.entity_key = es.entity_key AND m.subject_kind = 'photo'
    AND s.trashed_at IS NULL AND NOT s.hidden AND {ready}{kept}
  ORDER BY m.position, m.subject_key LIMIT 1
) first ON true"""
_BY_KEYS = " WHERE es.entity_key = ANY(:keys) AND es.kind = 'album'"
# Each album's members the exclusion rules keep in view (the primary key of membership_state, then
# photo_state by its key); {kept} is their test.
_VISIBLE_MEMBERS = (
    'SELECT m.entity_key, count(*) AS n FROM membership_state m '
    'JOIN photo_state s ON s.photo_key = m.subject_key '
    "WHERE m.entity_key = ANY(CAST(:albums AS bigint[])) AND m.subject_kind = 'photo'{kept} "
    'GROUP BY m.entity_key'
)


def _rows_sql(source: str, view: Sequence[str]) -> str:
    if not view:
        return _ROWS.format(source=source, pick_kept='', kept='', ready=COVER_READY)
    tests = ' AND '.join(view)
    return _ROWS.format(
        source=source,
        pick_kept=(
            ' AND EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = cp.photo_key '  # nosec B608  constant fragments; values are bound
            f'AND {tests})'
        ),
        kept=f' AND {tests}',
        ready=COVER_READY,
    )


LIVE_ALBUMS = (
    "es.project_id = :project AND es.kind = 'album' AND es.merged_into IS NULL "
    "AND es.state = 'active' AND NOT es.hidden"
)
_PAGE_AFTER = (
    ' AND (es.member_count < :count OR (es.member_count = :count AND es.entity_key > :key))'
)

_MEMBERS = text(
    """SELECT subject_key, position FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND source = 'human'
  AND subject_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=_KEYS))
_MEMBER_PAGE = text(
    """SELECT subject_key FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND subject_key > :after
ORDER BY subject_key LIMIT :limit"""
)
# the first and the last member in the person's order (ix_membership_state_position, either way)
_ENDS = {
    'first': text(
        """SELECT position FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND position IS NOT NULL
  AND subject_key <> ALL(:moved)
ORDER BY position, subject_key LIMIT 1"""
    ),
    'last': text(
        """SELECT position FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND position IS NOT NULL
  AND subject_key <> ALL(:moved)
ORDER BY position DESC, subject_key DESC LIMIT 1"""
    ),
}
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
_NEXT = text(
    """SELECT position FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND position IS NOT NULL
  AND (position, subject_key) > (:position, :key) AND subject_key <> ALL(:moved)
ORDER BY position, subject_key LIMIT 1"""
)
# every positioned member in the person's order (ix_membership_state_position, no sort); a renumbering
# reads the whole album once, ints only
_IN_ORDER = text(
    """SELECT subject_key, position FROM membership_state
WHERE entity_key = :album AND subject_kind = 'photo' AND position IS NOT NULL
ORDER BY position, subject_key"""
)


@dataclass(frozen=True)
class AlbumRow:
    entity_key: int
    entity_id: str
    name: str | None
    description: str | None
    sort: str | None
    member_count: int
    revision: int
    hidden: bool
    state: str
    merged_into: int | None
    cover: str | None
    """The wire id of the cover photo, ``None`` for an empty album."""
    cover_key: str | None
    """The content cache key of the cover photo (``c=`` of its url), ``None`` for an empty album."""

    @property
    def visible(self) -> bool:
        return not self.hidden and self.state == 'active' and self.merged_into is None


def _row(r: Any) -> AlbumRow:
    return AlbumRow(
        r.entity_key,
        str(r.entity_id),
        r.name,
        r.description,
        r.sort,
        r.member_count,
        r.revision,
        r.hidden,
        r.state,
        r.merged_into,
        None if r.cover is None else to_wire(r.cover),
        None if r.cover is None else cache_key(r.cover_sha256, r.cover_imohash),
    )


async def album_rows(
    session: AsyncSession,
    keys: Sequence[int],
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> dict[int, AlbumRow]:
    """The albums among ``keys`` (an entity of another kind is absent); one read for the set. The
    cover is a photo ``view`` keeps (the exclusion rules' conjuncts over ``photo_state s``)."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    statement = text(_rows_sql('entity_state', view) + _BY_KEYS).bindparams(
        bindparam('keys', type_=_KEYS)
    )
    rows = await session.execute(statement, {**(view_params or {}), 'keys': wanted})
    return {r.entity_key: _row(r) for r in rows}


async def visible_member_counts(
    session: AsyncSession,
    albums: Sequence[int],
    view: Sequence[str],
    view_params: Mapping[str, Any],
) -> dict[int, int]:
    """Each album's members ``view`` keeps: its member count while an exclusion rule hides photos,
    in one grouped read. An album with none is absent."""
    if not albums:
        return {}
    kept = ''.join(f' AND {w}' for w in view)
    rows = await session.execute(
        text(_VISIBLE_MEMBERS.format(kept=kept)),
        {**view_params, 'albums': sorted(set(albums))},
    )
    return {int(r.entity_key): int(r.n) for r in rows}


def _listed(view: Sequence[str], *, hidden: bool, title: bool) -> str:
    """The conjuncts over ``es0`` that leave out of the album list an album a hide rule names
    (``:hidden_albums``, by ``uq_entities_entity_id``) and an album whose members ``view`` all hides
    (one probe of the primary key of ``membership_state`` until a member in view); an empty album
    stays, since it hides nothing. With ``title`` the albums whose title does not begin with the words of
    ``:title_q`` leave too (:func:`src.db.repos.entity_words.title_match`). Empty while no hide rule is
    enabled and no title is asked for."""
    parts = []
    if title:
        parts.append(f' AND {title_match("es0.entity_key", "es0.name")}')
    if hidden:
        parts.append(
            ' AND es0.entity_key NOT IN (SELECT xe.entity_key FROM entities xe '
            'WHERE xe.entity_id = ANY(CAST(:hidden_albums AS uuid[])))'
        )
    if view:
        parts.append(
            ' AND (es0.member_count = 0 OR EXISTS (SELECT 1 FROM membership_state vm '  # nosec B608  constant fragments; values are bound
            'JOIN photo_state s ON s.photo_key = vm.subject_key '
            "WHERE vm.entity_key = es0.entity_key AND vm.subject_kind = 'photo' "
            f'AND {" AND ".join(view)}))'
        )
    return ''.join(parts)


def album_page_sql(*, after: bool, view: Sequence[str], hidden: bool, title: bool = False) -> str:
    """The statement of one page of the album list (see :func:`album_page`)."""
    more = _PAGE_AFTER if after else ''
    inner = (
        f'(SELECT es0.* FROM entity_state es0 WHERE {LIVE_ALBUMS.replace("es.", "es0.")}{more.replace("es.", "es0.")}'  # nosec B608  constant fragments; values are bound
        f'{_listed(view, hidden=hidden, title=title)} ORDER BY es0.member_count DESC, es0.entity_key LIMIT :limit)'
    )
    return _rows_sql(inner, view) + ' ORDER BY es.member_count DESC, es.entity_key'  # nosec B608  constant fragments


def album_total_sql(*, view: Sequence[str], hidden: bool, title: bool = False) -> str:
    """The statement of the albums the list shows under a view, counted to ``:cap``."""
    return (
        f'SELECT count(*) FROM (SELECT 1 FROM entity_state es0 WHERE {LIVE_ALBUMS.replace("es.", "es0.")}'  # nosec B608  constant fragments; values are bound
        f'{_listed(view, hidden=hidden, title=title)} LIMIT :cap) c'
    )


async def album_page(
    session: AsyncSession,
    project: uuid.UUID,
    after: tuple[int, int] | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
    hidden_albums: Sequence[str] = (),
    title_q: str | None = None,
) -> list[AlbumRow]:
    """The live albums, most photos first then oldest key first (``ix_entity_state_list``), after the
    cursor's ``(member count, key)``; at most ``limit`` rows (the caller asks one more to know whether
    a page follows). Under a view the albums it leaves out (:func:`_listed`) are not read; the order
    stays the stored ``member_count``, since an order by the count in view would need every album's
    count before the first page. The cover is read for the page's rows only, among the photos
    ``view`` keeps. ``title_q`` (:func:`src.domain.title_words.title_prefix_query`) keeps only the albums
    whose title begins with its words."""
    params: dict[str, Any] = {**(view_params or {}), 'project': project, 'limit': limit}
    if title_q is not None:
        params['title_q'] = title_q
    if after is not None:
        params['count'], params['key'] = after
    if hidden_albums:
        params['hidden_albums'] = sorted(hidden_albums)
    sql = album_page_sql(
        after=after is not None, view=view, hidden=bool(hidden_albums), title=title_q is not None
    )
    return [_row(r) for r in await session.execute(text(sql), params)]


async def album_total(
    session: AsyncSession,
    project: uuid.UUID,
    view: Sequence[str],
    view_params: Mapping[str, Any],
    hidden_albums: Sequence[str],
    title_q: str | None = None,
) -> Total:
    """The albums the list shows under a view (and a title query), counted to the cap inside the budget."""
    params: dict[str, Any] = {**view_params, 'project': project, 'cap': TOTAL_CAP + 1}
    if title_q is not None:
        params['title_q'] = title_q
    if hidden_albums:
        params['hidden_albums'] = sorted(hidden_albums)
    statement = text(
        album_total_sql(view=view, hidden=bool(hidden_albums), title=title_q is not None)
    )
    counted = await scalar_in_budget(session, statement, params, COUNT_BUDGET_MS)
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


async def member_positions(
    session: AsyncSession, album: int, photo_keys: Sequence[int]
) -> dict[int, float | None]:
    """The photos among ``photo_keys`` a person put in the album, with their positions (the primary
    key of ``membership_state``)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(_MEMBERS, {'album': album, 'keys': wanted})
    return {r.subject_key: r.position for r in rows}


async def member_keys_after(session: AsyncSession, album: int, after: int, limit: int) -> list[int]:
    """Up to ``limit`` member photo keys above ``after``, ascending (the primary key): the walk of an
    album's delete."""
    rows = await session.execute(_MEMBER_PAGE, {'album': album, 'after': after, 'limit': limit})
    return [r.subject_key for r in rows]


async def end_position(
    session: AsyncSession, album: int, end: str, moved: Sequence[int] = ()
) -> float | None:
    """The position of the album's ``first`` or ``last`` member in the person's order, leaving out the
    photos ``moved``; ``None`` when no other member has one."""
    row = await session.execute(_ENDS[end], {'album': album, 'moved': sorted(set(moved))})
    return row.scalar_one_or_none()


async def position_after(
    session: AsyncSession,
    album: int,
    position: float,
    photo_key: int,
    moved: Sequence[int],
) -> float | None:
    """The position of the first member after ``(position, photo_key)`` in the person's order,
    leaving out the photos ``moved``; ``None`` when it is the last."""
    row = await session.execute(
        _NEXT,
        {'album': album, 'position': position, 'key': photo_key, 'moved': sorted(set(moved))},
    )
    return row.scalar_one_or_none()


async def members_in_order(session: AsyncSession, album: int) -> list[tuple[int, float]]:
    """Every member of the album that has a position, as ``(photo key, position)`` in the person's
    order. The whole album: only a renumbering reads it (one statement, ints only)."""
    rows = await session.execute(_IN_ORDER, {'album': album})
    return [(r.subject_key, r.position) for r in rows]
