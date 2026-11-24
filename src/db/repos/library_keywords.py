"""The keyword tree: its page, its counts and the photos under a keyword.

Every function takes a session inside ``project_tx`` and never commits. A keyword is an entity of
kind ``keyword``; its name, parent and path live in ``entity_state``. Reads are by set or by keyset
on an index: the page runs on ``uq_entity_state_keyword`` (project, parent, name), the counts and the
photo walks on the primary key of ``membership_state`` (entity, subject kind, photo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.repos.entities import lock_entities
from src.db.repos.photo_locks import lock_photos


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_COLUMNS = """es.entity_key, e.entity_id, es.name, es.name_key, es.parent_key, pe.entity_id AS parent_id,
       es.path, es.hidden, es.state, es.merged_into, e.analyser_id"""
_FROM = """FROM entity_state es
JOIN entities e ON e.entity_key = es.entity_key
LEFT JOIN entities pe ON pe.entity_key = es.parent_key"""

# the entity primary keys
_BY_KEYS = text(
    f"SELECT {_COLUMNS} {_FROM} WHERE es.entity_key = ANY(:keys) AND es.kind = 'keyword'"
).bindparams(bindparam('keys', type_=_KEYS))
# the subtree counts: the photos of the keyword and of every keyword under it, once each
# (UNION stops at a parent cycle; the membership primary key serves the join); {kept} is empty or the
# exclusion rules' test of the photo (the primary key of photo_state)
_COUNTS_SQL = """WITH RECURSIVE sub(root, entity_key) AS (
  SELECT k, k FROM unnest(CAST(:keys AS bigint[])) AS k
  UNION
  SELECT sub.root, es.entity_key FROM sub JOIN entity_state es ON es.parent_key = sub.entity_key
  WHERE es.kind = 'keyword'
)
SELECT sub.root, count(DISTINCT ms.subject_key) AS n
FROM sub JOIN membership_state ms
  ON ms.entity_key = sub.entity_key AND ms.subject_kind = 'photo'
{kept}GROUP BY sub.root"""
# uq_entity_state_keyword: an index-only existence probe of the active children
_CHILDREN = text(
    """SELECT 1 FROM entity_state
WHERE project_id = :p AND kind = 'keyword' AND parent_key = :key AND state = 'active' AND NOT hidden
LIMIT 1"""
)
# the photos of a set of keywords (the membership primary key per keyword, merged and sorted)
_PHOTOS_OF = text(
    """SELECT DISTINCT subject_key FROM membership_state
WHERE entity_key = ANY(:keys) AND subject_kind = 'photo' AND subject_key > :after
ORDER BY subject_key LIMIT :limit"""
).bindparams(bindparam('keys', type_=_KEYS))


@dataclass(frozen=True)
class KeywordRow:
    entity_key: int
    entity_id: str
    name: str | None
    name_key: str | None
    parent_key: int | None
    parent_id: str | None
    path: str | None
    hidden: bool
    state: str
    merged_into: int | None
    machine: bool
    """A machine made it (a keyword read from a file); a person's rename still overrides."""

    @property
    def visible(self) -> bool:
        return not self.hidden and self.state == 'active'


def _row(r: Any) -> KeywordRow:
    return KeywordRow(
        r.entity_key,
        str(r.entity_id),
        r.name,
        r.name_key,
        r.parent_key,
        None if r.parent_id is None else str(r.parent_id),
        r.path,
        r.hidden,
        r.state,
        r.merged_into,
        r.analyser_id is not None,
    )


async def keyword_rows(session: AsyncSession, keys: Sequence[int]) -> dict[int, KeywordRow]:
    """The keywords among ``keys`` (an entity of another kind is absent); one read for the set."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    return {r.entity_key: _row(r) for r in await session.execute(_BY_KEYS, {'keys': wanted})}


async def keyword_page(
    session: AsyncSession,
    project: uuid.UUID,
    after: tuple[int | None, str] | None,
    limit: int,
) -> list[KeywordRow]:
    """The visible keywords in index order (parent, name), top level last, after the cursor's
    (parent key, name key). The row past the page is read too (the caller asks ``limit + 1``)."""
    where = ''
    params: dict[str, Any] = {'p': project, 'limit': limit}
    if after is not None:
        parent, name_key = after
        params['nk'] = name_key
        if parent is None:
            where = 'AND es.parent_key IS NULL AND es.name_key > :nk'
        else:
            params['pk'] = parent
            where = 'AND (es.parent_key IS NULL OR (es.parent_key, es.name_key) > (:pk, :nk))'
    sql = (
        f"SELECT {_COLUMNS} {_FROM} WHERE es.project_id = :p AND es.kind = 'keyword' "
        f"AND es.state = 'active' AND NOT es.hidden {where} "
        'ORDER BY es.parent_key NULLS LAST, es.name_key LIMIT :limit'
    )
    return [_row(r) for r in await session.execute(text(sql), params)]


async def keyword_total(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    """The visible keywords, counted up to ``cap + 1`` (uq_entity_state_keyword)."""
    row = await session.execute(
        text(
            """SELECT count(*) FROM (SELECT 1 FROM entity_state
WHERE project_id = :p AND kind = 'keyword' AND state = 'active' AND NOT hidden LIMIT :n) c"""
        ),
        {'p': project, 'n': cap + 1},
    )
    return int(row.scalar_one())


async def subtree_counts(
    session: AsyncSession,
    keys: Sequence[int],
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> dict[int, int]:
    """Photos under each keyword, its subtree included and each photo once, among the photos
    ``view`` keeps (the exclusion rules' conjuncts over ``photo_state s``, by its primary key);
    absent means zero."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    kept = ''
    if view:
        kept = (
            'WHERE EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = ms.subject_key '  # nosec B608  constant fragments; values are bound
            f'AND {" AND ".join(view)}) '
        )
    statement = text(_COUNTS_SQL.format(kept=kept)).bindparams(bindparam('keys', type_=_KEYS))
    rows = await session.execute(statement, {**(view_params or {}), 'keys': wanted})
    return {r.root: int(r.n) for r in rows}


async def has_active_children(session: AsyncSession, project: uuid.UUID, key: int) -> bool:
    return (await session.execute(_CHILDREN, {'p': project, 'key': key})).first() is not None


async def photos_of_keywords(
    session: AsyncSession, keys: Sequence[int], after: int, limit: int
) -> list[int]:
    """The photos tagged with any of the keywords, ascending, past ``after``, each once."""
    rows = await session.execute(
        _PHOTOS_OF, {'keys': sorted(set(keys)), 'after': after, 'limit': limit}
    )
    return [r.subject_key for r in rows]


# the capture rows with keywords, past the mark (the primary key of photo_capture)
_READ_KEYWORDS = text(
    """SELECT photo_key, keywords_read FROM photo_capture
WHERE project_id = :p AND photo_key > :after AND keywords_read IS NOT NULL
ORDER BY photo_key LIMIT :limit"""
)
# the keyword edges of the photos the capture reader made (ix_entity_edges_subject)
_READER_EDGES = text(
    """SELECT ee.entity_key, ee.subject_key FROM entity_edges ee
JOIN analysers a ON a.analyser_id = ee.analyser_id AND a.kind = 'capture_parser'
JOIN entities e ON e.entity_key = ee.entity_key AND e.kind = 'keyword'
WHERE ee.project_id = :p AND ee.subject_kind = 'photo' AND ee.subject_key = ANY(:photos)"""
).bindparams(bindparam('photos', type_=_KEYS))
_DELETE_EDGES = text(
    """DELETE FROM entity_edges ee USING unnest(CAST(:entities AS bigint[]), CAST(:photos AS bigint[])) AS u(e, s)
WHERE ee.entity_key = u.e AND ee.subject_kind = 'photo' AND ee.subject_key = u.s
  AND ee.analyser_id IN (SELECT analyser_id FROM analysers WHERE kind = 'capture_parser')
RETURNING 1"""
)


async def read_keywords_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[tuple[int, list[str]]]:
    """The photos past ``after`` whose file carried keywords, with them, ascending."""
    rows = await session.execute(_READ_KEYWORDS, {'p': project, 'after': after, 'limit': limit})
    return [(r.photo_key, list(r.keywords_read)) for r in rows]


async def reader_edges(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> set[tuple[int, int]]:
    """(keyword, photo) pairs the capture reader's earlier runs left for these photos."""
    if not photo_keys:
        return set()
    rows = await session.execute(_READER_EDGES, {'p': project, 'photos': sorted(set(photo_keys))})
    return {(r.entity_key, r.subject_key) for r in rows}


async def delete_reader_edges(session: AsyncSession, pairs: Sequence[tuple[int, int]]) -> int:
    if not pairs:
        return 0
    result = await session.execute(
        _DELETE_EDGES, {'entities': [e for e, _p in pairs], 'photos': [p for _e, p in pairs]}
    )
    return len(result.all())


async def lock_for_refold(
    session: AsyncSession, entity_keys: Sequence[int], photo_keys: Sequence[int]
) -> None:
    """The keywords (rank 4) then the photos (rank 5), each ascending: what a writer of machine edges
    holds before :func:`~src.db.repos.gallery_state.store_memberships` refolds their pairs."""
    await lock_entities(session, entity_keys)
    await lock_photos(session, photo_keys)
