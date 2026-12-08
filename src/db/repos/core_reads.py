"""The reads behind the core routes (``/search/*`` and ``/query/*``) on the ``core`` library.

Every function takes a session inside ``project_tx`` and writes the project predicate out as well as
relying on row security. A wire ``image_id`` becomes a ``photo_key`` once, through its unique
index; everything after that is read by set (``= ANY(:keys)``), never one statement per row.

The word search of ``/search/ocr`` ranks over the photo's search copy (``ix_photo_search_doc``,
GIN, read by ``op_photos_matching``) with ``ts_rank`` and the best-matching whole-photo line of each photo of the page is read
from ``text_lines`` through ``ix_text_lines_photo_key``
(https://www.postgresql.org/docs/18/textsearch-controls.html, "Ranking Search Results").
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.search_config import SEARCH_CONFIG
from src.domain.wire_ids import parse_wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

#: ``photo_key`` of a client identifier (``source_identifier``) or of a content id: the client's
#: own string wins over a 32-hex id that happens to be equal.
PHOTO_KEY_SQL = text(
    'SELECT photo_key FROM photos WHERE project_id = :project '
    'AND (source_identifier = :wire OR image_id = CAST(:content AS uuid)) '
    'ORDER BY coalesce(source_identifier = :wire, false) DESC, photo_key LIMIT 1'
)
PHOTOS_SQL = text(
    'SELECT photo_key, image_id, source_identifier, client_metadata, width, height, size_bytes, '
    'created_at, imohash, storage_key FROM photos '
    'WHERE project_id = :project AND photo_key = ANY(:keys)'
)
# A merged person is followed one step: the person the face names (``p0``) and the one it was merged into
# (``pm``) are joined by plain key equalities and the CASE picks one. Under row-level security a join
# qual of ``entity_key = coalesce(merged_into, entity_key)`` is not leakproof, cannot be an index
# condition below the policy, and read all of ``entity_state``
# (https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
FACES_SQL = text(
    'SELECT f.face_key, f.face_id, f.photo_key, f.bbox, f.det_score, '
    'CASE WHEN p0.merged_into IS NULL THEN e0.entity_id ELSE em.entity_id END AS person_id, '
    'CASE WHEN p0.merged_into IS NULL THEN p0.name ELSE pm.name END AS person_name FROM faces f '
    'LEFT JOIN face_state fs ON fs.face_key = f.face_key '
    'LEFT JOIN entity_state p0 ON p0.entity_key = fs.person_entity_key '
    'LEFT JOIN entity_state pm ON pm.entity_key = p0.merged_into '
    'LEFT JOIN entities e0 ON e0.entity_key = p0.entity_key '
    'LEFT JOIN entities em ON em.entity_key = pm.entity_key '
    'WHERE f.project_id = :project AND f.face_key = ANY(:keys)'
)
ITEMS_SQL = text(
    'SELECT s.item_key, s.photo_key, s.bbox, pc.name AS class_name FROM item_state s '
    'LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'WHERE s.project_id = :project AND s.item_key = ANY(:keys)'
)
CLASS_IDS_SQL = text(
    'SELECT class_id FROM project_classes WHERE project_id = :project AND name = ANY(:names) '
    'AND NOT deprecated AND merged_into IS NULL'
)
IMAGE_COUNTS_SQL = text(
    'SELECT '
    '(SELECT coalesce(array_agg(pc.name), ARRAY[]::text[]) FROM items i '
    ' JOIN item_state s ON s.item_key = i.item_key '
    ' LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    ' WHERE i.photo_key = :photo) AS item_classes, '
    '(SELECT count(*) FROM faces WHERE photo_key = :photo) AS faces, '
    '(SELECT count(*) FROM text_lines WHERE photo_key = :photo AND item_key IS NULL) AS text_lines'
)
STATS_SQL = text(
    'SELECT '
    '(SELECT coalesce(sum(n), 0)::bigint FROM sum_photos_now WHERE project_id = :project) AS photos, '
    '(SELECT count(*) FROM face_state WHERE project_id = :project) AS faces, '
    '(SELECT count(DISTINCT photo_key) FROM text_lines '
    ' WHERE project_id = :project AND item_key IS NULL) AS ocr_images'
)
STATS_CLASSES_SQL = text(
    'SELECT pc.name, sum(si.n)::bigint AS n FROM sum_items_now si '
    'LEFT JOIN project_classes pc ON pc.project_id = si.project_id AND pc.class_id = si.class_id '
    'WHERE si.project_id = :project GROUP BY pc.name'
)
_FUZZY = f"to_tsquery('{SEARCH_CONFIG}', CAST(:ocr_query AS text))"
_EXACT = f"phraseto_tsquery('{SEARCH_CONFIG}', CAST(:ocr_query AS text))"
_VISIBLE = 's.trashed_at IS NULL AND NOT s.hidden'
# The bound project's matches come from the definer function that reads ``ix_photo_search_doc`` (``@@`` is
# not leakproof, so under row-level security the index cannot serve it in this statement:
# ``schema_0024/definer_reads.py``); the copy and the state are then joined by key.
# ``:plates`` says whether text read on objects (a plate) may match and weigh in the rank; while it is false the
# document is read without it (``op_search_doc``, ``op_search_query``).
_MATCHES = 'CROSS JOIN LATERAL public.op_photos_matching(q.query, CAST(:plates AS boolean)) AS m(photo_key)'
_DOC = 'public.op_search_doc(ps.doc, CAST(:plates AS boolean))'


def _visible(view: Sequence[str]) -> str:
    return ' AND '.join([_VISIBLE, *view])


def _ocr_hits_sql(exact: bool, view: Sequence[str]) -> str:
    query = _EXACT if exact else _FUZZY
    return (
        f'SELECT ps.photo_key, ts_rank({_DOC}, q.query, 32)::float8 AS score '  # nosec B608  constants
        f'FROM (SELECT {query} AS query) q {_MATCHES} '
        'JOIN photo_search ps ON ps.photo_key = m.photo_key '
        'JOIN photo_state s ON s.photo_key = ps.photo_key '
        f'WHERE ps.project_id = :project AND {_visible(view)} '
        f'AND ts_rank({_DOC}, q.query, 32) >= :min_score '
        'ORDER BY score DESC, ps.photo_key DESC LIMIT :limit'
    )


def _ocr_total_sql(exact: bool, view: Sequence[str]) -> str:
    query = _EXACT if exact else _FUZZY
    return (
        'SELECT count(*) FROM (SELECT 1 '  # nosec B608  constants
        f'FROM (SELECT {query} AS query) q {_MATCHES} '
        'JOIN photo_search ps ON ps.photo_key = m.photo_key '
        'JOIN photo_state s ON s.photo_key = ps.photo_key '
        f'WHERE ps.project_id = :project AND {_visible(view)} '
        f'AND ts_rank({_DOC}, q.query, 32) >= :min_score LIMIT :cap) c'
    )


def _ocr_lines_sql(exact: bool) -> str:
    query = _EXACT if exact else _FUZZY
    # MATERIALIZED keeps the planner from inlining the vector into the match and the rank: one
    # ``to_tsvector`` per line, on the few lines of the page's photos only.
    return (
        'WITH lines AS MATERIALIZED ('  # nosec B608  constants
        'SELECT tl.photo_key, tl.text, tl.box_norm, tl.seq, '
        f"to_tsvector('{SEARCH_CONFIG}', tl.text) AS vec "
        'FROM text_lines tl '
        'WHERE tl.project_id = :project AND tl.photo_key = ANY(:keys) AND tl.item_key IS NULL) '
        'SELECT DISTINCT ON (l.photo_key) l.photo_key, l.text, l.box_norm '
        f'FROM lines l CROSS JOIN (SELECT {query} AS query) q '
        'WHERE l.vec @@ q.query '
        'ORDER BY l.photo_key, ts_rank(l.vec, q.query) DESC, l.seq'
    )


@dataclass(frozen=True)
class PhotoRow:
    """What a core answer says of one photo."""

    photo_key: int
    image_id: uuid.UUID
    source_identifier: str | None
    client_metadata: Any
    width: int
    height: int
    size_bytes: int
    created_at: Any
    imohash: bytes
    storage_key: str


@dataclass(frozen=True)
class FaceRow:
    face_key: int
    face_id: uuid.UUID
    photo_key: int
    bbox: list[float]
    det_score: float | None
    person_id: uuid.UUID | None
    person_name: str | None


@dataclass(frozen=True)
class ItemRow:
    item_key: int
    photo_key: int
    bbox: list[float]
    class_name: str | None


@dataclass(frozen=True)
class ImageCounts:
    """The rows one photo holds: its items' class names (one per item, ``None`` for an unclassed
    one), its faces and its whole-photo text lines."""

    item_classes: list[str | None]
    faces: int
    text_lines: int


@dataclass(frozen=True)
class OcrLine:
    photo_key: int
    text: str
    box_norm: list[float] | None


@dataclass(frozen=True)
class StatsCounts:
    photos: int
    faces: int
    ocr_images: int


def _content_id(wire: str) -> uuid.UUID | None:
    return parse_wire(wire)


async def photo_key_of(session: AsyncSession, project_id: uuid.UUID, wire_id: str) -> int | None:
    """The photo a core ``image_id`` names: the client's identifier first (``ix_photos_source_identifier``),
    else a 32-hex content id (``uq_photos_image_id``); ``None`` when neither holds."""
    row = await session.execute(
        PHOTO_KEY_SQL,
        {'project': project_id, 'wire': wire_id, 'content': _content_id(wire_id.lower())},
    )
    found = row.first()
    return None if found is None else int(found[0])


async def photos_by_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> dict[int, PhotoRow]:
    """The photos among ``keys`` (the primary key), by key."""
    if not keys:
        return {}
    rows = await session.execute(PHOTOS_SQL, {'project': project_id, 'keys': list(keys)})
    return {r.photo_key: PhotoRow(*r) for r in rows}


async def faces_by_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> dict[int, FaceRow]:
    """The faces among ``keys`` with the person each is assigned to (a merged person counts as the
    person it was merged into), by face key."""
    if not keys:
        return {}
    rows = await session.execute(FACES_SQL, {'project': project_id, 'keys': list(keys)})
    return {r.face_key: FaceRow(*r) for r in rows}


async def items_by_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> dict[int, ItemRow]:
    """The items among ``keys`` with their class name, by item key."""
    if not keys:
        return {}
    rows = await session.execute(ITEMS_SQL, {'project': project_id, 'keys': list(keys)})
    return {r.item_key: ItemRow(*r) for r in rows}


async def class_ids_of(
    session: AsyncSession, project_id: uuid.UUID, names: Sequence[str]
) -> list[int]:
    """The project's live class ids of these class names (``uq_project_classes_active_name``)."""
    if not names:
        return []
    rows = await session.execute(CLASS_IDS_SQL, {'project': project_id, 'names': list(names)})
    return [int(r[0]) for r in rows]


async def image_counts(session: AsyncSession, photo_key: int) -> ImageCounts:
    """What one photo holds, by the photo-key indexes of ``items``, ``faces`` and ``text_lines``."""
    row = (await session.execute(IMAGE_COUNTS_SQL, {'photo': photo_key})).one()
    return ImageCounts(list(row.item_classes), int(row.faces), int(row.text_lines))


def _left_out(left_out: str) -> str:
    """The photos of the project a view leaves out (``ViewFilter.left_out``: the photos each rule may
    cover through its own index, one ``photo_state`` probe each), materialised once as ``left_out``
    (PostgreSQL 18, 7.8.3 "Common Table Expression Materialization")."""
    return f'WITH left_out AS MATERIALIZED ({left_out}) '  # nosec B608  constant fragments; values are bound


def _left_out_stats_sql(left_out: str) -> str:
    return _left_out(left_out) + (  # nosec B608  constant fragments; values are bound
        'SELECT (SELECT count(*) FROM left_out) AS photos, '
        '(SELECT count(*) FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
        'JOIN left_out o ON o.photo_key = f.photo_key WHERE fs.project_id = :project) AS faces, '
        '(SELECT count(DISTINCT t.photo_key) FROM text_lines t JOIN left_out o ON o.photo_key = '
        't.photo_key WHERE t.project_id = :project AND t.item_key IS NULL) AS ocr_images'
    )


def _left_out_classes_sql(left_out: str) -> str:
    return _left_out(left_out) + (  # nosec B608  constant fragments; values are bound
        'SELECT pc.name, count(*)::bigint AS n FROM item_state i '
        'JOIN left_out o ON o.photo_key = i.photo_key '
        'LEFT JOIN project_classes pc ON pc.project_id = i.project_id AND pc.class_id = i.class_id '
        'WHERE i.project_id = :project GROUP BY pc.name'
    )


async def stats_counts(
    session: AsyncSession,
    project_id: uuid.UUID,
    left_out: str = '',
    view_params: Mapping[str, Any] | None = None,
) -> StatsCounts:
    """The project's photo, face and text-photo totals (summary view and index-only counts), less
    those of the photos ``left_out`` (``ViewFilter.left_out``, its values in ``view_params``) holds:
    the cost follows the photos a rule hides, never the library."""
    row = (await session.execute(STATS_SQL, {'project': project_id})).one()
    counts = StatsCounts(int(row.photos), int(row.faces), int(row.ocr_images))
    if not left_out:
        return counts
    gone = (
        await session.execute(
            text(_left_out_stats_sql(left_out)), {**(view_params or {}), 'project': project_id}
        )
    ).one()
    return StatsCounts(
        counts.photos - int(gone.photos),
        counts.faces - int(gone.faces),
        counts.ocr_images - int(gone.ocr_images),
    )


async def item_counts_by_class(
    session: AsyncSession,
    project_id: uuid.UUID,
    left_out: str = '',
    view_params: Mapping[str, Any] | None = None,
) -> dict[str | None, int]:
    """Items per class name (``None``: no class) from ``sum_items_now``, less the items on the photos
    ``left_out`` holds (``ix_item_state_photo_rank``)."""
    rows = await session.execute(STATS_CLASSES_SQL, {'project': project_id})
    counts = {r.name: int(r.n) for r in rows}
    if not left_out:
        return counts
    gone = await session.execute(
        text(_left_out_classes_sql(left_out)), {**(view_params or {}), 'project': project_id}
    )
    for r in gone:
        counts[r.name] = counts.get(r.name, 0) - int(r.n)
    return counts


async def ocr_hits(
    session: AsyncSession,
    project_id: uuid.UUID,
    query: str,
    *,
    exact: bool,
    min_score: float,
    limit: int,
    plates: bool,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[tuple[int, float]]:
    """The visible photos whose search copy matches ``query``, best ``ts_rank`` first (ties newest
    first), at most ``limit`` (``ix_photo_search_doc``); ``plates``: whether text read on objects may match
    (the library's plate reading is on); ``view`` are the library's exclusion
    conjuncts over ``photo_state s``."""
    rows = await session.execute(
        text(_ocr_hits_sql(exact, view)),
        {
            **(view_params or {}),
            'project': project_id,
            'ocr_query': query,
            'min_score': min_score,
            'plates': plates,
            'limit': limit,
        },
    )
    return [(int(r.photo_key), float(r.score)) for r in rows]


async def ocr_total(
    session: AsyncSession,
    project_id: uuid.UUID,
    query: str,
    *,
    exact: bool,
    min_score: float,
    cap: int,
    plates: bool,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> int:
    """How many visible photos match, counting at most ``cap``; ``view`` as :func:`ocr_hits`."""
    row = await session.execute(
        text(_ocr_total_sql(exact, view)),
        {
            **(view_params or {}),
            'project': project_id,
            'ocr_query': query,
            'min_score': min_score,
            'plates': plates,
            'cap': cap,
        },
    )
    return int(row.scalar_one())


async def ocr_best_lines(
    session: AsyncSession,
    project_id: uuid.UUID,
    query: str,
    *,
    exact: bool,
    photo_keys: Sequence[int],
) -> dict[int, OcrLine]:
    """The best-matching whole-photo line of each photo, by photo key."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        text(_ocr_lines_sql(exact)),
        {'project': project_id, 'ocr_query': query, 'keys': list(photo_keys)},
    )
    return {
        r.photo_key: OcrLine(r.photo_key, r.text, None if r.box_norm is None else list(r.box_norm))
        for r in rows
    }
