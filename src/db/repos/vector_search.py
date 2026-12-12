"""The SQL of a filtered vector search over one space's table (15a section 6.4, plan 15 section 7).

Every function takes a session already inside ``project_tx`` and reads under the project's row
security; the project predicate is written out as well. The filter is a predicate over alias ``s``:
an ``item_state`` predicate (:func:`src.db.queries.item_filter.item_filter_sql`) for an item space
(the space's table joined with ``item_state``) or a box space (joined with ``box_state`` and
``item_state``, rows keyed by ``box_key``), and a ``photo_state`` predicate (the conjuncts of
:func:`src.services.library.query.build`) for a frame space, whose rows are keyed by ``photo_key``,
so the library filter runs inside the vector search. A face space (the library's) is keyed by
``face_key``: its rows are ``face_state`` joined with ``faces`` and with ``photo_state`` of the face's
photo, never one in the trash; a hit's ``item_key`` is the ``face_key``. The query vector travels as pgvector text
(:func:`src.db.repos.vectors.vector_literal`). A table name reaches a statement only through
:func:`src.db.vector_names.checked_table`; values are always bound.

Three reads, picked by :func:`src.services.vector_index.paths.choose_path`:

* :func:`count_filtered`: how many subjects the filter keeps, capped (the path choice);
* :func:`search_exact`: the filtered rows read by their key and sorted by distance (a materialised
  step keeps the planner off the index order, so the answer is exact);
* :func:`search_indexed`: ``ORDER BY embedding <=> q LIMIT n``, so the space's VectorChord ``vchordrq``
  index serves it, with ``vchordrq.probes``, ``vchordrq.epsilon`` and ``vchordrq.prefilter`` set for the
  transaction (:func:`apply_scan_settings`; https://vchord.pgsty.com/docs/vchord/usage/indexing/,
  .../usage/filtering/). Plain, the filter is a join applied to the scan's rows; prefiltered, it is an
  ``EXISTS (... OFFSET 0)`` subplan on the vector table's scan (``OFFSET 0`` keeps the planner from turning
  it into a join), which vchordrq evaluates before it reranks a candidate.

:func:`index_lists` reads the list count of the space's index from the catalogue (the options text the
build wrote), so the probes always match the index that is there, also while a rebuild swaps it.

The distance is cosine (``halfvec_cosine_ops``); a score is ``1 - distance``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from sqlalchemy import text

from src.db.vector_ddl import SCHEMA
from src.db.vector_names import checked_table, index_name
from src.domain.derived_keys import cache_key
from src.domain.embedding_spaces import Target
from src.domain.item_geometry import crop_revision


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ScanSettings:
    """The ``vchordrq.*`` settings of one index search (set for the transaction)."""

    probes: int
    epsilon: float
    prefilter: bool


SCAN_SETTINGS_SQL = (
    "SELECT set_config('vchordrq.probes', :probes, true), "
    "set_config('vchordrq.epsilon', :epsilon, true), "
    "set_config('vchordrq.prefilter', :prefilter, true)"
)
INDEX_LISTS_SQL = (
    "SELECT substring(array_to_string(c.reloptions, ' ') from 'lists = \\[([0-9]+)\\]') "
    'FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid '
    'WHERE c.oid = to_regclass(:index) AND i.indisvalid'
)


_ITEM_FROM = 'item_state s'
_BOX_FROM = 'box_state bs JOIN item_state s ON s.item_key = bs.item_key'
_FRAME_FROM = 'photo_state s'
# a face is searched where its photo is not in the trash; ``ps`` is a photo_state alias a filter may use. The
# face and the photo are the subject's project's (row security admits no other), said in the join so the
# planner carries ``:search_project`` to them (an implied equality): a hash join then reads the project's
# ``faces`` by ``ix_faces_project_key`` instead of every library's faces in sequence
_FACE_FROM = (
    'face_state s JOIN faces fc ON fc.face_key = s.face_key AND fc.project_id = s.project_id '
    'JOIN photo_state ps ON ps.photo_key = fc.photo_key AND ps.project_id = s.project_id '
    'AND ps.trashed_at IS NULL'
)
# a video frame is searched where its video is not in the trash; ``ps`` is the video's ``photo_state`` row
_VIDEO_FRAME_FROM = (
    'video_frames s JOIN photo_state ps ON ps.photo_key = s.photo_key AND ps.trashed_at IS NULL'
)
# a video track is searched where its video is not in the trash, the same way
_VIDEO_TRACK_FROM = 'video_object_tracks s JOIN photo_state ps ON ps.photo_key = s.photo_key AND ps.trashed_at IS NULL'
_PROJECT = 's.project_id = :search_project'
"""The filter binds ``:flt_project`` too (the serving-partition probe of ``cluster_uids`` reads it), so
every statement of a filtered search binds both names to the one project."""


@dataclass(frozen=True)
class Hit:
    """One ranked subject: the item it belongs to (in a frame space the photo: ``item_key`` holds
    its ``photo_key``; in a video-frame space the sampled frame: ``item_key`` holds its ``video_frame_key``; in a
    video-track space the object track: ``item_key`` holds its ``track_key``), its cosine distance and, in a box space, the box that matched and whether its
    vector was made from an older region revision."""

    item_key: int
    distance: float
    box_id: str | None = None
    stale: bool | None = None

    @property
    def score(self) -> float:
        return 1.0 - self.distance


class Reader(Protocol):
    """The shape :func:`search_exact` and :func:`search_indexed` share."""

    async def __call__(
        self,
        session: AsyncSession,
        project_id: uuid.UUID,
        *,
        target: Target,
        table: str,
        vector: str,
        where: str,
        params: Mapping[str, object],
        excluded_key: int | None,
        limit: int,
    ) -> list[Hit]: ...


@dataclass(frozen=True)
class Subject:
    """What a ``crop_id`` (and a ``box_id``) names: the keys a stored vector is read by."""

    item_key: int
    box_key: int | None
    cache_key: str
    """The content cache key of the item's photo (``c=`` of its served urls)."""
    revision: int
    """The digest of the item's box (``v=`` of its served crop url)."""


def _from(target: Target) -> tuple[str, str]:
    """The ``FROM`` clause of a target's subjects and the column of the table's ``subject_key``."""
    if target is Target.ITEM:
        return _ITEM_FROM, 's.item_key'
    if target is Target.BOX:
        return _BOX_FROM, 'bs.box_key'
    if target is Target.FRAME:
        return _FRAME_FROM, 's.photo_key'
    if target is Target.FACE:
        return _FACE_FROM, 's.face_key'
    if target is Target.VIDEO_FRAME:
        return _VIDEO_FRAME_FROM, 's.video_frame_key'
    if target is Target.VIDEO_TRACK:
        return _VIDEO_TRACK_FROM, 's.track_key'
    msg = (
        'a search reads an item, a box, a frame, a face, a video-frame or a video-track space, '
        f'not {target.value}'
    )
    raise ValueError(msg)


def _universe(source: str) -> str:
    """What the unembedded count walks: every in-scope item of a box space (its ``FROM`` joins boxes
    to items), else the target's own ``FROM``."""
    return _ITEM_FROM if source == _BOX_FROM else source


def _where(where: str, exclude: str | None) -> str:
    parts = [_PROJECT, where]
    if exclude:
        parts.append(exclude)
    return ' AND '.join(p for p in parts if p)


def _exclusion(target: Target, *, excluded_key: int | None) -> tuple[str | None, dict[str, Any]]:
    """Drop the query's own subject: the item (item space), the photo (frame space) or the query box
    (box space)."""
    if excluded_key is None:
        return None, {}
    column = _from(target)[1]
    return f'{column} <> :search_excluded', {'search_excluded': excluded_key}


async def count_filtered(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    where: str,
    params: Mapping[str, object],
    cap: int,
) -> int:
    """How many subjects of ``target`` the filter keeps that have a vector in ``table``, counting
    at most ``cap`` (a ``LIMIT`` inside the count, so a large scope is not counted in full).

    The vector is tested by a scalar subquery on the vector table's primary key (``subject_key``)
    rather than by ``EXISTS``: an ``EXISTS`` is joined, and the planner joins it by a hash over a
    sequential scan of the vector table, whose rows hold the vector inline (about 2.7 kB: a project of
    76,000 items reads its 200 MB to answer one number, every two minutes in the cluster refresh and
    on every photo search). A scalar subquery stays a filter: one probe of the key index per
    candidate. The table is read under row security whose policy tests ``project_id``, so the probe is
    index-only only because the key carries that column (``PRIMARY KEY (subject_key) INCLUDE
    (project_id)``, revision 0057); it then reads the heap only for the pages the visibility map does
    not cover (PostgreSQL 18 docs: "Subquery Expressions", "Index-Only Scans and Covering Indexes")."""
    source, subject = _from(target)
    vec = checked_table(table)
    row = await session.execute(
        text(
            'SELECT count(*) FROM (SELECT 1 '  # nosec B608  validated name, bound values
            f'FROM {source} WHERE {_where(where, None)} '
            f'AND (SELECT true FROM {vec} v WHERE v.subject_key = {subject}) IS NOT NULL '
            'LIMIT :search_cap) c'
        ),
        {**params, 'search_project': project_id, 'flt_project': project_id, 'search_cap': cap},
    )
    return int(row.scalar_one())


def _face_absent(vec: str) -> str:
    """The face has no vector, as a scalar subquery tested for ``NULL`` rather than ``NOT EXISTS``.

    ``face_state`` is a table shared by every project, so the planner cannot know that the project's
    rows are the ones the vector table holds: it takes the anti join of a ``NOT EXISTS`` to keep about
    95% of the project's faces and hashes ``faces`` in full for the join that follows. A scalar
    subquery is not made into a join; it stays a filter on the ``face_state`` scan (one primary-key
    probe of the vector table per row, the cost the anti join pays too) and is estimated as a rare
    match, so ``faces`` and ``photo_state`` are reached by primary key from the project's
    ``face_state`` rows and the ``LIMIT`` ends the scan at the cap. ``subject_key`` is the vector
    table's primary key, so the subquery returns at most one row and the answer equals the
    ``NOT EXISTS`` one (PostgreSQL 18 docs: "Subquery Expressions", "Row Estimation Examples",
    "Planner Statistics" in the "Performance Tips" chapter)."""
    return f'(SELECT true FROM {vec} v WHERE v.subject_key = s.face_key) IS NULL'  # nosec B608  validated name


async def count_unembedded(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    where: str,
    params: Mapping[str, object],
    cap: int,
) -> int:
    """The in-scope items the space cannot search, counting at most ``cap``: an item space's items
    with no vector in ``table``, a box space's items with no box that has one (an item with no box at
    all is among them: the page says why it is empty, whatever the reason); a frame space's
    photos with no vector in ``table``, a face space's faces with none."""
    source, subject = _from(target)  # refuses a target with no search
    vec = checked_table(table)
    if target is Target.BOX:
        absent = (
            'NOT EXISTS (SELECT 1 FROM box_state bs JOIN '  # nosec B608  validated name
            f'{vec} v ON v.subject_key = bs.box_key WHERE bs.item_key = s.item_key)'
        )
    elif target is Target.FACE:
        absent = _face_absent(vec)
    else:
        absent = f'NOT EXISTS (SELECT 1 FROM {vec} v WHERE v.subject_key = {subject})'  # nosec B608  validated name
    row = await session.execute(
        text(
            'SELECT count(*) FROM (SELECT 1 '  # nosec B608  validated name, bound values
            f'FROM {_universe(source)} WHERE {_where(where, None)} AND {absent} '
            'LIMIT :search_cap) c'
        ),
        {**params, 'search_project': project_id, 'flt_project': project_id, 'search_cap': cap},
    )
    return int(row.scalar_one())


def _columns(target: Target) -> str:
    distance = 'v.embedding <=> CAST(:search_vector AS halfvec) AS d'
    if target is Target.FRAME:
        return f's.photo_key AS item_key, {distance}'
    if target is Target.FACE:
        return f's.face_key AS item_key, {distance}'
    if target is Target.VIDEO_FRAME:
        return f's.video_frame_key AS item_key, {distance}'
    if target is Target.VIDEO_TRACK:
        return f's.track_key AS item_key, {distance}'
    base = f's.item_key, {distance}'
    if target is Target.ITEM:
        return base
    return f'{base}, bs.box_id, (v.input_rev <> s.region_revision) AS stale'


def _hits(rows: Sequence[Any], target: Target) -> list[Hit]:
    if target is not Target.BOX:
        return [Hit(int(r.item_key), float(r.d)) for r in rows]
    return [Hit(int(r.item_key), float(r.d), str(r.box_id), bool(r.stale)) for r in rows]


def exact_sql(target: Target, table: str, where: str, exclude: str | None) -> str:
    """The statement of :func:`search_exact`: the filtered subjects joined to their vectors by the vector
    table's primary key, every distance computed and the nearest ``:search_limit`` kept. One text, so the
    plan test reads the statement the search runs."""
    source, subject = _from(target)
    vec = checked_table(table)
    return (
        'WITH cand AS MATERIALIZED ('  # nosec B608  validated name, bound values
        f'SELECT {_columns(target)} FROM {source} JOIN {vec} v ON v.subject_key = {subject} '
        f'WHERE {_where(where, exclude)}) '
        'SELECT * FROM cand ORDER BY d, item_key LIMIT :search_limit'
    )


async def search_exact(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    vector: str,
    where: str,
    params: Mapping[str, object],
    excluded_key: int | None,
    limit: int,
) -> list[Hit]:
    """The ``limit`` nearest subjects among the filtered rows, exact: the rows are read by the
    subject key, the distance is computed for each and the result is sorted."""
    exclude, extra = _exclusion(target, excluded_key=excluded_key)
    rows = await session.execute(
        text(exact_sql(target, table, where, exclude)),
        {
            **params,
            **extra,
            'search_project': project_id,
            'flt_project': project_id,
            'search_vector': vector,
            'search_limit': limit,
        },
    )
    return _hits(rows.all(), target)


def scan_values(settings: ScanSettings) -> dict[str, str]:
    """The bound values of :data:`SCAN_SETTINGS_SQL` (``set_config`` takes text)."""
    return {
        'probes': str(settings.probes),
        'epsilon': repr(float(settings.epsilon)),
        'prefilter': 'on' if settings.prefilter else 'off',
    }


async def apply_scan_settings(session: AsyncSession, settings: ScanSettings) -> None:
    """Set the vchordrq scan settings for the current transaction (``set_config(..., true)``)."""
    await session.execute(text(SCAN_SETTINGS_SQL), scan_values(settings))


async def index_lists(session: AsyncSession, table: str) -> int | None:
    """The list count of the space's valid vchordrq index, or ``None`` when it has none (yet)."""
    row = await session.execute(text(INDEX_LISTS_SQL), {'index': f'{SCHEMA}.{index_name(table)}'})
    found = row.scalar_one_or_none()
    return None if found is None else int(found)


def indexed_sql(
    target: Target, table: str, where: str, exclude: str | None, *, prefilter: bool
) -> str:
    """The statement of :func:`search_indexed`. Prefiltered, the filter moves into a correlated
    ``EXISTS (... OFFSET 0)`` on the vector row, a subplan of the index scan; the outer join only fetches
    the columns of the rows that pass."""
    source, subject = _from(target)
    vec = checked_table(table)
    if prefilter:
        condition = ' AND '.join(p for p in (_PROJECT, exclude) if p)
        condition += (
            f' AND EXISTS (SELECT 1 FROM {source} WHERE {subject} = v.subject_key '  # nosec B608  validated name
            f'AND {_where(where, None)} OFFSET 0)'
        )
    else:
        condition = _where(where, exclude)
    return (
        f'SELECT {_columns(target)} '  # nosec B608  validated name, bound values
        f'FROM {source} JOIN {vec} v ON v.subject_key = {subject} '
        f'WHERE {condition} '
        'ORDER BY v.embedding <=> CAST(:search_vector AS halfvec) LIMIT :search_limit'
    )


async def search_indexed(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    vector: str,
    where: str,
    params: Mapping[str, object],
    excluded_key: int | None,
    limit: int,
    prefilter: bool = False,
) -> list[Hit]:
    """The ``limit`` nearest subjects by the space's vchordrq index (an approximate answer), the filter
    a join over the scan's rows or, ``prefilter``, a subplan the scan evaluates. Call
    :func:`apply_scan_settings` first in the transaction.

    A box space returns up to ``limit`` boxes; the caller keeps each item's best one."""
    exclude, extra = _exclusion(target, excluded_key=excluded_key)
    rows = await session.execute(
        text(indexed_sql(target, table, where, exclude, prefilter=prefilter)),
        {
            **params,
            **extra,
            'search_project': project_id,
            'flt_project': project_id,
            'search_vector': vector,
            'search_limit': limit,
        },
    )
    return _hits(rows.all(), target)


async def subject_of(
    session: AsyncSession, project_id: uuid.UUID, crop_id: uuid.UUID, box_id: str | None
) -> Subject | None:
    """The item of ``crop_id`` and, with ``box_id``, the box key of that box (by
    ``uq_box_state_item_box``); ``None`` when the crop is not in the project. A box the item lacks
    gives ``box_key`` ``None`` with the item found (the caller tells the two refusals apart)."""
    row = (
        await session.execute(
            text(
                'SELECT s.item_key, '
                '(SELECT bs.box_key FROM box_state bs '
                ' WHERE bs.item_key = s.item_key AND bs.box_id = CAST(:box_id AS text)) AS box_key, '
                's.bbox, ph.content_sha256, ph.imohash '
                'FROM item_state s JOIN photos ph ON ph.photo_key = s.photo_key '
                'WHERE s.project_id = :project AND s.crop_id = :crop'
            ),
            {'project': project_id, 'crop': crop_id, 'box_id': box_id},
        )
    ).one_or_none()
    if row is None:
        return None
    return Subject(
        int(row.item_key),
        None if row.box_key is None else int(row.box_key),
        cache_key(row.content_sha256, row.imohash),
        crop_revision(row.bbox),
    )


async def stored_vector(session: AsyncSession, table: str, subject_key: int) -> str | None:
    """The stored vector of a subject in pgvector text form, or ``None`` when it has none."""
    vec = checked_table(table)
    row = await session.execute(
        text(
            f'SELECT CAST(v.embedding AS text) FROM {vec} v '  # nosec B608  validated name
            'WHERE v.subject_key = :subject'
        ),
        {'subject': subject_key},
    )
    return row.scalar_one_or_none()


KNN_KEY_CHUNK = 500


@dataclass(frozen=True)
class Neighbour:
    """One neighbour of a query subject: the query's key, the neighbour's key, the cosine distance."""

    key: int
    other_key: int
    distance: float


def knn_frame_sql(table: str) -> str:
    """The ``:knn_k`` nearest frames of each given frame: a lateral ordered scan per query row, so
    the table's vchordrq index serves each (``ORDER BY embedding <=> q.embedding LIMIT``; the caller sets
    the probes first, :func:`apply_scan_settings`). The query's own
    row is excluded. ``:knn_scope`` (photo keys) narrows the neighbours when given."""
    vec = checked_table(table)
    return (
        'SELECT q.subject_key AS key, n.subject_key AS other_key, n.d '  # nosec B608  validated name
        f'FROM {vec} q CROSS JOIN LATERAL ('
        'SELECT v.subject_key, v.embedding <=> q.embedding AS d '
        f'FROM {vec} v WHERE v.project_id = :knn_project AND v.subject_key <> q.subject_key '
        'AND (CAST(:knn_scope AS bigint[]) IS NULL OR v.subject_key = ANY(:knn_scope)) '
        'ORDER BY v.embedding <=> q.embedding LIMIT :knn_k) n '
        'WHERE q.project_id = :knn_project AND q.subject_key = ANY(:knn_keys) '
        'ORDER BY q.subject_key, n.d, n.subject_key'
    )


def knn_item_sql(table: str, *, same_class: bool) -> str:
    """The same for items: a neighbour must stand on one of ``:knn_scope`` (the query item's leak
    partition, by ``ix_item_state_photo_rank``), never on the query's own photo, and with
    ``same_class`` only in the query's detector class."""
    vec = checked_table(table)
    same = (
        'AND ns.detector_class_name IS NOT DISTINCT FROM qs.detector_class_name '
        if same_class
        else ''
    )
    return (
        'SELECT q.subject_key AS key, n.subject_key AS other_key, n.d '  # nosec B608  validated name
        f'FROM {vec} q JOIN item_state qs ON qs.item_key = q.subject_key '
        'CROSS JOIN LATERAL ('
        'SELECT v.subject_key, v.embedding <=> q.embedding AS d '
        f'FROM {vec} v JOIN item_state ns ON ns.item_key = v.subject_key '
        'WHERE v.project_id = :knn_project AND ns.photo_key = ANY(:knn_scope) '
        f'AND ns.photo_key <> qs.photo_key {same}'
        'ORDER BY v.embedding <=> q.embedding LIMIT :knn_k) n '
        'WHERE q.project_id = :knn_project AND q.subject_key = ANY(:knn_keys) '
        'ORDER BY q.subject_key, n.d, n.subject_key'
    )


async def knn_by_keys(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    keys: Sequence[int],
    k: int,
    target: Target,
    scope: Sequence[int] | None = None,
    same_class: bool = False,
) -> list[Neighbour]:
    """The ``k`` nearest neighbours of each of ``keys``, in chunks of :data:`KNN_KEY_CHUNK` query
    rows (one statement per chunk). A frame (``Target.FRAME``) neighbour set may be narrowed to the
    photo keys in ``scope``; an item (``Target.ITEM``) neighbour must stand on a photo of ``scope``
    (required), on another photo than the query's, and in the same detector class when asked."""
    if target is Target.ITEM:
        if scope is None:
            msg = 'an item neighbour search needs the photo keys of its partition'
            raise ValueError(msg)
        sql = knn_item_sql(table, same_class=same_class)
    elif target is Target.FRAME:
        sql = knn_frame_sql(table)
    else:
        msg = f'near-duplicate search reads a frame or an item space, not {target.value}'
        raise ValueError(msg)
    ordered = sorted(set(keys))
    found: list[Neighbour] = []
    for start in range(0, len(ordered), KNN_KEY_CHUNK):
        rows = await session.execute(
            text(sql),
            {
                'knn_project': project_id,
                'knn_keys': ordered[start : start + KNN_KEY_CHUNK],
                'knn_scope': None if scope is None else sorted(set(scope)),
                'knn_k': k,
            },
        )
        found.extend(Neighbour(int(r.key), int(r.other_key), float(r.d)) for r in rows)
    return found
