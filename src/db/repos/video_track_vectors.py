"""The appearance vector of a video's object tracks (plan 14 section 4.8): write, read one, the nearest tracks.

A track's vector lives in a ``video_track`` space of the embedding registry, in the space of the library's crop encoder, so
it is comparable with the vector of a photo's box, with other tracks and, through that space's text tower, with text.
The space's table is the one shape every space has (``src/db/vector_ddl.py``): one row per ``subject_key``, which is the
track's ``video_object_tracks.track_key`` (revision 0080). The table has no foreign key to its subject, so the writers that
delete a video's tracks delete their vectors in the same transaction (:func:`delete_for_videos`, the erasure job's
statement in ``src/services/erasure/catalogue.py``).

Every function takes a session already inside ``project_tx`` and never commits; row security scopes every read to the bound
project and each statement names the project as well. Plan 15 reads these functions (track to track, a box to a track, the
same vehicle in another video) and owns the routes; this module owns storage and the reads below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.repos.vectors import VectorRow, delete_vectors, replace_vectors
from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow

MAX_NEAREST = 200
"""The most tracks one page of :func:`nearest_tracks` returns: the scan reads that many index candidates."""

_TRACK_KEYS = text(
    'SELECT track_no, track_key FROM video_object_tracks '
    'WHERE photo_key = :photo AND track_no = ANY(CAST(:numbers AS integer[]))'
)
_KEYS_OF_VIDEOS = text(
    'SELECT track_key FROM video_object_tracks WHERE photo_key = ANY(:photos)'
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class TrackCursor:
    """Where the next page of :func:`nearest_tracks` starts: just after the last track of this one in the order
    (cosine distance, track key)."""

    distance: float
    track_key: int


@dataclass(frozen=True)
class TrackHit:
    """One track near a query vector: the video, its number in the video, its class by name and the cosine distance."""

    track_key: int
    photo_key: int
    track_no: int
    class_name: str
    distance: float

    @property
    def score(self) -> float:
        return 1.0 - self.distance


@dataclass(frozen=True)
class NearestPage:
    """The tracks of one page in order, and the cursor of the next (``None``: this page was the last)."""

    hits: Sequence[TrackHit]
    next: TrackCursor | None


async def track_keys(
    session: AsyncSession, photo_key: int, track_nos: Sequence[int]
) -> dict[int, int]:
    """``{track_no: track_key}`` of the video's tracks among ``track_nos``, one statement by the primary key
    ``(photo_key, track_no)``; a number with no track is not in the answer."""
    if not track_nos:
        return {}
    rows = await session.execute(
        _TRACK_KEYS, {'photo': photo_key, 'numbers': sorted(set(track_nos))}
    )
    return {int(r.track_no): int(r.track_key) for r in rows}


async def write_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    space: SpaceRow,
    photo_key: int,
    vectors: Mapping[int, Sequence[float]],
) -> int:
    """Store the vector of each track number of the video in ``space``, each replacing the one the track had; the
    rows written. The tracks are stored already (the caller's transaction wrote them), so a number with no track is a
    writer's bug and raises."""
    if not vectors:
        return 0
    keys = await track_keys(session, photo_key, list(vectors))
    missing = sorted(set(vectors) - keys.keys())
    if missing:
        msg = f'video {photo_key} has no track {missing} to store a vector for'
        raise LookupError(msg)
    return await replace_vectors(
        session, project_id, lock_key, space, [VectorRow(keys[no], vectors[no]) for no in keys]
    )


def read_sql(table: str) -> str:
    """The statement of :func:`read_vector`: the track by ``pk_video_object_tracks``, its vector by the table's primary
    key."""
    return (
        'SELECT CAST(v.embedding AS text) '  # nosec B608  validated name
        f'FROM video_object_tracks t JOIN {checked_table(table)} v ON v.subject_key = t.track_key '
        'WHERE t.photo_key = :photo AND t.track_no = :number'
    )


async def read_vector(
    session: AsyncSession, space: SpaceRow, photo_key: int, track_no: int
) -> str | None:
    """The stored vector of one track in pgvector's text form, or ``None`` when the track has none (or is not
    there)."""
    row = await session.execute(
        text(read_sql(space.vector_table)), {'photo': photo_key, 'number': track_no}
    )
    return row.scalar_one_or_none()


def nearest_sql(table: str, *, after: bool) -> str:
    """The statement of :func:`nearest_tracks`: the project's tracks of videos that are not in the trash, joined to their
    vectors by the table's primary key, in the order (distance, key) the cursor continues from. The distance is the
    ``vchordrq`` index's ordering operator, so the space's index serves the scan (``ORDER BY embedding <=> q`` with the
    key as the tie break: the planner sorts the ties of the index order incrementally)."""
    vec = checked_table(table)
    distance = 'v.embedding <=> CAST(:vector AS halfvec)'
    cursor = (
        f'AND ({distance}, t.track_key) > (CAST(:after_distance AS double precision), '
        'CAST(:after_key AS bigint)) '
        if after
        else ''
    )
    return (
        f'SELECT t.track_key, t.photo_key, t.track_no, t.class_name, {distance} AS d '  # nosec B608  validated name
        f'FROM video_object_tracks t JOIN {vec} v ON v.subject_key = t.track_key '
        'JOIN photo_state ps ON ps.photo_key = t.photo_key AND ps.trashed_at IS NULL '
        f'WHERE t.project_id = :project AND v.project_id = :project {cursor}'
        'ORDER BY d, t.track_key LIMIT :k'
    )


async def nearest_tracks(
    session: AsyncSession,
    project_id: uuid.UUID,
    space: SpaceRow,
    vector: str,
    *,
    k: int,
    after: TrackCursor | None = None,
) -> NearestPage:
    """The ``k`` tracks of the project nearest to ``vector`` (pgvector text of a vector in ``space``), after ``after``.

    Keyset paging on (distance, track key): a page asks for the rows after the last row of the one before, never an
    offset. ``k`` is bounded by :data:`MAX_NEAREST`. The answer is the index's (approximate), and a track of a video in
    the trash is never in it. Call ``vector_search.apply_scan_settings`` first in the transaction to set the index's
    probes."""
    if not 1 <= k <= MAX_NEAREST:
        msg = f'k must be 1..{MAX_NEAREST}, not {k}'
        raise ValueError(msg)
    params: dict[str, object] = {'project': project_id, 'vector': vector, 'k': k}
    if after is not None:
        params |= {'after_distance': after.distance, 'after_key': after.track_key}
    rows = await session.execute(
        text(nearest_sql(space.vector_table, after=after is not None)), params
    )
    hits = [
        TrackHit(int(r.track_key), int(r.photo_key), int(r.track_no), str(r.class_name), float(r.d))
        for r in rows
    ]
    last = hits[-1] if len(hits) == k else None
    return NearestPage(hits, None if last is None else TrackCursor(last.distance, last.track_key))


async def delete_for_videos(
    session: AsyncSession, lock_key: int, space: SpaceRow, photo_keys: Sequence[int]
) -> int:
    """Delete the vectors of every track of the videos in ``space`` (the caller runs this before it deletes the
    tracks); the rows deleted. The tracks are found by the primary key's leading ``photo_key``, the vectors by the
    table's."""
    if not photo_keys:
        return 0
    found = await session.execute(_KEYS_OF_VIDEOS, {'photos': sorted(set(photo_keys))})
    return await delete_vectors(session, lock_key, [space], [int(r.track_key) for r in found])
