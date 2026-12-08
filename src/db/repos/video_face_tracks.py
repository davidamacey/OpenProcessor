"""The face tracks of a video as the database keeps them: the faces the tracks job reads and the tracks it writes.

Every function takes a session inside the job's project scope and never commits; every statement is by key set
and names its index. A video's faces are read through ``ix_faces_photo_key`` (the frame's time and segment by
its primary key); ``faces.track_no`` is renumbered by the faces' primary key; the tracks of a video are
replaced through the primary key (``photo_key``, ``track_no``).

Only a track's **exemplar** is people-visible (``INTERFACE.md`` section 8): :data:`PEOPLE_VISIBLE` is the one
predicate every read of "the faces the people service sees" uses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, insert, text

from src.db.models.library_video import VideoFaceTrack
from src.domain.face_tracks import Track, TrackFace


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PEOPLE_VISIBLE: Final = (
    'f.video_frame_key IS NULL OR EXISTS ('
    'SELECT 1 FROM face_state pv WHERE pv.face_key = f.face_key AND pv.project_id = :p)'
)
"""SQL over a ``faces`` row aliased ``f`` of project ``:p``: a still's face, or a video face that has a
``face_state`` row, which only the exemplar of a track gets (the primary key of ``face_state``). The ``EXISTS``
names the project: PostgreSQL turns an ``EXISTS`` under an ``OR`` into a hashed subplan that is built once, when
the first video face is met, and without the project it reads every row of ``face_state`` of every project (a
sequential scan); with it the subplan is ``ix_face_state_project_id``, this project's rows only, and a library
with no video face never builds it. Measured against a ``UNION ALL`` of stills and video faces, and a left join:
the same speed as the unbound form where there are no video faces, where they were slower."""

UNHELD_FACES: Final = (
    'faces f LEFT JOIN face_state fs ON fs.face_key = f.face_key '
    'WHERE f.project_id = :p AND NOT COALESCE(fs.person_state = ANY(:states), false) '
    'AND (f.video_frame_key IS NULL OR fs.face_key IS NOT NULL)'
)
"""``FROM ... WHERE`` of "the faces the people service sees that no person holds" (``:states`` the owning states):
the same set as :data:`PEOPLE_VISIBLE` with ``NOT EXISTS`` of an owning ``face_state`` row, as one left join: both
tests read the one ``face_state`` row by its primary key, with no subplan (measured as fast as the bound
:data:`PEOPLE_VISIBLE` in a library with no video face and with them)."""

# The faces of a video with their frame's time and segment; ``held`` is a face_state row (an earlier run chose
# the face as exemplar), ``confirmed`` a person's yes (ix_faces_photo_key, vf and fs by primary key).
_FACES = text(
    'SELECT f.face_key, f.track_no, vf.t_s, vf.segment_no, f.quality, '
    "COALESCE(fs.person_state = 'confirmed', false) AS confirmed, (fs.face_key IS NOT NULL) AS held "
    'FROM faces f JOIN video_frames vf ON vf.video_frame_key = f.video_frame_key '
    'LEFT JOIN face_state fs ON fs.face_key = f.face_key '
    'WHERE f.photo_key = :photo AND f.video_frame_key IS NOT NULL'
)
_RENUMBER = text(
    'UPDATE faces f SET track_no = u.n FROM unnest(CAST(:faces AS bigint[]), CAST(:numbers AS integer[])) '
    'AS u(k, n) WHERE f.face_key = u.k AND f.track_no IS DISTINCT FROM u.n'
)
_DROP = delete(VideoFaceTrack).where(VideoFaceTrack.photo_key == bindparam('photo'))
_TRACK_OF = text(
    'SELECT f.face_key, t.exemplar_face_key FROM faces f '
    'JOIN video_face_tracks t ON t.photo_key = f.photo_key AND t.track_no = f.track_no '
    'WHERE f.face_key = ANY(:faces) AND f.video_frame_key IS NOT NULL'
).bindparams(bindparam('faces', type_=ARRAY(BigInteger())))


async def video_faces(session: AsyncSession, photo_key: int) -> list[TrackFace]:
    """Every face of the video with what the tracks need of it."""
    rows = await session.execute(_FACES, {'photo': photo_key})
    return [
        TrackFace(r.face_key, r.track_no, r.t_s, r.segment_no, r.quality, r.confirmed, r.held)
        for r in rows
    ]


async def replace_tracks(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    tracks: Sequence[Track],
    renumbered: dict[int, int],
) -> None:
    """Make the video's tracks exactly ``tracks`` and give the faces their numbers. The caller holds the
    video's faces (rank 7)."""
    if renumbered:
        await session.execute(
            _RENUMBER,
            {'faces': sorted(renumbered), 'numbers': [renumbered[k] for k in sorted(renumbered)]},
        )
    await session.execute(_DROP, {'photo': photo_key})
    if tracks:
        await session.execute(
            insert(VideoFaceTrack),
            [
                {
                    'project_id': project,
                    'photo_key': photo_key,
                    'track_no': t.track_no,
                    'start_s': t.start_s,
                    'end_s': t.end_s,
                    'exemplar_face_key': t.exemplar_face_key,
                    'n_faces': t.n_faces,
                }
                for t in tracks
            ],
        )


async def exemplars_of(session: AsyncSession, face_keys: Sequence[int]) -> dict[int, int]:
    """The exemplar of the track of each video face among ``face_keys`` that has one (``ix_faces_video_track``,
    then the primary key of ``video_face_tracks``); a still's face is absent."""
    if not face_keys:
        return {}
    rows = await session.execute(_TRACK_OF, {'faces': sorted(set(face_keys))})
    return {r.face_key: r.exemplar_face_key for r in rows}


__all__ = [
    'PEOPLE_VISIBLE',
    'UNHELD_FACES',
    'exemplars_of',
    'replace_tracks',
    'video_faces',
]
