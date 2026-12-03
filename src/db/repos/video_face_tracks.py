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

PEOPLE_VISIBLE: Final = 'f.video_frame_key IS NULL OR EXISTS (SELECT 1 FROM face_state pv WHERE pv.face_key = f.face_key)'
"""SQL over a ``faces`` row aliased ``f``: a still's face, or a video face that has a ``face_state`` row, which
only the exemplar of a track gets (the primary key of ``face_state``)."""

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
_MATES = text(
    'SELECT f.face_key FROM video_face_tracks t '
    'JOIN faces f ON f.photo_key = t.photo_key AND f.track_no = t.track_no '
    'WHERE t.exemplar_face_key = ANY(:exemplars) AND f.face_key <> t.exemplar_face_key'
).bindparams(bindparam('exemplars', type_=ARRAY(BigInteger())))
_SPANS = text(
    'SELECT t.photo_key, min(t.start_s) AS start_s, max(t.end_s) AS end_s, count(*) AS n_tracks '
    'FROM video_face_tracks t WHERE t.exemplar_face_key = ANY(:exemplars) GROUP BY t.photo_key'
).bindparams(bindparam('exemplars', type_=ARRAY(BigInteger())))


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


async def track_mates(session: AsyncSession, exemplars: Sequence[int]) -> list[int]:
    """The other faces of the tracks the exemplars stand for (``ix_video_face_tracks_exemplar``, then
    ``ix_faces_video_track``): the faces a person's purge removes with the exemplar."""
    if not exemplars:
        return []
    rows = await session.execute(_MATES, {'exemplars': sorted(set(exemplars))})
    return sorted(r.face_key for r in rows)


async def spans_of_exemplars(
    session: AsyncSession, exemplars: Sequence[int]
) -> dict[int, tuple[float, float, int]]:
    """Per video (``photo_key``) the first start, last end and number of the tracks the exemplars stand for."""
    if not exemplars:
        return {}
    rows = await session.execute(_SPANS, {'exemplars': sorted(set(exemplars))})
    return {r.photo_key: (r.start_s, r.end_s, r.n_tracks) for r in rows}


__all__ = [
    'PEOPLE_VISIBLE',
    'exemplars_of',
    'replace_tracks',
    'spans_of_exemplars',
    'track_mates',
    'video_faces',
]
