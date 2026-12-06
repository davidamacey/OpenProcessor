"""``GET {L}/videos/{image_id}/face_tracks``: every face track of one video, whether a person holds it or not.

The people list shows a person only; a track whose exemplar never reached a person is not on it. This list serves
the tracks themselves (``src/domain/face_tracks.py``) by track number, a page at a time (keyset on the primary key
of ``video_face_tracks``). It fails closed on exclusion: a video the library's view leaves out (a hide rule on a
person whose exemplar is in it covers the whole video) is not found, and the track of a hidden person, or of one a
rule names, is never read. A person is named only when the exemplar is placed in them (``assigned`` or
``confirmed``); a person only suggested is not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_video_reads as reads, video_people_reads as people_reads
from src.db.repos.person_faces import OWNING
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video_analysis import VideoFaceTrack, VideoFaceTracks
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import exclusion_filters
from src.services.library.people.listing import person_wire
from src.services.library.video.people import analysis_note


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

SORT_ID = 'video_face_tracks'
"""The one order of this list (by track number); a cursor of another list is refused."""


def _after(cursor: str | None) -> int | None:
    """The track number a cursor resumes after. Raises :class:`CursorError` for any other cursor."""
    if cursor is None:
        return None
    (after,) = decode_cursor(cursor, sort_id=SORT_ID)
    if not isinstance(after, int) or isinstance(after, bool):
        msg = 'cursor value is not one this route served'
        raise CursorError(msg)
    return after


def _track(row: people_reads.FaceTrackRow) -> VideoFaceTrack:
    owned = row.person_id is not None and row.state in OWNING
    return VideoFaceTrack(
        track_no=row.track_no,
        start_s=row.start_s,
        end_s=row.end_s,
        exemplar_face_id=to_wire(row.exemplar_face_id),
        person_id=person_wire(row.person_id) if owned and row.person_id is not None else None,
        state=row.state,
    )


async def read_video_face_tracks(
    session: AsyncSession,
    project: uuid.UUID,
    image_id: uuid.UUID,
    *,
    cursor: str | None,
    limit: int,
) -> VideoFaceTracks | None:
    """One page of the video's face tracks, or ``None`` for a video this library does not show. The session is
    inside ``project_tx``. Raises :class:`CursorError` for a cursor this list did not serve."""
    after = _after(cursor)
    video = await reads.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    view = await exclusion_filters.view_filter(session, project)
    if not await exclusion_filters.keys_kept_by(session, view, [video['photo_key']]):
        return None
    rows = await people_reads.face_track_page(
        session,
        video['photo_key'],
        after=after,
        hidden=sorted(view.hidden_persons),
        limit=limit + 1,
    )
    page = rows[:limit]
    more = len(rows) > limit
    note = '' if page or cursor is not None else await analysis_note(session, project, image_id)
    return VideoFaceTracks(
        image_id=to_wire(image_id),
        tracks=[_track(r) for r in page],
        next_cursor=encode_cursor(SORT_ID, [page[-1].track_no]) if more else None,
        note=note,
    )
