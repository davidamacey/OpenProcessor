"""The objects of a video: the classes its tracker followed, each by name with the spans it is seen in.

A class is a name, the registry's spelling, never an index. Every read takes its keys from the library's
view (:func:`~src.services.library.exclusion_filters.visible_photo_keys`: a video an exclusion rule hides
or the locked folder holds is read as no video), so a hidden or locked video has no objects here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Final

from src.db.repos import video_object_reads as reads
from src.domain import video_words
from src.schemas.curation.library_video_analysis import (
    MAX_OBJECTS_PER_VIDEO,
    MAX_SPANS_PER_VIDEO,
    VideoObject,
    VideoObjectSpan,
)
from src.services.library.exclusion_filters import visible_photo_keys


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


MIN_SPAN_S: Final = 0.1
"""A track seen in one frame starts and ends at the same time; the wire needs a span that ends after it starts."""


def _span(track: reads.ObjectTrack) -> VideoObjectSpan:
    end_s = max(track.end_s, track.start_s + MIN_SPAN_S)
    return VideoObjectSpan(
        start_s=track.start_s, end_s=end_s, words=video_words.span_words(track.start_s, end_s)
    )


def objects_of(tracks: Sequence[reads.ObjectTrack]) -> list[VideoObject]:
    """The classes of ``tracks`` most seen first, then by name (at most 50), each with its spans in time order
    (at most 200) and the served words."""
    by_class: dict[str, list[reads.ObjectTrack]] = defaultdict(list)
    for track in tracks:
        by_class[track.class_name].append(track)
    ranked = sorted(by_class.items(), key=lambda item: (-len(item[1]), item[0]))
    return [
        VideoObject(
            class_name=name,
            words=video_words.object_words(name, len(found)),
            spans=[
                _span(t)
                for t in sorted(found, key=lambda t: (t.start_s, t.track_no))[:MAX_SPANS_PER_VIDEO]
            ],
        )
        for name, found in ranked[:MAX_OBJECTS_PER_VIDEO]
    ]


async def objects_of_video(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> list[VideoObject]:
    """The ``objects`` field of one video's detail: empty for a video the view leaves out and for one that is
    not analysed yet (its analysis words say why). The session is inside ``project_tx``."""
    if not await visible_photo_keys(session, project_id, [photo_key]):
        return []
    return objects_of(await reads.tracks_of_video(session, project_id, photo_key))


async def spans_of_classes(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    names: Sequence[str],
) -> list[reads.ObjectTrack]:
    """The tracks of the named classes in those of ``photo_keys`` the view keeps, newest key first then in time
    order: the moments an object search lists. ``names`` are registry names (a family's, from
    ``LibraryScope.class_family_names``)."""
    kept = await visible_photo_keys(session, project_id, photo_keys)
    return await reads.spans_of_classes(session, project_id, kept, names)
