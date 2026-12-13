"""The boxes of a video's kept stills as the window store writes them (plan 13, card VC7).

A box belongs to one frame and one source (the object detector of the video engine, the pose model, the SAM 3 prompt
pass). A window is written in the caller's one transaction, and the same window can be written again (a frame kept
through a reset, a run that resumed): :func:`replace_still_boxes` deletes the window's frames' boxes of the sources
the run writes and inserts the new ones, so a frame never holds two sets of one source. A run that keeps no stills
passes no analysers and touches nothing. One delete and one chunked insert per window, by key set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import delete

from src.db.models.library_video import VideoStillBox
from src.db.repos.analysers import VIDEO_READS_KIND, forget_ledger_kinds
from src.db.repos.upserts import any_of, upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


OBJECT_SOURCE = 'object'


@dataclass(frozen=True)
class StillBoxWrite:
    """One box of a kept still: the source that found it, its place among that source's boxes in the still, the
    track it belongs to (the number of ``video_object_tracks``, ``None`` for none), the class as the registry spells
    it, and what the source adds (key points, a mask outline)."""

    source: str
    ordinal: int
    track_no: int | None
    class_name: str
    box: Sequence[float]
    score: float
    keypoints: Sequence[float] | None = None
    mask_polygon: Sequence[float] | None = None


@dataclass(frozen=True)
class BoxAnalysers:
    """The analyser of each source a run writes. A source with no entry is neither deleted nor written."""

    by_source: Mapping[str, int]


async def replace_still_boxes(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    analysers: BoxAnalysers,
    boxed: Mapping[int, Sequence[StillBoxWrite]],
) -> None:
    """Replace the boxes of the frames in ``boxed`` (frame key to its boxes, empty for a frame with none) of every
    source ``analysers`` names. The delete runs first, so a frame whose answer shrank keeps nothing of the old one."""
    if not boxed or not analysers.by_source:
        return
    if OBJECT_SOURCE in analysers.by_source:
        # the region rows below the object boxes go with them, so the plates of the video are read again
        await forget_ledger_kinds(session, [photo_key], [VIDEO_READS_KIND])
    await session.execute(
        delete(VideoStillBox).where(
            any_of(VideoStillBox.video_frame_key, sorted(boxed)),
            VideoStillBox.source.in_(sorted(analysers.by_source)),
        )
    )
    await upsert_distinct(
        session,
        VideoStillBox,
        [
            {
                'project_id': project,
                'photo_key': photo_key,
                'video_frame_key': frame,
                'source': b.source,
                'ordinal': b.ordinal,
                'track_no': b.track_no,
                'class_name': b.class_name,
                'analyser_id': analysers.by_source[b.source],
                'box': list(b.box),
                'score': b.score,
                'keypoints': None if b.keypoints is None else list(b.keypoints),
                'mask_polygon': None if b.mask_polygon is None else list(b.mask_polygon),
            }
            for frame, found in sorted(boxed.items())
            for b in found
            if b.source in analysers.by_source
        ],
        key=('video_frame_key', 'source', 'ordinal'),
    )
