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

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, insert, text

from src.db.models.library_video import VideoStillBox
from src.db.repos.analysers import VIDEO_READS_KIND, forget_ledger_kinds
from src.db.repos.upserts import any_of, upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


OBJECT_SOURCE = 'object'
REGION_SOURCE = 'region'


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
class BestStill:
    """The still of a vehicle track that is read for plates: the moment, the track's box on it, its place among the
    object boxes of that still's answer (the ordinal of its ``object`` still box) and its score."""

    t_s: float
    ordinal: int
    box: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class PlateWrite:
    """One plate found in a vehicle's box: the vehicle's ``object`` box (its parent), the frame it lies in, the
    vehicle's track, the plate's place among that vehicle's plates, and the plate's box in the still's frame."""

    parent_key: int
    frame_key: int
    track_no: int
    ordinal: int
    box: Sequence[float]
    score: float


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


_OBJECT_KEYS = text(
    'SELECT still_box_key, video_frame_key, ordinal FROM video_still_boxes '
    "WHERE video_frame_key = ANY(:frames) AND source = 'object'"
).bindparams(bindparam('frames', type_=ARRAY(BigInteger())))
_SET_BEST = text(
    'UPDATE video_object_tracks t SET best_still_box_key = u.box_key '
    'FROM unnest(:nos, :keys) AS u(track_no, box_key) '
    'WHERE t.photo_key = :photo AND t.track_no = u.track_no '
    'AND t.best_still_box_key IS DISTINCT FROM u.box_key'
).bindparams(
    bindparam('nos', type_=ARRAY(BigInteger())), bindparam('keys', type_=ARRAY(BigInteger()))
)


async def store_best_stills(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    picked: Mapping[int, tuple[str, int, BestStill]],
    analyser: int,
) -> None:
    """Make each picked track's box on its best still an ``object`` still box (the row exists already while the choice
    keeps stills for labeling, and is then left as it is) and set the track's ``best_still_box_key`` to it.

    ``picked`` maps a track number (offset) to its class as the registry spells it, the key of its best still's frame
    and the still. One upsert by ``uq_video_still_boxes_frame_source``, one read back, one update by the tracks'
    primary key."""
    ordered = sorted(picked.items())
    rows = [
        {
            'project_id': project,
            'photo_key': photo_key,
            'video_frame_key': frame_key,
            'source': OBJECT_SOURCE,
            'ordinal': best.ordinal,
            'track_no': track_no,
            'class_name': class_name,
            'analyser_id': analyser,
            'box': list(best.box),
            'score': best.score,
            'keypoints': None,
            'mask_polygon': None,
        }
        for track_no, (class_name, frame_key, best) in ordered
    ]
    await upsert_distinct(
        session, VideoStillBox, rows, key=('video_frame_key', 'source', 'ordinal')
    )
    keys = {
        (r.video_frame_key, r.ordinal): r.still_box_key
        for r in await session.execute(
            _OBJECT_KEYS, {'frames': sorted({frame for _, (_, frame, _) in ordered})}
        )
    }
    await session.execute(
        _SET_BEST,
        {
            'photo': photo_key,
            'nos': [no for no, _ in ordered],
            'keys': [keys[frame, best.ordinal] for _, (_, frame, best) in ordered],
        },
    )


_DROP_REGIONS = text(
    'DELETE FROM video_still_boxes WHERE parent_still_box_key = ANY(:parents)'
).bindparams(bindparam('parents', type_=ARRAY(BigInteger())))
REGION_INSERT_CHUNK = 2_000
"""Plates per insert statement: twelve columns each, under the 65,535 parameters of the wire protocol."""


async def replace_region_boxes(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    parents: Collection[int],
    plates: Sequence[PlateWrite],
    analyser: int,
    class_name: str,
) -> dict[tuple[int, int], int]:
    """Replace the plates under the vehicle boxes ``parents`` by ``plates``: the old ``region`` rows go (with their
    readings, by the cascade of ``parent_still_box_key``), the new ones are inserted; the key of each new row by
    ``(vehicle box key, ordinal)``. One delete by ``ix_video_still_boxes_parent`` and one insert per
    :data:`REGION_INSERT_CHUNK` plates."""
    if parents:
        await session.execute(_DROP_REGIONS, {'parents': sorted(parents)})
    keys: dict[tuple[int, int], int] = {}
    for start in range(0, len(plates), REGION_INSERT_CHUNK):
        chunk = plates[start : start + REGION_INSERT_CHUNK]
        rows = [
            {
                'project_id': project,
                'photo_key': photo_key,
                'video_frame_key': p.frame_key,
                'source': REGION_SOURCE,
                'ordinal': p.ordinal,
                'track_no': p.track_no,
                'class_name': class_name,
                'analyser_id': analyser,
                'box': list(p.box),
                'score': p.score,
                'parent_still_box_key': p.parent_key,
            }
            for p in chunk
        ]
        result = await session.execute(
            insert(VideoStillBox)
            .values(rows)
            .returning(
                VideoStillBox.still_box_key,
                VideoStillBox.parent_still_box_key,
                VideoStillBox.ordinal,
            )
        )
        keys.update({(r.parent_still_box_key, r.ordinal): r.still_box_key for r in result})
    return keys
