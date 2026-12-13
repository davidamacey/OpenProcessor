"""The kept stills of videos with their boxes, as a send to a labeling project reads them (plan 13, card VC7).

Every statement runs in the library's ``project_tx`` (row-level security adds the project) and reads by key set:
the videos of a send page by ``photo_key``, the stills in the order of ``uq_video_frames_time`` (``photo_key``,
``t_s``) with a keyset cursor, the boxes of a page's frames by the unique key of ``video_still_boxes`` (leading
``video_frame_key``). A still with no box of a source the send takes is not read: it has nothing to label.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.db.queries.keyset import range_after


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SENT_SOURCES: tuple[str, ...] = ('object', 'pose', 'open_vocab')
"""The sources whose boxes a send makes items of: the video engine's objects, the pose model's people and the prompt
pass's hits."""
# Keys per lookup: one array parameter (``= ANY(:keys)``), so the parameter limit of ``src.db.params``
# does not apply; the size bounds the work of one statement.
LOOKUP_CHUNK = 2_000
"""Photo keys per lookup statement."""

_VIDEOS_AMONG = text(
    "SELECT photo_key FROM photos WHERE photo_key = ANY(:keys) AND media_kind = 'video'"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))

_STILLS_AFTER = range_after([('f.photo_key', ':after_photo')], ('f.t_s', 'CAST(:after_t AS real)'))
_STILLS = text(
    f"""
    SELECT f.video_frame_key, f.photo_key, p.image_id, f.t_s, f.still_key, f.still_sha256
    FROM video_frames f JOIN photos p ON p.photo_key = f.photo_key
    WHERE f.photo_key = ANY(:videos)
      AND f.still_key IS NOT NULL AND f.still_sha256 IS NOT NULL
      AND {_STILLS_AFTER}
      AND EXISTS (SELECT 1 FROM video_still_boxes b
                  WHERE b.video_frame_key = f.video_frame_key AND b.source = ANY(:sources))
    ORDER BY f.photo_key, f.t_s
    LIMIT :limit
    """  # nosec B608  constant fragment; every value is bound
).bindparams(
    bindparam('videos', type_=ARRAY(BigInteger())),
    bindparam('sources', type_=ARRAY(Text())),
)

_BOXES = text(
    """
    SELECT b.video_frame_key, b.source, b.ordinal, b.track_no, b.class_name, b.analyser_id,
           a.name AS analyser_name, a.version AS analyser_version,
           b.box, b.score, b.keypoints, b.mask_polygon
    FROM video_still_boxes b JOIN analysers a ON a.analyser_id = b.analyser_id
    WHERE b.video_frame_key = ANY(:frames) AND b.source = ANY(:sources)
    ORDER BY b.video_frame_key, b.source, b.ordinal
    """
).bindparams(
    bindparam('frames', type_=ARRAY(BigInteger())),
    bindparam('sources', type_=ARRAY(Text())),
)

_COUNTS = text(
    """
    SELECT count(DISTINCT f.video_frame_key) AS stills, count(*) AS boxes
    FROM video_still_boxes b JOIN video_frames f ON f.video_frame_key = b.video_frame_key
    WHERE b.photo_key = ANY(:videos) AND b.source = ANY(:sources)
      AND f.still_key IS NOT NULL AND f.still_sha256 IS NOT NULL
    """
).bindparams(
    bindparam('videos', type_=ARRAY(BigInteger())),
    bindparam('sources', type_=ARRAY(Text())),
)

_CLASSES = text(
    """
    SELECT b.class_name, count(*) AS boxes
    FROM video_still_boxes b JOIN video_frames f ON f.video_frame_key = b.video_frame_key
    WHERE b.photo_key = ANY(:videos) AND b.source = ANY(:sources)
      AND f.still_key IS NOT NULL AND f.still_sha256 IS NOT NULL
    GROUP BY b.class_name
    """
).bindparams(
    bindparam('videos', type_=ARRAY(BigInteger())),
    bindparam('sources', type_=ARRAY(Text())),
)


@dataclass(frozen=True)
class StillBoxRow:
    """One box of a kept still with the analyser that found it (the library's row, shared by every project)."""

    source: str
    ordinal: int
    track_no: int | None
    class_name: str
    analyser_id: int
    analyser_name: str
    analyser_version: str
    box: tuple[float, float, float, float]
    score: float
    keypoints: tuple[float, ...] | None
    mask_polygon: tuple[float, ...] | None


@dataclass(frozen=True)
class StillRow:
    """A kept still of a video: where its file is, the hash of its bytes, when it was taken and its boxes."""

    video_frame_key: int
    photo_key: int
    video_image_id: uuid.UUID
    t_s: float
    still_key: str
    still_sha256: str
    boxes: tuple[StillBoxRow, ...]


@dataclass(frozen=True)
class StillCount:
    """The kept stills with boxes of some videos, and the boxes on them."""

    stills: int
    boxes: int
    classes: dict[str, int]


async def video_keys_among(session: AsyncSession, keys: Sequence[int]) -> tuple[int, ...]:
    """The keys of ``keys`` that are videos, ascending (one statement per chunk of :data:`LOOKUP_CHUNK`)."""
    found: set[int] = set()
    for start in range(0, len(keys), LOOKUP_CHUNK):
        rows = await session.execute(
            _VIDEOS_AMONG, {'keys': list(keys[start : start + LOOKUP_CHUNK])}
        )
        found.update(int(r.photo_key) for r in rows)
    return tuple(sorted(found))


async def count_stills(session: AsyncSession, videos: Sequence[int]) -> StillCount:
    """How many kept stills with boxes the ``videos`` hold, and how many boxes and of which class (by name)."""
    if not videos:
        return StillCount(0, 0, {})
    params = {'videos': sorted(videos), 'sources': list(SENT_SOURCES)}
    stills, boxes = (await session.execute(_COUNTS, params)).one()
    classes = {r.class_name: int(r.boxes) for r in await session.execute(_CLASSES, params)}
    return StillCount(int(stills), int(boxes), classes)


async def stills_page(
    session: AsyncSession,
    videos: Sequence[int],
    *,
    after: tuple[int, float],
    limit: int,
) -> list[StillRow]:
    """The next up to ``limit`` kept stills of ``videos`` after ``after`` (``photo_key``, ``t_s``), each with its
    boxes of the sources a send takes. A still with none of them is not in the page."""
    if not videos:
        return []
    sources = list(SENT_SOURCES)
    rows = (
        await session.execute(
            _STILLS,
            {
                'videos': sorted(videos),
                'sources': sources,
                'after_photo': after[0],
                'after_t': after[1],
                'limit': limit,
            },
        )
    ).all()
    if not rows:
        return []
    boxes: dict[int, list[StillBoxRow]] = {}
    found = await session.execute(
        _BOXES, {'frames': [r.video_frame_key for r in rows], 'sources': sources}
    )
    for b in found:
        boxes.setdefault(b.video_frame_key, []).append(
            StillBoxRow(
                b.source,
                b.ordinal,
                b.track_no,
                b.class_name,
                b.analyser_id,
                b.analyser_name,
                b.analyser_version,
                tuple(b.box),
                float(b.score),
                None if b.keypoints is None else tuple(b.keypoints),
                None if b.mask_polygon is None else tuple(b.mask_polygon),
            )
        )
    return [
        StillRow(
            r.video_frame_key,
            r.photo_key,
            r.image_id,
            float(r.t_s),
            r.still_key,
            r.still_sha256,
            tuple(boxes.get(r.video_frame_key, ())),
        )
        for r in rows
    ]
