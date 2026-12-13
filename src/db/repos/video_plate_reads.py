"""The reads of the video follow-up pass's second step: the plates read on each vehicle track's best still (plan 15
section 4.4).

- the work list: analysed videos in key order whose analysis ran ``plates`` (the stages the run was made with) and that
  no ``video_object_reads`` ledger row of the current analyser closes, walked on ``ix_library_videos_recent``
  (``project_id``, ``video_key``) with the ledger's primary key probed per video;
- one video's vehicle stills: its tracks that have a best still, by the tracks' primary key, each with the object box
  and the frame's kept still it was picked on;
- the two locks the write takes: the privacy row ``FOR SHARE`` (a change of the plate mode waits for the write or is
  seen by it) and the vehicle boxes the plates hang on ``FOR SHARE`` (a rewritten window deletes them).

Every function takes a session inside ``project_tx`` and every statement is bounded.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text

from src.config.plate_text import effective_mode
from src.db.models.library_advanced import PrivacyPolicy
from src.db.repos.analysers import VIDEO_READS_KIND
from src.db.repos.video_track_places import WaitingVideo


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.plate_text import PlateTextMode

KIND: Final = VIDEO_READS_KIND
"""The ledger kind of this step."""
STILLS_MAX: Final = 4_000
"""The most vehicle tracks one video's step reads: a video has at most 900 stills, and a still holds a bounded number of
vehicles."""

_WAITING = text(
    'SELECT v.video_key, v.photo_key FROM library_videos v '
    'LEFT JOIN analysis_ledger l ON l.photo_key = v.photo_key AND l.kind = :kind '
    'WHERE v.project_id = :project AND v.video_key > :after AND v.analysed_at IS NOT NULL '
    "AND 'plates' = ANY(v.analysed_stages) "
    "AND (l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done') "
    'ORDER BY v.video_key LIMIT :n'
)


async def videos_needing_reads(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    analyser_id: int,
    after_video_key: int = 0,
    limit: int,
) -> list[WaitingVideo]:
    """The next page of analysed videos whose plates are not read by ``analyser_id`` yet, in key order after
    ``after_video_key``. Only a video whose analysis ran ``plates`` is on the list: only then did it keep a best still
    per vehicle track."""
    rows = await session.execute(
        _WAITING,
        {
            'kind': KIND,
            'project': project_id,
            'after': after_video_key,
            'analyser': analyser_id,
            'n': limit,
        },
    )
    return [WaitingVideo(r.video_key, r.photo_key) for r in rows]


@dataclass(frozen=True)
class VehicleStill:
    """A vehicle track's box on the still it is read on: the track, the object box (its key is the parent of the
    plates found in it), the frame, the kept still's key and time, the box in the still's frame."""

    track_no: int
    parent_key: int
    frame_key: int
    still_key: str
    t_s: float
    box: tuple[float, float, float, float]


_VEHICLES = text(
    'SELECT ph.image_id, t.track_no, t.best_still_box_key, b.video_frame_key, f.still_key, f.t_s, b.box '
    'FROM video_object_tracks t '
    'JOIN photos ph ON ph.photo_key = t.photo_key '
    'JOIN video_still_boxes b ON b.still_box_key = t.best_still_box_key '
    'JOIN video_frames f ON f.video_frame_key = b.video_frame_key '
    'WHERE t.photo_key = :photo AND t.best_still_box_key IS NOT NULL AND f.still_key IS NOT NULL '
    'ORDER BY f.t_s, t.track_no LIMIT :cap'
)


async def vehicle_stills(
    session: AsyncSession, photo_key: int
) -> tuple[uuid.UUID | None, list[VehicleStill]]:
    """The video's public id and its vehicle tracks that have a best still still kept, in still order: the tracks by
    the primary key ``(photo_key, track_no)``, the box by its key, the frame by its key. ``None`` for the id when no
    track qualifies."""
    rows = list(await session.execute(_VEHICLES, {'photo': photo_key, 'cap': STILLS_MAX}))
    stills = [
        VehicleStill(
            r.track_no,
            r.best_still_box_key,
            r.video_frame_key,
            r.still_key,
            r.t_s,
            (r.box[0], r.box[1], r.box[2], r.box[3]),
        )
        for r in rows
    ]
    return (rows[0].image_id if rows else None), stills


async def plate_mode_for_share(session: AsyncSession, project_id: uuid.UUID) -> PlateTextMode:
    """The effective plate mode, the project's privacy row locked ``FOR SHARE`` until the transaction ends: a change
    of the mode (a ``PUT`` on the row) waits for the write that holds the lock, and a write that comes after it sees
    the new mode. A project with no row reads as the default."""
    row = (
        await session.execute(
            select(PrivacyPolicy.plate_mode)
            .where(PrivacyPolicy.project_id == project_id)
            .with_for_update(read=True)
        )
    ).first()
    return effective_mode(None if row is None else row.plate_mode)


_PARENTS = text(
    'SELECT still_box_key FROM video_still_boxes WHERE still_box_key = ANY(:keys) ORDER BY still_box_key FOR SHARE'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def lock_parents(session: AsyncSession, keys: Sequence[int]) -> set[int]:
    """The vehicle boxes of ``keys`` that still exist, locked ``FOR SHARE`` by their primary key until the transaction
    ends: a window that rewrites the object boxes of its frames deletes them (and the plates under them), so the plates
    found for a box that is gone are not written."""
    rows = await session.execute(_PARENTS, {'keys': sorted(set(keys))})
    return {r.still_box_key for r in rows}


__all__ = [
    'KIND',
    'STILLS_MAX',
    'VehicleStill',
    'lock_parents',
    'plate_mode_for_share',
    'vehicle_stills',
    'videos_needing_reads',
]
