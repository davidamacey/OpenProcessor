"""The redaction track of one video for a surface (plan 15 section 4.9, query Q13).

The spans come from the stored samples (:mod:`src.domain.redaction_track`): each sampled frame's faces, and each
vehicle track's per-sample boxes with the plate's place inside them. One answer covers at most
:data:`~src.db.repos.redact_box_reads.FRAMES_PER_PAGE` sampled frames starting at ``from_s`` and reads at most
:data:`~src.db.repos.redact_box_reads.FACE_ROWS_CAP` face boxes; ``next_from_s`` names where the next page starts
(the sampled frame after the last one covered, which the spans of the last frame look ahead to).

Fail closed: while the analyses that find the boxes have not settled, or a vehicle track lacks its per-sample
boxes, the answer is ``pending`` with no spans and the player does not start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.library_plates import PLATE_VEHICLE_MIN_PX, VEHICLE_CLASSES
from src.db.repos import library_video_reads, redact_box_reads as reads
from src.domain.redaction_track import (
    FaceBox,
    Kind,
    Style,
    display_spans,
    has_no_samples,
    track_samples,
)
from src.schemas.curation.privacy_display import RedactSpan, VideoRedaction
from src.services.privacy.redact_boxes import is_settled, ledger_kinds, surface_styles


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


def _answer(
    interval_s: float, spans: list[RedactSpan], *, pending: bool, next_from_s: float | None
) -> VideoRedaction:
    return VideoRedaction(
        interval_s=interval_s, spans=spans, pending=pending, next_from_s=next_from_s
    )


async def read_redaction_of_video(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID, *, from_s: float = 0.0
) -> VideoRedaction | None:
    """The spans of the video ``image_id`` for the project's in-app styles (inside the caller's ``project_tx``);
    ``None`` for an id the library does not hold as a video."""
    video = await library_video_reads.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    return await read_video_redaction(
        session, project, video['photo_key'], await surface_styles(session, project), from_s=from_s
    )


async def read_video_redaction(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    styles: Mapping[Kind, Style],
    *,
    from_s: float = 0.0,
) -> VideoRedaction | None:
    """The spans of the video ``photo_key`` for ``styles`` from ``from_s`` on (inside the caller's ``project_tx``);
    ``None`` when the key is no video of the library."""
    video = (await reads.video_rows(session, project, [photo_key])).get(photo_key)
    if video is None:
        return None
    if not styles:
        return _answer(video.interval_s, [], pending=False, next_from_s=None)
    states = await reads.ledger_states(
        session, project, [photo_key], ledger_kinds(styles, video=True)
    )
    if not is_settled(states.get(photo_key, {}), ledger_kinds(styles, video=True)):
        return _answer(video.interval_s, [], pending=True, next_from_s=None)
    times = await reads.frame_times(
        session, project, photo_key, from_s=from_s, cap=reads.FRAMES_PER_PAGE + 1
    )
    if not times:
        return _answer(video.interval_s, [], pending=False, next_from_s=None)
    until_s = times[reads.FRAMES_PER_PAGE] if len(times) > reads.FRAMES_PER_PAGE else None
    faces: list[FaceBox] = []
    if 'face' in styles:
        faces = await reads.frame_faces(
            session,
            project,
            photo_key,
            from_s=from_s,
            to_s=times[-1],
            cap=reads.FACE_ROWS_CAP + 1,
        )
        if len(faces) > reads.FACE_ROWS_CAP and faces[-1].t_s > times[0]:
            until_s = faces[-1].t_s
            faces = [f for f in faces if f.t_s < until_s]
    vehicles = []
    if 'plate' in styles:
        rows = await reads.video_tracks(
            session, project, photo_key, VEHICLE_CLASSES, from_s=from_s, to_s=times[-1]
        )
        stills = await reads.best_stills(
            session,
            project,
            [r.best_still_box_key for r in rows if r.best_still_box_key is not None],
        )
        vehicles = reads.vehicle_tracks_of(rows, stills)
        if has_no_samples(vehicles):
            return _answer(video.interval_s, [], pending=True, next_from_s=None)
    samples = track_samples(
        faces, vehicles, frame_px=video.frame_px, search_min_px=PLATE_VEHICLE_MIN_PX
    )
    spans = display_spans(samples, times, video.interval_s, styles, from_s=from_s, until_s=until_s)
    wire = [
        RedactSpan(kind=s.kind, style=s.style, t0_s=s.t0_s, t1_s=s.t1_s, box=list(s.box))
        for s in sorted(spans, key=lambda s: (s.t0_s, s.kind))
    ]
    return _answer(video.interval_s, wire, pending=False, next_from_s=until_s)
