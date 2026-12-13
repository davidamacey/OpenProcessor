"""The plates read in one video and its kept stills, for the video's detail panel (plan 15 section 4.5).

A reading is a ``region`` box of a vehicle track's best still. While the library's effective plate mode is ``off`` both
reads refuse with 400 ``plate_text_off``, as every plate read does. Inside the caller's ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.repos import library_video_reads as videos, video_plate_view_reads as reads
from src.domain.text_consensus import TEXT_CHOICE_AGREE
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video_plates import VideoPlate, VideoPlateReading, VideoPlates
from src.services.library import plate_text_filter
from src.services.privacy.cover_redaction import covers_by_frame, served
from src.services.privacy.redact_boxes import PhotoRedaction


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.video.stills import ReadStill


def still_url(image_id: uuid.UUID, t_s: float) -> str:
    """The route of the kept still of the frame at ``t_s`` seconds of a video."""
    return f'{project_api_base()}/library/videos/{to_wire(image_id)}/still?t_ms={round(t_s * 1000)}'


def _reading(row: Mapping[str, Any]) -> VideoPlateReading:
    agreement = (
        'disagree'
        if row['text_disagreement']
        else 'agree'
        if row['text_choice'] == TEXT_CHOICE_AGREE
        else 'single'
    )
    return VideoPlateReading(
        text=row['text'],
        tier=row['text_tier'],
        agreement=agreement,
        texts=row['texts'] if agreement == 'disagree' else None,
        reader=row['text_reader'],
    )


async def plates_of_video(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> VideoPlates | None:
    """The plates read in the video, or ``None`` for a video this library does not show.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
    """
    await plate_text_filter.require_reading_on(session, project)
    video = await videos.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    found = await reads.plates_of_video(session, project, video['photo_key'])
    covers = await covers_by_frame(
        session,
        project,
        [(video['photo_key'], float(r['still_t_s'])) for r in found if r['still_kept']],
    )
    return VideoPlates(
        tracks=[
            VideoPlate(
                track_no=r['track_no'],
                class_name=r['class_name'],
                start_s=float(r['start_s']),
                end_s=float(r['end_s']),
                reading=_reading(r),
                still_url=still_url(image_id, r['still_t_s']) if r['still_kept'] else None,
                box=[float(v) for v in r['box']],
                **served(
                    covers[(video['photo_key'], float(r['still_t_s']))]
                    if r['still_kept']
                    else PhotoRedaction()
                ),
            )
            for r in found
        ]
    )


async def kept_still(
    session: AsyncSession,
    project: uuid.UUID,
    image_id: uuid.UUID,
    t_ms: int,
    read_still: ReadStill,
) -> bytes | None:
    """The JPEG of the kept still of the frame at ``t_ms``, or ``None`` when the video is not shown or the frame has
    none. Plate reading must be on: the still is the picture a plate was read on.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
    """
    await plate_text_filter.require_reading_on(session, project)
    video = await videos.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    key = await reads.still_key_at(session, project, video['photo_key'], t_ms)
    return None if key is None else await read_still(key)
