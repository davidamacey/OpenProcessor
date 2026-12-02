"""``GET {L}/videos/{image_id}``: a video's facts for the player: size as displayed, codec words, the
types the player tests, and the track the map uses.

The codec rules are :mod:`src.domain.video_codec` (one copy); this module maps their dataclasses to the
wire models and adds what is not a codec rule: the bitrate and the route of the file.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.repos import library_video_reads as reads
from src.domain.video_codec import ProbeSpec, VideoFacts, codec_label, display_size, probe_specs
from src.domain.video_track_time import iso_utc
from src.schemas.curation.library_video import ProbeAudio, ProbeType, ProbeVideo, VideoDetail
from src.services.library.query import library_scope
from src.services.library.video.track import choose_track


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


def video_facts(video: Mapping[str, Any]) -> VideoFacts:
    """The stream columns of a ``library_videos`` row as the codec rules read them."""
    return VideoFacts(
        container=video['container'],
        codec=video['codec'],
        codec_string=video['codec_string'],
        audio_codec=video['audio_codec'],
        bit_depth=video['bit_depth'],
        transfer=video['transfer'],
        width=video['width'],
        height=video['height'],
        rotation_deg=video['rotation_deg'],
        frame_rate=video['frame_rate'],
        size_bytes=video['size_bytes'],
        duration_s=video['duration_s'],
    )


def probe_type(spec: ProbeSpec) -> ProbeType:
    """One probe the player tests, as served."""
    return ProbeType(
        key=spec.key,
        mime=spec.mime,
        alt_mime=spec.alt_mime,
        decoding_type=spec.decoding_type,
        video=None if spec.video is None else ProbeVideo(**asdict(spec.video)),
        audio=None if spec.audio is None else ProbeAudio(**asdict(spec.audio)),
    )


def _bitrate_bps(video: Mapping[str, Any]) -> int | None:
    duration = video['duration_s']
    if duration is None or duration <= 0:
        return None
    bitrate: int = round(video['size_bytes'] * 8 / duration)
    return bitrate


async def read_video_detail(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID, *, transcode_on: bool
) -> VideoDetail | None:
    """The detail of a video, or ``None`` for a video this library does not hold. The session is inside
    ``project_tx``. ``transcode_on`` is whether the server offers a GPU transcode
    (``OP_MEDIA_TRANSCODE=nvenc``)."""
    video = await reads.video_by_image_id(session, project_id, image_id)
    if video is None:
        return None
    policy = (await library_scope(session, project_id)).location_policy or 'store'
    choice = await choose_track(session, project_id, video, policy)
    facts = video_facts(video)
    size = display_size(facts)
    return VideoDetail(
        image_id=str(image_id),
        file_name=video['path'].rsplit('/', 1)[-1],
        taken_local=video['taken_local'],
        start_utc=None if video['start_utc'] is None else iso_utc(video['start_utc']),
        duration_s=video['duration_s'],
        width=None if size is None else size[0],
        height=None if size is None else size[1],
        rotation_deg=video['rotation_deg'] or 0,
        frame_rate=video['frame_rate'],
        bitrate_bps=_bitrate_bps(video),
        codec_label=codec_label(facts),
        file_path=f'{project_api_base()}/library/videos/{image_id}/file',
        probe_types=[probe_type(s) for s in probe_specs(facts, transcode_on)],
        has_track=bool(choice.rows),
        track_id=str(choice.rows[0]['track_id']) if choice.rows else None,
    )
