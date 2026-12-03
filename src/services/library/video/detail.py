"""``GET {L}/videos/{image_id}``: a video's facts for the player: size as displayed, codec words, the
types the player tests, and the track the map uses.

The codec rules are :mod:`src.domain.video_codec` (one copy); this module maps their dataclasses to the
wire models and adds what is not a codec rule: the bitrate and the route of the file.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.config.video_engine import analysis_enabled
from src.db.repos import library_video_reads as reads, video_dispatch_reads as dispatch_reads
from src.domain import video_words
from src.domain.video_analysis import WINDOW_MAX_S, analysis_state, windows_of
from src.domain.video_codec import ProbeSpec, VideoFacts, codec_label, display_size, probe_specs
from src.domain.video_track_time import iso_utc
from src.schemas.curation.library_video import ProbeAudio, ProbeType, ProbeVideo, VideoDetail
from src.schemas.curation.library_video_analysis import VideoAnalysis
from src.services.library.query import library_scope
from src.services.library.video import captions, storyboard_files
from src.services.library.video.objects import objects_of_video
from src.services.library.video.track import choose_track
from src.services.library.video.transcript_link import read_transcript, with_speakers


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


def build_analysis(row: dispatch_reads.AnalysisRow, *, on: bool) -> VideoAnalysis:
    """Where a video's analysis stands, in the served words (the tile and the jobs page say the same)."""
    started = bool(row.analysed_to_s and row.analysed_to_s > 0)
    state = analysis_state(
        on=on, analysed=row.analysed_at is not None, started=started, ledger_state=row.state
    )
    total = windows_of(row.duration_s)
    reached = row.analysed_to_s or 0.0
    done = total if state == 'done' else min(int(reached // WINDOW_MAX_S), total)
    refusal = row.reason if state == 'refused' and row.reason in video_words.REFUSAL_WORDS else None
    progress = None
    if row.duration_s:
        progress = 1.0 if state == 'done' else min(reached / row.duration_s, 1.0)
    return VideoAnalysis(
        state=state,
        words=video_words.REFUSAL_WORDS[refusal]
        if refusal
        else video_words.ANALYSIS_STATE_WORDS[state],
        progress=progress,
        windows_done=done,
        windows_total=total or None,
        refusal=refusal,
        analysed_at=None if row.analysed_at is None else row.analysed_at.isoformat(),
        eta_words=None,
    )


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
    analysis = await dispatch_reads.analysis_row(session, project_id, image_id)
    transcript = await read_transcript(session, project_id, video['photo_key'])
    detail = VideoDetail(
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
        analysis=None if analysis is None else build_analysis(analysis, on=analysis_enabled()),
        objects=await objects_of_video(session, project_id, video['photo_key']),
        captions=await captions.tracks_of_video(session, project_id, image_id, video['photo_key']),
        storyboard_url=None
        if storyboard_files.recorded(video['storyboard']) is None
        else f'{project_api_base()}/library/videos/{image_id}/storyboard.vtt',
        transcript=transcript,
    )
    named = await with_speakers(session, video['photo_key'], detail.captions)
    return detail.model_copy(update={'captions': named})
