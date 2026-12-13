"""``GET {L}/videos/{image_id}``: a video's facts for the player: size as displayed, codec words, the
types the player tests, and the track the map uses.

The codec rules are :mod:`src.domain.video_codec` (one copy); this module maps their dataclasses to the
wire models and adds what is not a codec rule: the bitrate and the route of the file.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.config.media import MediaSettings
from src.config.project_context import project_api_base
from src.db.repos import (
    library_video_reads as reads,
    video_dispatch_reads as dispatch_reads,
    video_trim_reads,
)
from src.db.session import project_tx
from src.domain import processing_words, video_words
from src.domain.derived_keys import cache_key
from src.domain.stage_choice import ChoiceError
from src.domain.video_analysis import WINDOW_MAX_S, analysis_state, windows_of
from src.domain.video_choice import VIDEO_STAGES, analysed_video_choice
from src.domain.video_codec import ProbeSpec, codec_label, display_size, facts_of_row, probe_specs
from src.domain.video_track_time import iso_utc
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video import (
    AnalysedWith,
    ProbeAudio,
    ProbeType,
    ProbeVideo,
    VideoDetail,
)
from src.schemas.curation.library_video_analysis import VideoAnalysis
from src.services.curation import processing_store
from src.services.curation.image_facts import stored_file_name, thumbnail_url
from src.services.library.photo_detail import stored_folder
from src.services.library.query import library_scope
from src.services.library.video import captions, highlights, storyboard_files
from src.services.library.video.engine_state import analysis_running
from src.services.library.video.objects import objects_of_video
from src.services.library.video.track import choose_track
from src.services.library.video.transcript_link import read_transcript, with_speakers
from src.services.library.video.trims import trim_wire
from src.services.privacy import redact_boxes


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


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
        poster_t_s=row.poster_t_s,
    )


def _poster_url(
    video: Mapping[str, Any], analysis: dispatch_reads.AnalysisRow | None
) -> str | None:
    """The poster is the video's thumbnail rendition (the analysis writes it under the video's own id), served
    by the photo thumbnail route with the cache key of the content; ``None`` until the analysis made one."""
    if analysis is None or analysis.poster_t_s is None:
        return None
    return thumbnail_url(
        project_api_base(),
        to_wire(video['image_id']),
        cache_key(video['content_sha256'], video['imohash']),
    )


async def analysed_with(
    session: AsyncSession, project_id: uuid.UUID, video: Mapping[str, Any]
) -> AnalysedWith | None:
    """What the stored analysis of the video ran, or ``None`` for a video not analyzed yet (or whose record
    cannot be read). A video analyzed before choices were recorded says so."""
    if video['analysed_stages'] is None:
        return None
    try:
        ran = analysed_video_choice(
            video['analysed_stages'],
            video['analysed_choice'],
            video['sample_every_s'],
            faces_allowed=True,
        )
    except ChoiceError:
        return None
    recorded = video['analysed_choice'] is not None
    try:
        library = (await processing_store.read_video_in_tx(session, project_id)).choice
        differs = (library.stages, library.detector, library.classes, library.sample_every_s) != (
            ran.stages,
            ran.detector,
            ran.classes,
            ran.sample_every_s,
        )
    except processing_store.StoredChoiceInvalidError:
        differs = True  # the library's choice cannot be read, so the two cannot be shown to match
    models = (video['analysed_choice'] or {}).get('models') or {}
    return AnalysedWith(
        stages=[processing_words.VIDEO.stage_labels[s] for s in VIDEO_STAGES if s in ran.stages],
        detector=models.get('object') if recorded else None,
        sample_every_s=ran.sample_every_s,
        keep_stills=ran.keep_stills,
        differs_from_library=differs,
        note=None if recorded else video_words.UNRECORDED_WORDS,
    )


async def _storyboard_url(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID, video: Mapping[str, Any]
) -> str | None:
    """The scrubbing previews' track once a whole one is recorded, and never while faces or plates are blurred or
    covered: the sheets are pictures with no box of their own (the routes refuse them as well)."""
    if storyboard_files.recorded(video['storyboard']) is None:
        return None
    if await redact_boxes.surface_styles(session, project_id):
        return None
    return f'{project_api_base()}/library/videos/{to_wire(image_id)}/storyboard.vtt'


async def read_video_detail(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID, *, transcode_on: bool
) -> VideoDetail | None:
    """The detail of a video, or ``None`` for a video this library does not hold. The session is inside
    ``project_tx``. ``transcode_on`` is whether the server offers a GPU transcode
    (``OP_MEDIA_TRANSCODE=nvenc``)."""
    video = await reads.video_by_image_id(session, project_id, image_id)
    if video is None:
        return None
    scope = await library_scope(session, project_id)
    policy = scope.location_policy or 'store'
    choice = await choose_track(session, project_id, video, policy)
    facts = facts_of_row(video)
    size = display_size(facts)
    analysis = await dispatch_reads.analysis_row(session, project_id, image_id)
    transcript = await read_transcript(session, project_id, video['photo_key'])
    detail = VideoDetail(
        image_id=to_wire(image_id),
        file_name=stored_file_name(video['source_identifier'], video['path']),
        folder=stored_folder(video['source_identifier'], video['path']),
        taken_local=video['taken_local'],
        start_utc=None if video['start_utc'] is None else iso_utc(video['start_utc']),
        duration_s=video['duration_s'],
        start_offset_s=video['start_offset_s'],
        width=None if size is None else size[0],
        height=None if size is None else size[1],
        rotation_deg=video['rotation_deg'] or 0,
        frame_rate=video['frame_rate'],
        bitrate_bps=_bitrate_bps(video),
        codec_label=codec_label(facts),
        file_path=f'{project_api_base()}/library/videos/{to_wire(image_id)}/file',
        probe_types=[probe_type(s) for s in probe_specs(facts, transcode_on)],
        has_track=bool(choice.rows),
        track_id=str(choice.rows[0]['track_id']) if choice.rows else None,
        analysis=None
        if analysis is None
        else build_analysis(analysis, on=await analysis_running()),
        poster_url=_poster_url(video, analysis),
        objects=await objects_of_video(session, project_id, video['photo_key']),
        captions=await captions.tracks_of_video(session, project_id, image_id, video['photo_key']),
        storyboard_url=await _storyboard_url(session, project_id, image_id, video),
        transcript=transcript,
        trim=trim_wire(await video_trim_reads.trim_of(session, project_id, video['photo_key'])),
        highlight=await highlights.highlight_view(session, project_id, scope, video['photo_key']),
        analysed_with=await analysed_with(session, project_id, video),
    )
    named = await with_speakers(session, video['photo_key'], detail.captions)
    return detail.model_copy(update={'captions': named})


async def read_detail_for_route(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> VideoDetail | None:
    """:func:`read_video_detail` in its own ``project_tx``, with the server's transcode setting: what a route
    that changes a video answers with."""
    async with project_tx(session, project_id):
        return await read_video_detail(
            session,
            project_id,
            image_id,
            transcode_on=MediaSettings.from_env().transcode == 'nvenc',
        )
