"""Wire models of "a video on the map": the playable video, its position over time, the playback plan.

Spec: chapter 4 ``INTERFACE.md`` section 15.2. The base classes and example helpers come from
``library_organise`` (one copy). Every sentence a person reads is a served ``note``; the codec
strings are built by ``src/domain/video_codec.py`` and served here, never made up by the frontend.
Probe members follow W3C Media Capabilities (``VideoConfiguration``, ``TransferFunction``).
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from src.domain.video_words import TRANSCRIPT_STATE_WORDS
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    CountedPage,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    PageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.library_video_analysis import (
    MAX_CAPTION_TRACKS,
    MAX_OBJECTS_PER_VIDEO,
    CaptionTrack,
    VideoAnalysis,
    VideoHighlight,
    VideoObject,
    VideoTranscript,
    VideoTrim,
)
from src.schemas.curation.processing import VideoChoiceBody, VideoStage


ProbeKey = Literal['original', 'remux', 'transcode']
PreparedMode = Literal['remux', 'transcode']
TrackAlignment = Literal['sample_time', 'utc', 'none']
VideoTrackState = Literal['ok', 'no_track', 'not_stored', 'no_time', 'outside']
PlaybackMode = Literal['direct', 'remux', 'transcode', 'none']
PlaybackState = Literal['ready', 'not_started', 'preparing', 'failed', 'unavailable']
TransferFunction = Literal['srgb', 'pq', 'hlg']

MAX_PROBE_KEYS = 3

VIDEO_IMAGE_ID = '8c1d2f4e6a3b4e579b0c2d7e5f1a4c33'
TRACK_ID = '6e4b7b52-0f1e-4c0c-9a5e-2f1f3c8d7a10'
VIDEO_PATH = f'/curation/projects/demo/library/videos/{VIDEO_IMAGE_ID}/file'
HEVC_VIDEO = 'video/mp4; codecs="hvc1.2.4.L153.B0"'
HEVC_AND_AAC = 'video/mp4; codecs="hvc1.2.4.L153.B0, mp4a.40.2"'


# --- the probe: what the player asks the browser ----------------------------------


class ProbeVideo(LibraryResponse):
    """A Media Capabilities ``VideoConfiguration``: the five required members and the transfer."""

    model_config = example(
        content_type=HEVC_VIDEO,
        width=3840,
        height=2160,
        bitrate=45_000_000,
        framerate=29.97,
        transfer_function='srgb',
    )

    content_type: str = Field(
        description='One codec only (Media Capabilities MIME validity), e.g. `video/mp4; codecs="avc1.640028"`.'
    )
    width: int = Field(description='The coded size, as the decoder sees it.')
    height: int
    bitrate: int = Field(
        description='Bits per second; size times 8 over duration when the stream states none.'
    )
    framerate: float
    transfer_function: TransferFunction | None


class ProbeAudio(LibraryResponse):
    model_config = example(content_type='audio/mp4; codecs="mp4a.40.2"')

    content_type: str


class ProbeType(LibraryResponse):
    """One way to play the video, with what the player tests to know if the browser can."""

    model_config = example(
        key='original',
        mime=HEVC_AND_AAC,
        alt_mime=None,
        decoding_type='file',
        video=sample(ProbeVideo),
        audio=sample(ProbeAudio),
    )

    key: ProbeKey
    mime: str = Field(
        description='For `canPlayType` and `isTypeSupported`; `video/mp4` alone when the video string is unknown.'
    )
    alt_mime: str | None = Field(
        description='Transcode only: the native HLS type, for browsers with no Media Source.'
    )
    decoding_type: Literal['file', 'media-source']
    video: ProbeVideo | None = Field(
        description='Null when a required fact is unknown; then only `canPlayType` decides.'
    )
    audio: ProbeAudio | None = Field(
        description='Null when there is no audio or its string is unknown.'
    )


# --- what ran on a video, and how it is analyzed again -------------------------------


class AnalysedWith(LibraryResponse):
    """What the stored analysis of a video ran."""

    model_config = example(
        stages=['Objects', 'Text in pictures'],
        detector='yolo26_small_trt',
        sample_every_s=2.0,
        keep_stills=False,
        differs_from_library=False,
        note=None,
    )

    stages: list[str] = Field(description='The served labels of the tasks that ran.')
    detector: str | None = Field(
        description='The object model that ran; null when objects did not.'
    )
    sample_every_s: float
    keep_stills: bool
    differs_from_library: bool = Field(
        description="Whether the library's video choice now asks for something else (or cannot be read)."
    )
    note: str | None = Field(
        description='A sentence when what ran is not known exactly (analyzed before choices were recorded).'
    )


class LibraryDefault(LibraryWire):
    """The choice that clears a video's own: it follows the library's video choice again."""

    model_config = example(library_default=True)

    library_default: Literal[True]


class VideoAnalyseRequest(LibraryWire):
    """``POST {L}/videos/analyse``: which videos to analyze again and with what. Exactly one of `selection` (the
    videos a person picked) and `missing_stage` (the library's analyzed videos that follow its choice and lack
    that stage: the backfill a Processing write offers)."""

    model_config = example(selection=sample(LibrarySelection), confirm_losses=False)

    selection: LibrarySelection | None = None
    missing_stage: VideoStage | None = None
    choice: VideoChoiceBody | LibraryDefault | None = Field(
        default=None,
        description="The tasks for these videos, stored as each video's own choice; `{library_default: true}` "
        'clears it; null keeps what each video has. Not with `missing_stage`.',
    )
    confirm_losses: bool = Field(
        default=False,
        description='Go on although the run would replace or drop stored results (the 409 lists them). Not with '
        '`missing_stage`: an automatic pass never confirms.',
    )

    @model_validator(mode='after')
    def _one_target(self) -> Self:
        if (self.selection is None) == (self.missing_stage is None):
            raise ValueError('give exactly one of selection and missing_stage')
        if self.missing_stage is not None and (self.choice is not None or self.confirm_losses):
            raise ValueError('missing_stage takes no choice and no confirm_losses')
        return self


class VideoReanalysisLoss(LibraryResponse):
    """Stored results a re-analysis would replace or drop, and how many videos it touches."""

    model_config = example(
        kind='detector_replaced',
        stage='detect',
        sentence='Another object detector would replace the objects already found in 3 videos.',
        videos=3,
    )

    kind: Literal['stage_not_runnable', 'faces_off', 'detector_replaced', 'classes_narrowed']
    stage: VideoStage
    sentence: str
    videos: int = Field(ge=1)


class VideoAnalyseStarted(JobRefWire):
    """The answer of a re-analysis: the job of the first video, how many were opened, and the videos left alone
    because a run would drop stored results (an automatic pass records them and never confirms)."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra=example(
            kind='library_video_analyse',
            kind_label='Video analysis',
            id='3f2b8c1e-5d6a-4e0b-9c7d-1a2b3c4d5e6f',
            label='Video analysis',
            started_at=None,
            videos=12,
            skipped=[sample(VideoReanalysisLoss)],
            more_remain=False,
        )['json_schema_extra'],
    )

    videos: int = Field(ge=1)
    skipped: list[VideoReanalysisLoss] = Field(default_factory=list)
    more_remain: bool = Field(
        default=False,
        description='A backfill opens at most 1,000 videos a request: more of the library lack the stage; send it again.',
    )


class VideoAnalyseSkipped(LibraryResponse):
    """The answer of an automatic request (`missing_stage`) that opened nothing because a run would drop stored results
    of every video it found: no job was started, the videos are recorded as left alone and are not read again."""

    model_config = example(videos=0, skipped=[sample(VideoReanalysisLoss)], more_remain=False)

    videos: Literal[0]
    skipped: list[VideoReanalysisLoss]
    more_remain: bool = Field(
        description='More of the library lack the stage; send the request again.'
    )


class VideoAnalysePreview(LibraryResponse):
    """``POST {L}/videos/analyse/preview``: what the request would do, nothing written."""

    model_config = example(videos=12, losses=[sample(VideoReanalysisLoss)], more_remain=False)

    videos: int = Field(ge=0, description='How many videos would be opened.')
    losses: list[VideoReanalysisLoss]
    more_remain: bool = Field(
        description='A backfill reads at most 1,000 videos a request: more of the library lack the stage.'
    )


# --- the video ----------------------------------------------------------------------


class VideoDetail(LibraryResponse):
    model_config = example(
        image_id=VIDEO_IMAGE_ID,
        file_name='drone-flight.mp4',
        folder='Trips/2026',
        taken_local='2026-06-14T10:12:00',
        start_utc='2026-06-14T08:12:00Z',
        duration_s=245.3,
        start_offset_s=0.0,
        width=2160,
        height=3840,
        rotation_deg=90,
        frame_rate=29.97,
        bitrate_bps=45_000_000,
        codec_label='HEVC (H.265)',
        file_path=VIDEO_PATH,
        probe_types=[sample(ProbeType)],
        has_track=True,
        track_id=TRACK_ID,
        analysis=sample(VideoAnalysis),
        poster_url=f'/curation/projects/demo/images/{IMAGE_ID}/thumbnail',
        storyboard_url=f'/curation/projects/demo/library/videos/{IMAGE_ID}/storyboard.vtt',
        captions=[sample(CaptionTrack)],
        objects=[sample(VideoObject)],
        transcript=sample(VideoTranscript),
        trim=sample(VideoTrim),
        highlight=sample(VideoHighlight),
        analysed_with=sample(AnalysedWith),
    )

    image_id: str
    file_name: str
    folder: str = Field(
        description='The folder part of the name the file has in its source, as the photo detail serves it; empty when the name has none.'
    )
    taken_local: str | None
    start_utc: str | None = Field(
        description='Media time 0 in UTC; null when the capture time has no known offset.'
    )
    duration_s: float | None
    start_offset_s: float | None = Field(
        description='Seconds from the start of the original file timeline to the presentation start, which every '
        'time of this API counts from. A player whose element reports a duration that includes it adds it to a time '
        'before seeking and takes it off a time it reads (`timelineShift.ts`); null when the boxes of the file were '
        'not read.'
    )
    width: int | None = Field(description='Display size: the coded size with the rotation applied.')
    height: int | None
    rotation_deg: Literal[0, 90, 180, 270] = Field(description='0 when unknown.')
    frame_rate: float | None
    bitrate_bps: int | None
    codec_label: str | None = Field(description='Served words, e.g. `HEVC (H.265), 10-bit HDR`.')
    file_path: str = Field(
        description='The full path the browser requests for the original (pass through `resolveApiUrl`).'
    )
    probe_types: list[ProbeType] = Field(
        description='`original` always; `remux` when the file needs it; `transcode` when the server offers it.'
    )
    has_track: bool
    track_id: str | None = Field(
        description='The track the map uses: the embedded one, else the covering GPX track.'
    )
    analysis: VideoAnalysis | None = Field(
        default=None, description='Where the analysis stands; null until the video is queued.'
    )
    poster_url: str | None = Field(
        default=None, description='The poster frame; null until the analysis made it.'
    )
    storyboard_url: str | None = Field(
        default=None,
        description='The WebVTT metadata track of the scrubbing previews; null until made, and null while the '
        'in-app display action of faces or plates is `blur` or `hide`.',
    )
    captions: list[CaptionTrack] = Field(
        default_factory=list, max_length=MAX_CAPTION_TRACKS, description='Caption tracks, if any.'
    )
    objects: list[VideoObject] = Field(
        default_factory=list,
        max_length=MAX_OBJECTS_PER_VIDEO,
        description='The object classes found in the video, most seen first; at most 50.',
    )
    transcript: VideoTranscript = Field(
        default_factory=lambda: VideoTranscript(state='off', words=TRANSCRIPT_STATE_WORDS['off']),
        description='Where the speech transcript stands; its cues are the `speech` caption track.',
    )
    trim: VideoTrim | None = Field(
        default=None, description='The span the person kept; null when never trimmed.'
    )
    highlight: VideoHighlight | None = Field(
        default=None, description='The best span of the video; null until chosen.'
    )
    analysed_with: AnalysedWith | None = Field(
        default=None, description='What the stored analysis ran; null until the video is analyzed.'
    )


# --- the position over time -----------------------------------------------------------


class VideoTrackPoint(LibraryResponse):
    model_config = example(
        t_s=12.5, lat=38.72, lon=-9.14, alt_m=61.0, speed_mps=8.2, heading_deg=140.0
    )

    t_s: float = Field(description="Seconds on the video's media timeline (`currentTime`).")
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None
    heading_deg: float | None


class VideoTrackSegment(LibraryResponse):
    """The marker is interpolated only inside one segment."""

    model_config = example(
        points=[
            sample(VideoTrackPoint),
            {**sample(VideoTrackPoint), 't_s': 13.5, 'lat': 38.7201, 'lon': -9.1398},
        ]
    )

    points: list[VideoTrackPoint] = Field(description='In `t_s` order.')


class VideoTrack(LibraryResponse):
    model_config = example(
        image_id=VIDEO_IMAGE_ID,
        track_id=TRACK_ID,
        source_kind='video',
        state='ok',
        alignment='sample_time',
        note='',
        empty_title='',
        no_map_title='No map for this library',
        no_map_note='The video still plays.',
        source_label='GPS from the video',
        source_caption="From the video's own GPS",
        gap_note='No position was recorded at this moment.',
        interpolate=True,
        covered_from_s=0.0,
        covered_to_s=245.0,
        bbox=[-9.14, 38.72, -9.1398, 38.7201],
        segments=[sample(VideoTrackSegment)],
        thinned=False,
    )

    image_id: str
    track_id: str | None
    source_kind: str | None = Field(description='`video` or `gpx`, as the track card says.')
    state: VideoTrackState
    alignment: TrackAlignment
    note: str = Field(description='The served sentence for the state; empty when `ok`.')
    empty_title: str = Field(
        description='The served title above `note` where the route is missing; empty when `ok`.'
    )
    no_map_title: str = Field(
        description='The served title where the library has no map to draw the route on.'
    )
    no_map_note: str = Field(description='The served sentence under `no_map_title`.')
    source_label: str | None = Field(
        description='Served chip words for where the positions come from, e.g. `GPS from the video` or '
        '`GPS from lisbon_walk.gpx`; null unless `state` is `ok`.'
    )
    source_caption: str | None = Field(
        description='The same source as a caption line under the map; null unless `state` is `ok`.'
    )
    gap_note: str = Field(description='The served sentence for a moment outside every segment.')
    interpolate: bool = Field(description='False when positions are rounded: sit on the last fix.')
    covered_from_s: float | None
    covered_to_s: float | None
    bbox: list[float] | None = Field(
        min_length=4, max_length=4, description='West, south, east, north of the served points.'
    )
    segments: list[VideoTrackSegment]
    thinned: bool = Field(description='Points were dropped to stay within the bound.')


class VideoAlong(LibraryResponse):
    model_config = example(
        image_id=VIDEO_IMAGE_ID,
        file_name='drone-flight.mp4',
        start_utc='2026-06-14T08:12:00Z',
        duration_s=245.3,
        offset_s=312.0,
    )

    image_id: str
    file_name: str
    start_utc: str
    duration_s: float | None
    offset_s: float = Field(description='The video start minus the track start, in seconds.')


class TrackVideosQuery(PageQuery):
    """The paging query of the videos along a track."""


class TrackVideos(CountedPage):
    model_config = page_example(videos=[sample(VideoAlong)])

    videos: list[VideoAlong]


# --- the playback plan ----------------------------------------------------------------


class PlaybackQuery(LibraryWire):
    """``GET .../playback``: what the browser answered yes to, and what the player tried in vain."""

    model_config = example(supported=['original', 'remux'], failed=[])

    supported: list[ProbeKey] = Field(
        default_factory=list,
        max_length=MAX_PROBE_KEYS,
        description='The probe keys the browser said yes to; none when it said yes to none (an empty list is '
        'no parameter in a query string).',
    )
    failed: list[ProbeKey] = Field(
        default_factory=list,
        max_length=MAX_PROBE_KEYS,
        description='Keys that gave no picture: an error, or a width of 0 after the metadata.',
    )

    @field_validator('supported', 'failed')
    @classmethod
    def _listed_once(cls, value: list[ProbeKey]) -> list[ProbeKey]:
        if len(set(value)) != len(value):
            raise ValueError('a probe key is listed once')
        return value


class PlaybackRequest(LibraryWire):
    """``POST .../playback``: start or join the preparation of one mode."""

    model_config = example(mode='remux')

    mode: PreparedMode


class PlaybackPlan(LibraryResponse):
    model_config = example(
        mode='remux',
        state='preparing',
        media='video',
        url=f'/curation/projects/demo/library/videos/{VIDEO_IMAGE_ID}/remux',
        mime='video/mp4',
        ready_s=None,
        duration_s=245.3,
        retry_after_s=2,
        can_retry=False,
        note='Preparing this video for your browser.',
    )

    mode: PlaybackMode
    state: PlaybackState
    media: Literal['video', 'hls'] | None = Field(description='Which media element to mount.')
    url: str | None
    mime: str | None
    ready_s: float | None = Field(
        description='Seconds ready while preparing, read from the playlist.'
    )
    duration_s: float | None
    retry_after_s: int | None = Field(description='Poll interval while preparing.')
    can_retry: bool = Field(description='A failed preparation may be asked again now.')
    note: str = Field(description='The served sentence for the state.')


class MotionPlayback(PlaybackPlan):
    """``GET {L}/photos/{image_id}/motion/playback``: how to play a Live Photo's clip. The plan is
    the one a video gets (same decision, same sentences); `image_id` is the still it belongs to."""

    model_config = example(
        **sample(PlaybackPlan), image_id=IMAGE_ID, probe_types=[sample(ProbeType)]
    )

    image_id: str
    probe_types: list[ProbeType] = Field(
        description='What the browser tests to answer the GET query, as a video serves them; '
        'empty for a clip whose facts were never stored and in the POST answer.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
