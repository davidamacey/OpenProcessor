"""Wire models of video analysis, its moments, people, captions, trim, highlight and clip.

Spec: chapter 14 ``INTERFACE.md`` sections 10 to 12. Every sentence a person reads is a served
field (``src/domain/video_words.py`` holds the tables); no state word is fixed in the frontend.
A video is addressed by its ``image_id`` (decision D1); no integer key is on the wire. The base
classes and example helpers come from ``library_organise`` (one copy); a job route answers
``JobRefWire`` (``config_common``).

Routes (``{L}`` is ``/curation/projects/{project}/library``):

``GET  {L}/videos/{image_id}/moments?q=``     ``VideoMoments``
``GET  {L}/videos/{image_id}/frame?t_s=``      a JPEG (the still a moment shows)
``GET  {L}/videos/{image_id}/people``         ``VideoPeople``
``GET  {L}/videos/{image_id}/face_tracks``    ``VideoFaceTracks``
``PUT  {L}/videos/{image_id}/trim``           body ``VideoTrimEdit``, answers ``VideoDetail``
``POST {L}/videos/{image_id}/clip``           body ``VideoClipRequest``, answers ``JobRefWire``
``GET  {L}/videos/{image_id}/clip``           ``VideoClipState``

``VideoAnalysis``, ``CaptionTrack``, ``VideoTrim`` and ``VideoHighlight`` are fields of
``VideoDetail`` (``library_video``). The caption track route answers WebVTT, not a model.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.domain.video_words import TRANSCRIPT_STATE_WORDS
from src.schemas.curation.library_organise import (
    FACE_ID,
    IMAGE_ID,
    PERSON_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.library_people import FaceState


VideoAnalysisState = Literal['off', 'waiting', 'analysing', 'done', 'refused']
VideoRefusal = Literal[
    'video_unreadable',
    'video_codec',
    'video_too_long',
    'video_too_large',
    'video_corrupt',
    'video_engine_failed',
]
MomentWhy = Literal['picture', 'text', 'caption', 'object']
CaptionSource = Literal['embedded', 'sidecar', 'speech']
TranscriptState = Literal[
    'off', 'not_connected', 'no_audio', 'waiting', 'transcribing', 'done', 'failed'
]
ClipSource = Literal['trim', 'highlight']
ClipState = Literal['none', 'waiting', 'running', 'done', 'failed']

MAX_SPANS_PER_VIDEO = 200
MAX_PEOPLE_PER_VIDEO = 50
MAX_FACE_TRACKS_PER_PAGE = 200
MAX_OBJECTS_PER_VIDEO = 50
MAX_SPEAKERS_PER_TRACK = 50
MAX_CAPTION_TRACKS = 20
MAX_HIGHLIGHT_REASONS = 8

_LIB = '/curation/projects/holiday/library'
CAPTION_ID = '4b8f3a1e-2c5d-4e6f-9a7b-1d0c3e5f7a92'


def _starts_before_it_ends(start_s: float, end_s: float) -> None:
    if end_s <= start_s:
        raise ValueError('a span ends after it starts')


# --- the analysis of one video ------------------------------------------------------------


class VideoAnalysis(LibraryResponse):
    """Where the analysis of one video stands, in words."""

    model_config = example(
        state='analysing',
        words='Analyzing this video.',
        progress=0.4,
        windows_done=2,
        windows_total=5,
        refusal=None,
        analysed_at=None,
        eta_words='About 2 minutes left.',
        poster_t_s=None,
    )

    state: VideoAnalysisState
    words: str = Field(
        description='The served sentence for `state`, or for `refusal` when refused.'
    )
    progress: float | None = Field(
        ge=0, le=1, description='Share of the windows done; null before the first window is known.'
    )
    windows_done: int = Field(ge=0)
    windows_total: int | None = Field(ge=0, description='Null until the length is known.')
    refusal: VideoRefusal | None = Field(description='Why the video was refused; null otherwise.')
    analysed_at: str | None = Field(description='UTC time the last window was stored; else null.')
    eta_words: str | None = Field(
        default=None,
        description='Served words for the time left on this video while it is analyzed, e.g. '
        '`About 2 minutes left.`; null when it is not running or no estimate is known.',
    )
    poster_t_s: float | None = Field(
        default=None,
        ge=0,
        description='The second of the frame chosen as the poster of this video; null before the '
        'analysis has chosen one.',
    )


# --- moments: the spans of a video a search matches ----------------------------------------


class VideoMoment(LibraryResponse):
    """One span of a video a search matched, and the second to open the player at."""

    model_config = example(
        t_s=41.0,
        time_words='0:41',
        start_s=40.0,
        end_s=42.0,
        why='picture',
        why_words='What is in the picture matches.',
        frame_url=f'{_LIB}/videos/{IMAGE_ID}/frame?t_s=41.0',
    )

    t_s: float = Field(ge=0, description='The best second of the span: where the player opens.')
    time_words: str = Field(description='`t_s` as clock words, e.g. `0:41`.')
    start_s: float = Field(ge=0)
    end_s: float
    why: MomentWhy
    why_words: str = Field(description='The served sentence for `why`.')
    frame_url: str = Field(
        description='The still of the frame at `t_s` (`GET {L}/videos/{image_id}/frame?t_s=`): the '
        'scrubbing tile that covers the second, or the poster when the video has no scrubbing '
        'previews yet. A tile shows it in place of the poster.'
    )

    @model_validator(mode='after')
    def _span(self) -> Self:
        _starts_before_it_ends(self.start_s, self.end_s)
        return self


class VideoMoments(LibraryResponse):
    """``GET {L}/videos/{image_id}/moments?q=``: the spans of this video the query matches."""

    model_config = example(
        image_id=IMAGE_ID,
        q='kids on the beach',
        moments=[sample(VideoMoment)],
        note='',
    )

    image_id: str
    q: str = Field(description='The query as it was understood.')
    moments: list[VideoMoment] = Field(
        max_length=MAX_SPANS_PER_VIDEO, description='Best first; at most 200.'
    )
    note: str = Field(description='The served sentence when there is none; empty otherwise.')


# --- people: who is in a video, and when --------------------------------------------------


class VideoPersonSpan(LibraryResponse):
    """A stretch of the video in which one person is seen (one face track)."""

    model_config = example(start_s=12.0, end_s=20.0, words='0:12 to 0:20')

    start_s: float = Field(ge=0)
    end_s: float
    words: str = Field(description='The span as clock words.')

    @model_validator(mode='after')
    def _span(self) -> Self:
        _starts_before_it_ends(self.start_s, self.end_s)
        return self


class VideoPerson(LibraryResponse):
    model_config = example(
        person_id=PERSON_ID,
        name='Ana',
        cover_url=f'{_LIB}/people/{PERSON_ID}/cover',
        spans=[sample(VideoPersonSpan)],
    )

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')
    cover_url: str | None
    spans: list[VideoPersonSpan] = Field(
        max_length=MAX_SPANS_PER_VIDEO, description='In time order; at most 200.'
    )


class VideoPeople(LibraryResponse):
    """``GET {L}/videos/{image_id}/people``: the people of one video, eligibility applied."""

    model_config = example(image_id=IMAGE_ID, people=[sample(VideoPerson)], note='')

    image_id: str
    people: list[VideoPerson] = Field(max_length=MAX_PEOPLE_PER_VIDEO)
    note: str = Field(
        description='The served sentence when no one is listed, e.g. not yet analyzed; else empty.'
    )


class VideoFaceTrack(LibraryResponse):
    """One face track of a video: a stretch in which the tracker followed one face, whoever it is."""

    model_config = example(
        track_no=3,
        start_s=12.0,
        end_s=20.0,
        exemplar_face_id=FACE_ID,
        person_id=PERSON_ID,
        state='assigned',
    )

    track_no: int = Field(
        description='The track within this video (with `image_id` it names the track).'
    )
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0, description='Equals `start_s` for a face seen in one sample only.')
    exemplar_face_id: str = Field(
        description='The face that stands for the track; its tile is `GET {L}/faces/{face_id}/thumbnail`.'
    )
    person_id: str | None = Field(
        description='The person who holds the exemplar (`assigned` or `confirmed`); null otherwise.'
    )
    state: FaceState | None = Field(
        description='What the grouping made of the exemplar; null while it has not been placed.'
    )

    @model_validator(mode='after')
    def _span(self) -> Self:
        if self.end_s < self.start_s:
            raise ValueError('a track does not end before it starts')
        return self


class VideoFaceTracks(LibraryResponse):
    """``GET {L}/videos/{image_id}/face_tracks``: the face tracks of one video in track order, a page at a time."""

    model_config = example(
        image_id=IMAGE_ID, tracks=[sample(VideoFaceTrack)], next_cursor=None, note=''
    )

    image_id: str
    tracks: list[VideoFaceTrack] = Field(
        max_length=MAX_FACE_TRACKS_PER_PAGE, description='By `track_no`; at most 200 a page.'
    )
    next_cursor: str | None = Field(
        description='Pass it back as `cursor` for the next page; null on the last page.'
    )
    note: str = Field(
        description='The served sentence when the first page is empty, e.g. not yet analyzed; else empty.'
    )


# --- objects: what is seen in a video, and when ---------------------------------------------


class VideoObjectSpan(VideoPersonSpan):
    """A stretch of the video in which one object is seen (one tracker track)."""


class VideoObject(LibraryResponse):
    """One class of object found in a video; the class is a name, never an index."""

    model_config = example(
        class_name='dog',
        words='A dog, seen 3 times.',
        spans=[sample(VideoObjectSpan)],
    )

    class_name: str
    words: str = Field(description='Served: the class and how often it is seen.')
    spans: list[VideoObjectSpan] = Field(
        max_length=MAX_SPANS_PER_VIDEO, description='In time order; at most 200.'
    )


class VideoTranscript(LibraryResponse):
    """Where the transcript of one video stands, in words."""

    model_config = example(state='waiting', words=TRANSCRIPT_STATE_WORDS['waiting'])

    state: TranscriptState
    words: str = Field(description='The served sentence for `state`.')


# --- captions -----------------------------------------------------------------------------


class CaptionTrack(LibraryResponse):
    """One caption track of a video, offered to the player as a WebVTT text track.

    A `speech` track is the transcript OpenTranscribe returned; each of its cues names the speaker
    as a WebVTT voice tag (`<v Ana>`), and `speakers` lists those names. An embedded or sidecar
    track has no speakers.
    """

    model_config = example(
        caption_id=CAPTION_ID,
        source='sidecar',
        language='en',
        label='English',
        source_words='Subtitle file beside the video',
        cue_count=212,
        url=f'{_LIB}/videos/{IMAGE_ID}/captions/{CAPTION_ID}.vtt',
        speakers=[],
    )

    caption_id: str
    source: CaptionSource
    language: str | None = Field(description='A BCP 47 tag; null when the file names none.')
    label: str = Field(description='The track name the captions menu shows.')
    source_words: str = Field(description='The served words for `source`.')
    cue_count: int = Field(ge=0)
    url: str = Field(description='The WebVTT route (`text/vtt`); pass through `resolveApiUrl`.')
    speakers: list[str] = Field(
        default_factory=list,
        max_length=MAX_SPEAKERS_PER_TRACK,
        description='The speaker names of a `speech` track, in order of first speech; else empty.',
    )


# --- trim, highlight, clip ----------------------------------------------------------------


class VideoTrim(LibraryResponse):
    """The span a person kept; the original is never changed."""

    model_config = example(start_s=3.0, end_s=18.5, revision=2, words='Keeps 0:03 to 0:18.')

    start_s: float = Field(ge=0)
    end_s: float
    revision: int = Field(ge=0, description='Edit against it: `VideoTrimEdit.expected_revision`.')
    words: str

    @model_validator(mode='after')
    def _span(self) -> Self:
        _starts_before_it_ends(self.start_s, self.end_s)
        return self


class VideoTrimEdit(LibraryWire):
    """``PUT {L}/videos/{image_id}/trim``: keep this span. 422 `video_trim_range` outside the
    duration or shorter than the minimum; 409 on a revision mismatch."""

    model_config = example(start_s=3.0, end_s=18.5, expected_revision=2)

    start_s: float = Field(ge=0)
    end_s: float
    expected_revision: int = Field(ge=0)

    @model_validator(mode='after')
    def _span(self) -> Self:
        _starts_before_it_ends(self.start_s, self.end_s)
        return self


class VideoHighlight(LibraryResponse):
    """The best span of a video (3 to 15 seconds), chosen from its pictures and sound."""

    model_config = example(
        start_s=71.0,
        end_s=79.0,
        score=0.82,
        reasons=['A face in view', 'Sharp pictures'],
        words='The best 8 seconds, from 1:11.',
    )

    start_s: float = Field(ge=0)
    end_s: float
    score: float
    reasons: list[str] = Field(
        max_length=MAX_HIGHLIGHT_REASONS, description='Served words: why this span was chosen.'
    )
    words: str

    @model_validator(mode='after')
    def _span(self) -> Self:
        _starts_before_it_ends(self.start_s, self.end_s)
        return self


class VideoClipRequest(LibraryWire):
    """``POST {L}/videos/{image_id}/clip``: save a copy of the trim or of the highlight."""

    model_config = example(source='highlight')

    source: ClipSource


class VideoClipState(LibraryResponse):
    """``GET {L}/videos/{image_id}/clip``: the saved copy, or its job."""

    model_config = example(
        state='done',
        source='highlight',
        file_url=f'{_LIB}/videos/{IMAGE_ID}/clip/file',
        duration_s=8.0,
        words='The copy is saved.',
    )

    state: ClipState
    source: ClipSource | None = Field(description='Null when no copy was asked for.')
    file_url: str | None = Field(description='The saved copy; null until `state` is `done`.')
    duration_s: float | None
    words: str


WIRE_MODELS = collect_wire_models(__name__, globals())
