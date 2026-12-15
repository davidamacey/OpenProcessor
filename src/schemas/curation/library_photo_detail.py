"""Wire models of one photo's detail: ``GET {L}/photos/{image_id}`` and the parts its info panel and viewer draw.

Split out of ``library_organise`` by concern: the filter, selection, tile, summary and timeline stay there; what
only the photo's own page shows is here. The photo's capture, place and object counts are ``library_organise``'s,
which the tile shares. ``WIRE_MODELS`` is every model of the file; the exporter writes them into
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.domain import phone_words
from src.domain.motion_photo import MotionRefusalCode
from src.schemas.curation.library_organise import (
    ALBUM_ID,
    BOX,
    FACE_ID,
    IMAGE_ID,
    PERSON_ID,
    WIRE_BASES,
    CaptureWire,
    ExclusionLevel,
    FileRole,
    MediaKind,
    ObjectCount,
    Pick,
    PlaceWire,
    SourceState,
    collect_wire_models,
)
from src.schemas.curation.phone_hints import PhotoHint
from src.schemas.curation.privacy_display import RedactBox
from src.schemas.curation.wire_base import LibraryResponse, example, sample


class PhotoText(LibraryResponse):
    model_config = example(ocr='TAP Air Portugal', available=True, failure=None, retry_scope=None)

    ocr: str = Field(description='The text read in the photo; empty when none.')
    available: bool = Field(
        description='False while the text has not been read yet, and when the read failed (see `failure`).'
    )
    failure: str | None = Field(
        default=None,
        description='A plain sentence that says why the read failed; null unless it did.',
    )
    retry_scope: Literal['ocr'] | None = Field(
        default=None,
        description='The reprocess scope that reads the text again (`POST /images/{image_id}/reprocess` with '
        '`scopes: [retry_scope]`); null when the read did not fail or no scope applies to this item.',
    )


PlateTextState = Literal['off', 'pending', 'done', 'none_found']


class PhotoPlateText(LibraryResponse):
    """What the plate reading found in a photo, for the info panel's one line. The readings
    themselves come from `GET {L}/photos/{image_id}/plate_text`."""

    model_config = example(state='done', count=2, to_check=1, hidden=False)

    state: PlateTextState = Field(
        description='`off` while plate reading is off for the library, `pending` until the photo '
        'has been read, `done` when it holds a reading, `none_found` when it was read and holds none.'
    )
    count: int = Field(ge=0, description='Readings of the photo; 0 while `off`.')
    to_check: int = Field(
        ge=0, description='Readings whose two readers disagree: the person is asked to check them.'
    )
    hidden: bool = Field(
        default=False,
        description='True while the in-app display action of plates is `blur` or `hide`: `count` and `to_check` '
        'are 0 and no reading is served.',
    )


class AlbumRef(LibraryResponse):
    model_config = example(album_id=ALBUM_ID, title='Portugal 2019')

    album_id: str
    title: str


class PhotoAnnotations(LibraryResponse):
    model_config = example(
        favourite=False, pick='none', archived=False, hidden=False, locked=False, trashed_at=None
    )

    favourite: bool
    pick: Pick
    archived: bool
    hidden: bool
    locked: bool = Field(
        description='The photo or video is in the locked folder. Only a session that unlocked the folder is answered a locked item at all.'
    )
    trashed_at: str | None


class PhotoSignalWire(LibraryResponse):
    """One scored signal of a photo, with the model that made it."""

    model_config = example(value=0.82, model='sharpness', version='1')

    value: float | str
    model: str
    version: str


class PhotoFileWire(LibraryResponse):
    """One other file of a photo: motion clip, edited copy, recipe, raw file or sidecar."""

    model_config = example(
        role='raw',
        display_name='IMG_0042.RAF',
        size_bytes=25_400_000,
        format='RAF',
        path='/curation/files/raw',
    )

    role: FileRole
    display_name: str
    size_bytes: int = Field(description='The size of the file as stored, in bytes.')
    format: str = Field(
        description='The kind of file in words: JPEG, HEIC, CR2, AAE; empty if none.'
    )
    path: str = Field(description='The served path of the file.')


class PhotoPersonWire(LibraryResponse):
    model_config = example(person_id=PERSON_ID, name='Ana', age_years=7)

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')
    age_years: int | None = Field(
        default=None,
        ge=0,
        description='Their age when the photo was taken; null without a birth year or a date.',
    )


class PhotoFaceWire(LibraryResponse):
    """One face of a photo, for the viewer's face boxes."""

    model_config = example(face_id=FACE_ID, box=BOX, person_id=PERSON_ID, name='Ana')

    face_id: str
    box: list[float] = Field(min_length=4, max_length=4, description='Normalized x1, y1, x2, y2.')
    person_id: str | None
    name: str | None


class PhotoMotion(LibraryResponse):
    """The refusal of a motion photo's clip, served on its detail."""

    model_config = example(
        code='outside_file',
        note='The motion clip is listed outside the file, so it was not taken out.',
    )

    code: MotionRefusalCode = Field(
        description="The check's refusal: a clip that lies outside the file, is not a video, is too large or is "
        'in a form not supported yet.'
    )
    note: str = Field(description='The served sentence for `code`.')


class ImageLevel(LibraryResponse):
    """One level of a photo's picture pyramid: a whole-frame picture of the photo at one size."""

    model_config = example(
        url=f'/curation/projects/holiday/images/{IMAGE_ID}/file?max_dim=2560&c=ab12',
        width=2560,
        height=1920,
    )

    url: str = Field(
        description='The served path of the picture (the preview, or the image file route with `max_dim`).'
    )
    width: int = Field(gt=0, description='The width of the picture in pixels.')
    height: int = Field(gt=0, description='The height of the picture in pixels.')


FocusKind = Literal['face', 'subject']


class FocusTarget(LibraryResponse):
    """A place the viewer can zoom to: a face, or the photo's main subject."""

    model_config = example(kind='face', box=BOX, label='Sharpest face')

    kind: FocusKind = Field(
        description='`face` for a face of the photo, `subject` for its main detection.'
    )
    box: list[float] = Field(min_length=4, max_length=4, description='Normalized x1, y1, x2, y2.')
    label: str = Field(description='Served words that name the target.')


class CompareFact(LibraryResponse):
    """One measured signal of a photo, in words."""

    model_config = example(label='Sharpness', value='412', text='Sharpness of the whole photo: 412')

    label: str = Field(description='What is measured; the same label on every member that has it.')
    value: str = Field(description='The value as printed, with its unit.')
    text: str = Field(description='The fact as one sentence.')


class ExcludedBy(LibraryResponse):
    """An exclusion rule that covers a photo, served on its detail."""

    model_config = example(
        rule_id='6e2a9c1d-3b7f-4f08-8a5d-2f4c1b9d7e30', level='show_less', reason_label='Ana'
    )

    rule_id: str
    level: ExclusionLevel
    reason_label: str = Field(description='Served: why the rule covers the photo.')


class PhotoDetail(LibraryResponse):
    """One photo with its provenance."""

    model_config = example(
        image_id=IMAGE_ID,
        file_name='IMG_0042.JPG',
        file_size_bytes=4_200_000,
        file_format='JPEG',
        folder='Trips/2019',
        source_state='present',
        width=4000,
        height=3000,
        capture=sample(CaptureWire),
        place=sample(PlaceWire),
        objects=[sample(ObjectCount)],
        text=sample(PhotoText),
        plate_text=sample(PhotoPlateText),
        title=None,
        caption=None,
        machine_caption='a dog running on a beach',
        machine_caption_model='Qwen3-VL-4B',
        keywords=['Travel/Portugal'],
        albums=[sample(AlbumRef)],
        annotations=sample(PhotoAnnotations),
        signals={'sharpness': sample(PhotoSignalWire)},
        track_id=None,
        near_dup_group_id=None,
        preview_url=f'/curation/projects/holiday/library/photos/{IMAGE_ID}/preview',
        file_url=f'/curation/projects/holiday/images/{IMAGE_ID}/file',
        people=[sample(PhotoPersonWire)],
        files=[sample(PhotoFileWire)],
        faces=[sample(PhotoFaceWire)],
        excluded_by=[sample(ExcludedBy)],
        has_text_lines=True,
        panorama=None,
        motion=None,
        media_kind='photo',
        hdr_kind='gain_map',
        hdr_label=phone_words.HDR_KIND_WORDS['gain_map'],
        phone_hints=[sample(PhotoHint)],
        redact=[],
        redact_pending=False,
        faces_hidden=False,
        focus=[sample(FocusTarget)],
        levels=[sample(ImageLevel)],
        quality_facts=[sample(CompareFact)],
    )

    image_id: str
    file_name: str
    file_size_bytes: int = Field(
        description="The size of the photo's own (original) file in bytes."
    )
    file_format: str = Field(description='The kind of the original file in words: JPEG, HEIC, CR2.')
    folder: str
    source_state: SourceState
    width: int
    height: int
    capture: CaptureWire = Field(description='Effective capture; its `*_source` fields say whence.')
    place: PlaceWire | None
    objects: list[ObjectCount]
    text: PhotoText
    plate_text: PhotoPlateText
    title: str | None
    caption: str | None
    machine_caption: str | None = Field(
        default=None,
        description='A short caption a vision model on this computer wrote for the photo in the background; apart '
        "from the person's own `caption`, which it never replaces. Null while the library's `machine_captions` "
        'setting is off and for a photo not captioned yet.',
    )
    machine_caption_model: str | None = Field(
        default=None,
        description='The name of the model that wrote `machine_caption`, for the label that says the text is the '
        "model's; null with `machine_caption`.",
    )
    keywords: list[str] = Field(description='Keyword paths.')
    albums: list[AlbumRef]
    annotations: PhotoAnnotations
    signals: dict[str, PhotoSignalWire]
    track_id: str | None
    near_dup_group_id: str | None
    preview_url: str
    file_url: str
    people: list[PhotoPersonWire]
    files: list[PhotoFileWire]
    faces: list[PhotoFaceWire]
    excluded_by: list[ExcludedBy] = Field(
        default_factory=list, description='The rules that cover the photo; empty when none.'
    )
    has_text_lines: bool = Field(
        default=False, description='Text lines with boxes can be had from `photos/{id}/text`.'
    )
    panorama: Literal['equirectangular'] | None = Field(
        default=None,
        description='The 360-degree kind: the GPano XMP `ProjectionType` value '
        '(https://developers.google.com/streetview/spherical-metadata); else null.',
    )
    media_kind: MediaKind = Field(
        default='photo', description='`video` for a video file; the viewer opens the video page.'
    )
    motion: PhotoMotion | None = Field(
        default=None,
        description='Why the clip of a motion photo was not taken out of the file; null for every other photo.',
    )

    hdr_kind: phone_words.HdrKind | None = Field(
        default=None, description="Read from the file's tags; null until the photo has been read."
    )
    hdr_label: str | None = Field(
        default=None, description='Served words for `hdr_kind`; else null.'
    )
    phone_hints: list[PhotoHint] = Field(
        default_factory=list,
        description="What phones read in the photo, after the server's own values and never merged "
        'into them; empty when none.',
    )
    redact: list[RedactBox] = Field(
        default_factory=list,
        description='The boxes to blur or cover while the in-app display action of faces or plates is '
        '`blur` or `hide`; empty under `show`. A video carries the boxes of its poster frame.',
    )
    redact_pending: bool = Field(
        default=False,
        description='True while the analysis that finds the boxes of a covered subject has not settled: '
        'draw a placeholder instead of the picture.',
    )
    faces_hidden: bool = Field(
        default=False,
        description='True while the in-app display action of faces is `blur` or `hide`: `faces` and `people` '
        'are empty.',
    )
    focus: list[FocusTarget] = Field(
        default_factory=list,
        description='Where the viewer can zoom to, in order: the faces by sharpness (only with faces on, only faces '
        'of at least 32 px, only while the in-app action of faces is `show`), then the main subject of the photo.',
    )
    levels: list[ImageLevel] = Field(
        default_factory=list,
        description="The picture pyramid, smallest first: the preview, then the editor's whole-frame levels up to the "
        "first one at or above the photo's long side. A video has none.",
    )
    quality_facts: list[CompareFact] = Field(
        default_factory=list,
        description='Why the photo is soft, and how many of its judged main faces smile, as served sentences. No '
        'smile fact while faces are off or the in-app action of faces is not `show`; no eyes fact exists.',
    )


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
