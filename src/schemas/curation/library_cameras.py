"""Wire models of the camera clocks: the bodies of a library and the seconds each clock is off.

Routes (``{L}`` is ``/curation/projects/{project}/library``):

``GET  {L}/cameras``                            ``Cameras``
``PUT  {L}/cameras/{camera_id}/clock``          body ``CameraClockEdit``, answers ``CameraClockResult``
``POST {L}/cameras/clock_from_pair``            body ``ClockPairRequest``, answers ``ClockFromPair``

A body is named by ``camera_id``, a UUID that is the digest of its key (``src/domain/camera_clock.py``): it carries no
serial, and the list shows only the last characters of one. Every sentence is served; the frontend holds none.
"""

from __future__ import annotations

from pydantic import Field, NaiveDatetime

from src.domain.camera_clock import MAX_OFFSET_SECONDS, MAX_SEGMENTS
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)


CAMERA_ID = '0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa'
MAX_CAMERAS_PER_PAGE = 200


class ClockSegment(LibraryWire):
    """One segment of a body's clock as a person sets it: the photos taken in `[raw_from, raw_to)` by the camera's own
    time (an open end is no bound) are `offset_seconds` off. Positive moves them later."""

    model_config = example(raw_from=None, raw_to=None, offset_seconds=192)

    raw_from: NaiveDatetime | None = Field(
        default=None,
        description='The camera time the segment starts at, with no zone; null for no start.',
    )
    raw_to: NaiveDatetime | None = Field(
        default=None,
        description='The camera time the segment ends before, with no zone; null for no end.',
    )
    offset_seconds: int = Field(ge=-MAX_OFFSET_SECONDS, le=MAX_OFFSET_SECONDS)


class ShownSegment(LibraryResponse):
    """A stored segment with its words."""

    model_config = example(
        raw_from=None, raw_to=None, offset_seconds=192, words='All photos, 3 min 12 s later'
    )

    raw_from: str | None = Field(description='ISO 8601, no zone; null for no start.')
    raw_to: str | None = Field(description='ISO 8601, no zone; null for no end.')
    offset_seconds: int
    words: str = Field(description='Which photos the segment moves and by how much, served.')


class Camera(LibraryResponse):
    """A camera body of the library and its clock."""

    model_config = example(
        camera_id=CAMERA_ID,
        name='Canon EOS R5 (serial ending 4821)',
        serial_suffix='4821',
        segments=[sample(ShownSegment)],
        revision=7,
    )

    camera_id: str
    name: str = Field(
        description='The make and model, with the end of the serial when the file has one; served.'
    )
    serial_suffix: str | None = Field(
        description='Last four serial characters; null when the file has none.'
    )
    segments: list[ShownSegment] = Field(
        max_length=MAX_SEGMENTS,
        description='The clock, in order of the start; empty while the clock is right.',
    )
    revision: int = Field(
        description='Name it in `expected_revision` to change the clock; 0 while it has none.'
    )


class Cameras(LibraryResponse):
    """``GET {L}/cameras``: the bodies of the library, a page at a time."""

    model_config = example(cameras=[sample(Camera)], next_cursor=None)

    cameras: list[Camera] = Field(
        max_length=MAX_CAMERAS_PER_PAGE, description='In the order of the page, by name.'
    )
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class CameraClockEdit(LibraryWire):
    """``PUT {L}/cameras/{camera_id}/clock``: the whole clock of a body (none removes it). 409 `revision_conflict`
    when the clock changed since it was read; 422 for an offset out of bounds or ranges that overlap."""

    model_config = example(segments=[sample(ClockSegment)], expected_revision=0, dry_run=True)

    segments: list[ClockSegment] = Field(
        max_length=MAX_SEGMENTS, description='The new clock; empty removes it.'
    )
    expected_revision: int = Field(ge=0, description='The `revision` of the camera as it was read.')
    dry_run: bool = Field(
        default=False, description='Count what the clock would move and write nothing.'
    )


class CameraClockResult(LibraryResponse):
    """The answer of a clock edit: the clock as asked, the photos it reaches, and the operation and job when written."""

    model_config = example(
        dry_run=True,
        camera=sample(Camera),
        n_photos=1240,
        own_time_photos=3,
        reach='1,240 photos of this camera; 3 keep a time you set yourself and do not move.',
        sentence='Set the clock of Canon EOS R5 (serial ending 4821) 3 min 12 s later',
        op_id=None,
        job_id=None,
    )

    dry_run: bool
    camera: Camera = Field(
        description='The body with the clock as asked (on a dry run, what it would be).'
    )
    n_photos: int = Field(description='The photos of the body.')
    own_time_photos: int = Field(
        description='Of those, the photos whose time a person set one by one: the clock does not move them.'
    )
    reach: str = Field(
        description='Served; how many photos the clock reaches and how many keep their own time.'
    )
    sentence: str = Field(description='Served; what the operation does, as the History says it.')
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )
    job_id: str | None = Field(
        description='The job that moves the photos, the events and the stacks; null on a dry run.'
    )


class ClockPairRequest(LibraryWire):
    """``POST {L}/cameras/clock_from_pair``: two photos of one moment, one from the body whose clock is right."""

    model_config = example(reference_image_id=IMAGE_ID, image_id=IMAGE_ID)

    reference_image_id: str = Field(description='A photo from the body with the right clock.')
    image_id: str = Field(description='A photo of the same moment from the body to fix.')


class ClockFromPair(LibraryResponse):
    """The offset that makes the second photo agree with the first, and nothing written."""

    model_config = example(
        camera_id=CAMERA_ID,
        offset_seconds=192,
        words='3 min 12 s later',
        sentence='The clock of Canon EOS R5 is 3 min 12 s behind.',
    )

    camera_id: str = Field(description='The body of the second photo.')
    offset_seconds: int = Field(description='Positive: the body to fix runs behind.')
    words: str = Field(description='The offset in words, served.')
    sentence: str = Field(description='Served; what the pair shows.')


WIRE_MODELS = collect_wire_models(__name__, globals())
