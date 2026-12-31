"""Wire models of the slideshow timeline (``memory_timeline/1``): the stored edit of a memory's movie and the
two routes that read and write it.

Split out of ``library_create`` (which holds the memories, music and renders) when the chapter lines joined and
that module reached the file-size cap; the model names and the routes are unchanged. ``src/domain/memory_timeline.py``
is the document's rules; these are its wire shape. The timeline document is one model shared by the request and
the answer, so it has no field with a default (the exporter refuses a model whose request and answer shapes differ).
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from src.domain.memory_timeline import Motion, move_of
from src.schemas.curation.library_create import TRACK_ID, RenderPreset
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.wire_base import StoredText


Transition = Literal['cut', 'dissolve', 'slide']
MotionKind = Literal['still', 'pan', 'push_in', 'pull_out']
MAX_CELLS = 3
MAX_TIMELINE_SHOTS = 500
_RECT = Annotated[list[float], Field(min_length=4, max_length=4)]


def _corners(rect: list[float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = rect
    return x0, y0, x1, y1


_PREVIEW = f'/curation/projects/holiday/library/photos/{IMAGE_ID}/preview'


# --- the slideshow timeline (`memory_timeline/1`) --------------------------------------


class TimelineMotion(LibraryWire):
    """Pan and zoom: a start and an end rectangle, `[x0, y0, x1, y1]`, normalized."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [
                {
                    'from': [0.0, 0.05, 1.0, 0.95],
                    'to': [0.08, 0.1, 0.92, 0.9],
                    'kind': 'push_in',
                }
            ]
        },
    )

    from_: _RECT = Field(alias='from')
    to: _RECT
    kind: MotionKind | None = Field(
        default=None,
        description='What the move is: `still`, `pan` (a window of one size slides), `push_in` or '
        '`pull_out`. Read from the rectangles by the server; a value sent is checked against them.',
    )

    @model_validator(mode='after')
    def _inside_the_frame(self) -> Self:
        for x0, y0, x1, y1 in (self.from_, self.to):
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(
                    'a rectangle is [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1, same for y'
                )
        kind = move_of(Motion(_corners(self.from_), _corners(self.to)))
        if self.kind is not None and self.kind != kind:
            raise ValueError(f'the rectangles make a {kind}, not a {self.kind}')
        self.kind = kind
        return self


class TimelineMusic(LibraryWire):
    model_config = example(
        track_id=TRACK_ID, start_s=0.0, gain_db=-3.0, fade_in_s=1.0, fade_out_s=2.5
    )

    track_id: str
    start_s: float = Field(ge=0)
    gain_db: float
    fade_in_s: float = Field(ge=0)
    fade_out_s: float = Field(ge=0)


class TimelineTitleCard(LibraryWire):
    model_config = example(title='Lisbon, June 2026', subtitle='5 days', duration_s=3.0)

    title: StoredText
    subtitle: StoredText | None
    duration_s: float = Field(gt=0)


class TimelineEndCard(LibraryWire):
    model_config = example(lines=['Music: Dawn by A. Artist, CC0'], duration_s=3.0)

    lines: list[StoredText] = Field(max_length=10)
    duration_s: float = Field(gt=0)


class TimelineClip(LibraryWire):
    """A shot that plays a span of a video instead of showing a still."""

    model_config = example(image_id=IMAGE_ID, start_s=71.0, end_s=79.0, with_sound=True)

    image_id: str = Field(description='The video, by its image id.')
    start_s: float = Field(ge=0, description='Where in the video the clip starts.')
    end_s: float
    with_sound: bool = Field(description='Its own sound plays and the music is ducked under it.')

    @model_validator(mode='after')
    def _span(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError('a clip ends after it starts')
        return self


class TimelineSplit(LibraryWire):
    """A shot that shares its frame with the shots next to it: cell `slot` of `of` photos."""

    model_config = example(slot=0, of=2)

    slot: int = Field(ge=0, lt=MAX_CELLS)
    of: int = Field(ge=2, le=MAX_CELLS)

    @model_validator(mode='after')
    def _inside(self) -> Self:
        if self.slot >= self.of:
            raise ValueError('a cell is a slot below the number of photos')
        return self


class TimelineShot(LibraryWire):
    model_config = example(
        image_id=IMAGE_ID,
        start_s=3.0,
        duration_s=2.4,
        transition='dissolve',
        transition_s=0.5,
        motion=sample(TimelineMotion),
        chapter_title=None,
        chapter_card_s=None,
        caption=None,
        clip=None,
        split=None,
    )

    image_id: str
    start_s: float = Field(ge=0)
    duration_s: float = Field(gt=0)
    transition: Transition
    transition_s: float = Field(ge=0)
    motion: TimelineMotion
    chapter_title: StoredText | None
    chapter_card_s: float | None = Field(
        default=None,
        gt=0,
        description="Set on a chapter's first shot: seconds its title stands over the picture.",
    )
    caption: StoredText | None
    split: TimelineSplit | None = Field(
        default=None,
        description='Set when the shot is one cell of a frame that holds two or three photos at once; '
        'the cells are consecutive shots, numbered from 0, and the frame plays from the first '
        "cell's start to the last cell's end.",
    )
    clip: TimelineClip | None = Field(
        default=None,
        description='Set when the shot plays a video span; `image_id` is then the video.',
    )


class TimelineDocument(LibraryWire):
    """The stored edit: title card, shots, end card, music, preset."""

    model_config = example(
        version=1,
        preset='landscape_1080p',
        fps=30,
        music=sample(TimelineMusic),
        title_card=sample(TimelineTitleCard),
        items=[sample(TimelineShot)],
        end_card=sample(TimelineEndCard),
    )

    version: Literal[1]
    preset: RenderPreset
    fps: int = Field(ge=1, le=120)
    music: TimelineMusic | None
    title_card: TimelineTitleCard | None
    items: list[TimelineShot] = Field(max_length=MAX_TIMELINE_SHOTS)
    end_card: TimelineEndCard | None

    @model_validator(mode='after')
    def _frames_are_whole(self) -> Self:
        """Every shared frame is a run of consecutive shots numbered 0..of-1, all saying the same `of`."""
        run: list[TimelineSplit] = []
        for shot in [*self.items, None]:
            cell = None if shot is None else shot.split
            if run and (cell is None or cell.slot == 0):
                if [c.slot for c in run] != list(range(run[0].of)) or {c.of for c in run} != {
                    run[0].of
                }:
                    raise ValueError(
                        'a shared frame is a run of consecutive shots, one for each cell'
                    )
                run = []
            if cell is not None:
                run.append(cell)
        return self


class MemoryTimeline(LibraryResponse):
    """``GET {L}/memories/{memory_id}/timeline`` (and the answer of the `PUT`)."""

    model_config = example(
        timeline=sample(TimelineDocument),
        beats=[0.0, 0.5, 1.0, 1.5],
        preview_urls={IMAGE_ID: _PREVIEW},
        revision=2,
    )

    timeline: TimelineDocument = Field(
        description='Shots of photos no longer eligible are left out when served.'
    )
    beats: list[float] = Field(description='Beat times of the chosen track, in seconds.')
    preview_urls: dict[str, str] = Field(description='A served preview per `image_id`.')
    revision: int


class MemoryTimelineWrite(LibraryWire):
    """``PUT {L}/memories/{memory_id}/timeline``: 409 on a stale revision, 422 on a photo that is
    no longer eligible."""

    model_config = example(timeline=sample(TimelineDocument), expected_revision=2)

    timeline: TimelineDocument
    expected_revision: int = Field(ge=0)


WIRE_MODELS = collect_wire_models(__name__, globals())
