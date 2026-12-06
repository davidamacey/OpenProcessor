"""Wire models of a video's moment and of the grids that carry one.

A moment is the span of a video where something was found and the second the player opens at. A
search names it, and so does every other list that finds a video by what is in it: a class, a
person, a smart album's rule, or the highlight a memory picked. Every list answers the one shape
(``MomentTile``, the field ``moment``), so a tile and the viewer read one thing. The tile models
live here, apart from ``library_video_analysis``, because the lists that carry them (the memory
among them) are imported by the models that file imports. The base classes come from
``library_organise``.

The still a moment shows is a window on a storyboard sheet (``FrameTile``): the sheet is served by
``GET {L}/videos/{image_id}/storyboard/{n}.jpg``, the client places it behind a window the size of a tile.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    CountedPage,
    LibraryResponse,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.wire_base import examples


MomentWhy = Literal['picture', 'text', 'caption', 'object', 'person', 'highlight']

_LIB = '/curation/projects/holiday/library'


def starts_before_it_ends(start_s: float, end_s: float) -> None:
    if end_s <= start_s:
        raise ValueError('a span ends after it starts')


class FrameTile(LibraryResponse):
    """The storyboard tile that shows a second of a video: the sheet it is on, its rectangle on the sheet and
    the sheet's size, all in pixels."""

    model_config = example(
        sheet_url=f'{_LIB}/videos/{IMAGE_ID}/storyboard/0.jpg',
        x=1280,
        y=0,
        w=160,
        h=90,
        sheet_w=1600,
        sheet_h=900,
    )

    sheet_url: str
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    sheet_w: int = Field(gt=0)
    sheet_h: int = Field(gt=0)


class VideoMoment(LibraryResponse):
    """One span of a video a search matched, and the second to open the player at."""

    model_config = example(
        t_s=41.0,
        time_words='0:41',
        start_s=40.0,
        end_s=42.0,
        why='picture',
        why_words='What is in the picture matches.',
        frame=sample(FrameTile),
    )

    t_s: float = Field(ge=0, description='The best second of the span: where the player opens.')
    time_words: str = Field(description='`t_s` as clock words, e.g. `0:41`.')
    start_s: float = Field(ge=0)
    end_s: float
    why: MomentWhy
    why_words: str = Field(description='The served sentence for `why`.')
    frame: FrameTile | None = Field(
        default=None,
        description='The storyboard tile of the frame at `t_s`: a tile shows it in place of the poster. '
        'Null when the video has no scrubbing previews yet (the poster stands).',
    )

    @model_validator(mode='after')
    def _span(self) -> Self:
        starts_before_it_ends(self.start_s, self.end_s)
        return self


class MomentTile(PhotoTile):
    """A photo in a grid. A video listed because something was found in it (a class, a person, a rule that
    names them, or its highlight in a memory) also carries the moment: the second the player opens at and
    the still of that frame. One shape for every list; a photo, and a video with no single moment (listed by
    date), carry none."""

    model_config = examples(
        {**sample(PhotoTile), 'moment': None},
        {
            **sample(PhotoTile),
            'media_kind': 'video',
            'duration_s': 245.3,
            'duration_words': '4:05',
            'moment': sample(VideoMoment),
        },
    )

    moment: VideoMoment | None = Field(
        default=None,
        description='A video found by what is in it: the best moment, where the player opens; '
        'null for a photo and for a video with no single moment.',
    )


class MomentPhotos(CountedPage):
    """One page of a list of photos whose videos carry the moment they were found at
    (`GET {L}/timeline/photos`, the smart album and the person lists)."""

    model_config = page_example(bucket='2019-06', photos=[sample(MomentTile)])

    bucket: str
    photos: list[MomentTile]


WIRE_MODELS = collect_wire_models(__name__, globals())
