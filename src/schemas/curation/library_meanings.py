"""Wire models of the things (meanings) pages of a library: ``{L}/meanings`` and a photo's things.

The rows the detail answers of an event and a memory carry (``PhotoMeaning``) stay in ``library_create``,
where those answers are.

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_create import MEANING_ID, MeaningKind, MeaningsState, PhotoMeaning
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction


MAX_BUILD_PHOTOS = 1_000
_LIB = '/curation/projects/holiday/library'


class MeaningGroup(LibraryResponse):
    model_config = example(group='theme', label='Themes')

    group: str = Field(description='The `group` of the items that sit under this heading.')
    label: str = Field(description="The heading in the library's language.")


class MeaningItem(PictureRedaction):
    model_config = example(
        meaning_id=MEANING_ID,
        name='beach',
        label='Beach',
        kind='theme',
        group='theme',
        count=420,
        count_capped=False,
        threshold='measured',
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    meaning_id: str
    name: str
    label: str
    kind: MeaningKind
    group: str
    count: int
    count_capped: bool = Field(description='More than `count`; the count stops at 10,000.')
    threshold: Literal['measured', 'phrase_floor'] = Field(
        description="`measured`: the thing's own threshold for the library's image model was used; "
        "`phrase_floor`: it has none and the encoder's general limit was used."
    )
    cover_url: str | None = Field(
        description='The thumbnail of the photo that matches the thing best, among the photos a '
        'person can see; null when none is visible.'
    )


class MeaningsQuery(PageQuery):
    model_config = example(kind=['theme', 'setting'], limit=50)

    kind: list[MeaningKind] | None = Field(
        default=None, description='`theme`, `setting` and `utility` when left out.'
    )


class MeaningPage(LibraryResponse):
    model_config = example(
        items=[sample(MeaningItem)], groups=[sample(MeaningGroup)], next_cursor=None
    )

    items: list[MeaningItem]
    groups: list[MeaningGroup]
    next_cursor: str | None


class MeaningStatus(LibraryResponse):
    model_config = example(
        state='on',
        reason="Things are measured for this library's image model.",
        model='pe_core_l14_336@1',
        n_meanings=96,
        n_not_measured=4,
        last_run_at='2026-11-24T01:30:00Z',
    )

    state: MeaningsState
    reason: str = Field(description='A served sentence; says why meanings are off.')
    model: str | None = Field(description='`key@version` of the encoder; null while off.')
    n_meanings: int
    n_not_measured: int
    last_run_at: str | None


class PhotoMeaningsQuery(LibraryWire):
    """``GET {L}/photos/{photo_id}/meanings``."""

    model_config = example(kind=['theme'])

    kind: list[MeaningKind] | None = Field(default=None, description='Every kind when left out.')


class PhotoMeanings(LibraryResponse):
    model_config = example(meanings=[sample(PhotoMeaning)])

    meanings: list[PhotoMeaning]


class MeaningPhotosQuery(PageQuery):
    """``GET {L}/meanings/{meaning_id}/photos``: answers `TimelinePhotos` with `bucket=''`."""

    model_config = example(limit=100)


class MeaningsBuildRequest(LibraryWire):
    """``POST {L}/meanings/build``: answers a ``JobRefWire``."""

    model_config = example(photo_ids=[IMAGE_ID])

    photo_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BUILD_PHOTOS,
        description='All photos when left out.',
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
