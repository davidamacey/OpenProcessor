"""Wire models of the gallery's albums, places, facets and folders.

Split from ``library_organise`` by concern: the bases, examples, filter and selection stay there
(this module imports them). ``WIRE_MODELS`` is every model of the file; the exporter writes them
into ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    MAX_SELECTION_IDS,
    WIRE_BASES,
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction
from src.schemas.curation.wire_base import StoredText


AlbumKind = Literal['manual', 'favourites']
AlbumSort = Literal['position', 'taken_asc', 'taken_desc']
PlaceLevel = Literal['country', 'admin1', 'locality', 'point']
FacetField = Literal[
    'year', 'class_name', 'place_country', 'camera_model', 'lens_model', 'keyword', 'person'
]


class Album(PictureRedaction):
    model_config = example(
        album_id=ALBUM_ID,
        kind='manual',
        title='Portugal 2019',
        description=None,
        cover_url=None,
        sort='position',
        member_count=120,
        revision=3,
        redact=[],
        redact_pending=False,
    )

    album_id: str
    kind: AlbumKind = Field(description='`favourites` is served and cannot be edited or deleted.')
    title: str
    description: str | None
    cover_url: str | None
    sort: AlbumSort
    member_count: int
    revision: int


class Albums(CountedPage):
    model_config = page_example(albums=[sample(Album)])

    albums: list[Album]


class AlbumCreate(LibraryWire):
    model_config = example(title='Portugal 2019', sort='position')

    title: StoredText = Field(min_length=1, max_length=200)
    description: StoredText | None = None
    sort: AlbumSort = 'position'


class AlbumPatch(LibraryWire):
    model_config = example(title='Lisbon', expected_revision=3)

    title: StoredText | None = Field(default=None, min_length=1, max_length=200)
    description: StoredText | None = None
    cover_image_id: str | None = None
    sort: AlbumSort | None = None
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')


class AlbumReorderRequest(LibraryWire):
    model_config = example(image_ids=[IMAGE_ID], after_image_id=None, expected_revision=3)

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    after_image_id: str | None = Field(
        description='Place them after this photo; null puts them first.'
    )
    expected_revision: int


class PlacesQuery(LibraryFilter, PageQuery):
    level: PlaceLevel = 'country'
    parent: str | None = Field(default=None, description='The `key` of the place to drill into.')


class PlaceEntry(PictureRedaction):
    model_config = example(
        key='country:PT',
        name='Portugal',
        photo_count=1200,
        cover_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    key: str
    name: str
    photo_count: int
    cover_url: str | None


class Places(CountedPage):
    model_config = page_example(level='country', places=[sample(PlaceEntry)])

    level: PlaceLevel
    places: list[PlaceEntry]


class FacetsQuery(LibraryFilter):
    model_config = example(fields=['class_name', 'year'], limit=20)

    fields: list[FacetField] = Field(min_length=1)
    limit: int = Field(default=20, ge=1, le=100, description='Values per field.')


class FacetValue(LibraryResponse):
    model_config = example(value='car', label='car', count=340)

    value: str
    label: str
    count: int


class Facets(LibraryResponse):
    model_config = example(
        fields={'class_name': [sample(FacetValue)]}, values_total={'class_name': 41}
    )

    fields: dict[FacetField, list[FacetValue]]
    values_total: dict[FacetField, int] = Field(
        description='How many distinct values each field has in the list the filter keeps, before '
        '`limit` cut the values served in `fields`.'
    )


class FolderNode(LibraryResponse):
    """One child of a folder: a source folder, the uploads node, or a folder below."""

    model_config = example(
        name='2019', path='source/nas/Trips/2019', count=1240, count_capped=False,
        count_unknown=False, has_children=True,
    )  # fmt: skip

    name: str = Field(description='Served: the source name, "Uploads" or the folder name.')
    path: str = Field(description='Pass as `path` to open this folder, or as `folder` to a list.')
    count: int = Field(ge=0, description='Stored photos in the folder and below.')
    count_capped: bool = Field(description='At least `count` (the count stops at the list cap).')
    count_unknown: bool = Field(description='The count timed out; `count` means nothing.')
    has_children: bool


class Folders(CountedPage):
    """``GET {L}/folders``: the children of one folder, paged by name. Videos are not counted."""

    model_config = page_example(
        path='source/nas/Trips',
        folders=[sample(FolderNode)],
        sentence='Counts are photos; videos in the same folders are on the videos page.',
        count_in_timeline=None,
        count_in_timeline_capped=False,
        timeline_note=None,
    )

    path: str = Field(description='The folder listed; empty for the top level.')
    folders: list[FolderNode]
    sentence: str
    count_in_timeline: int | None = Field(
        description='Photos the timeline shows for this folder under the view rules; null at the '
        'top level.'
    )
    count_in_timeline_capped: bool
    timeline_note: str | None = Field(
        description='Served: why the timeline count and the folder count differ.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
