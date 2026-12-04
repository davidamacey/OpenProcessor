"""Wire models of the library search: the query, its ranked photos and the suggestions.

The base classes, the filter, the tile and the examples helpers come from ``library_organise`` (one
copy); ``SearchTerms`` (the words or example photo a search and a neighbours read share) stays there.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    PhotoTile,
    SearchTerms,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.library_today import CollectionHit
from src.schemas.curation.library_video_analysis import VideoMoment
from src.schemas.curation.wire_base import examples


SuggestKind = Literal['place', 'keyword', 'album', 'class', 'camera', 'text', 'person']


class SearchQuery(LibraryFilter, SearchTerms, PageQuery):
    pass


class SearchTile(PhotoTile):
    model_config = examples(
        {**sample(PhotoTile), 'score': 0.41, 'moment': None},
        {
            **sample(PhotoTile),
            'media_kind': 'video',
            'duration_s': 245.3,
            'duration_words': '4:05',
            'score': 0.38,
            'moment': sample(VideoMoment),
        },
    )

    score: float
    moment: VideoMoment | None = Field(
        default=None,
        description='A video hit: the best moment, where the player opens; null for a photo.',
    )


class LibrarySearch(CountedPage):
    model_config = page_example(
        photos=[sample(SearchTile)], query_echo='beach', collections=[sample(CollectionHit)]
    )

    photos: list[SearchTile]
    query_echo: str = Field(description='The query as it was understood.')
    collections: list[CollectionHit] = Field(
        default_factory=list, description='Events, trips, albums and memories the words found.'
    )


class SuggestQuery(LibraryWire):
    model_config = example(q='lis')

    q: str = Field(min_length=1, max_length=200)


class SuggestItem(LibraryResponse):
    model_config = example(kind='place', label='Portugal', filter={'place': ['country:PT']})

    kind: SuggestKind
    label: str
    filter: LibraryFilter = Field(description='The filter to apply when the person picks it.')


class SearchSuggest(LibraryResponse):
    model_config = example(items=[sample(SuggestItem)])

    items: list[SuggestItem]


class ColourChoice(LibraryResponse):
    """One colour of the `colour` filter. The names are served; none is fixed in the client."""

    model_config = example(name='red', label='Red', swatch='#d32f2f')

    name: str = Field(description='The value of the `colour` filter term.')
    label: str
    swatch: str = Field(description='A CSS colour for the chip.')


class ColourChoices(LibraryResponse):
    """The colours the library can be filtered by, with how many photos have none read yet
    (photos ingested before colours were read keep none until they are ingested again)."""

    model_config = example(
        colours=[sample(ColourChoice)],
        without_colours=1200,
        without_colours_capped=False,
        sentence='1,200 photos have no colours yet; ingest them again to give them some.',
    )

    colours: list[ColourChoice]
    without_colours: int = Field(ge=0)
    without_colours_capped: bool
    sentence: str


class ColourPhotosQuery(LibraryFilter, PageQuery):
    """The other library filter terms narrow the list; its `colour` term must stay empty, the colour is the path."""

    model_config = example(taken_from='2019-01-01', limit=100)


class ColourPhotos(CountedPage):
    """The photos that clearly show one colour, strongest first (a photo of equal strength, the newest added)."""

    model_config = page_example(colour='red', photos=[sample(PhotoTile)])

    colour: str = Field(description='The colour name, as `GET {L}/colours` serves it.')
    photos: list[PhotoTile]


WIRE_MODELS = collect_wire_models(__name__, globals())
