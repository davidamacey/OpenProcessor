"""Wire models of chapter 10: the understood sentence (chips), the question and the look-up.

Spec: chapter 10 INTERFACE sections 3 to 5 and 11. A typed sentence becomes chips a person can see and
remove, plus the words left for the meaning search; the chips' terms merge into one ``LibraryFilter`` the
existing search takes. A question goes to the model as a job and answers the same ``Understood``; the
look-up answers one short text that is never stored. The shared bases, the filter and the examples
helpers come from ``library_organise`` (one copy); ``WIRE_MODELS`` is every model of the file.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from src.schemas.curation.library_create import MEANING_ID
from src.schemas.curation.library_organise import (
    LibraryFilter,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.wire_base import StoredText, examples


ChipKind = Literal[
    'person',
    'place',
    'date',
    'camera',
    'album',
    'keyword',
    'class',
    'meaning',
    'rule',
    'pet',
    'favourite',
    'text',
    'media',
    'colour',
]
ChipSource = Literal['parser', 'model']
AskState = Literal['off', 'running', 'done', 'failed']
LookUpState = Literal['running', 'done', 'failed', 'unavailable']

SENTENCE_MAX = 500
QUESTION_MAX = 300
LOOKUP_ANSWER_MAX = 400
CHIP_IDS_MAX = 20
CHIP_ID_MAX = 200
ChipId = Annotated[str, StringConstraints(min_length=1, max_length=CHIP_ID_MAX)]

PERSON_ID = '9a3f6e21-4c7d-4b58-8e10-2d5a7c9e1f64'
CATS_OR_DOGS_RULE = (
    '{"match":"any","rules":[{"field":"class_name","op":"contains_any","value":["cat","dog"]}]}'
)


class ChipAlternative(LibraryResponse):
    """Another reading of the same words (a person "Paris" and the city); chosen with `pick`."""

    model_config = example(chip_id='person:' + PERSON_ID, label='Paris (person)')

    chip_id: str
    label: str


class QueryChip(LibraryResponse):
    """One piece of a sentence the parser understood, shown as a chip the person can remove."""

    model_config = examples(
        {
            'chip_id': 'place:country:IT',
            'kind': 'place',
            'label': 'Italy',
            'typed': 'in Italy',
            'filter': {'place': ['country:IT']},
            'source': 'parser',
            'applied': True,
            'alternatives': [],
        },
        {
            'chip_id': 'date:2019-01-01..2019-12-31',
            'kind': 'date',
            'label': '2019',
            'typed': '2019',
            'filter': {'taken_from': '2019-01-01', 'taken_to': '2019-12-31'},
            'source': 'parser',
            'applied': True,
            'alternatives': [],
        },
        {
            'chip_id': 'meaning:' + MEANING_ID,
            'kind': 'meaning',
            'label': 'Sunset',
            'typed': 'sunset',
            'filter': {},
            'source': 'parser',
            'applied': False,
            'alternatives': [],
        },
        {
            'chip_id': 'rule:d7c152451df0',
            'kind': 'rule',
            'label': 'Advanced rule: Objects: cat or dog',
            'typed': 'cats or dogs',
            'filter': {'rule': CATS_OR_DOGS_RULE},
            'source': 'parser',
            'applied': False,
            'alternatives': [],
        },
        {
            'chip_id': 'keyword:pizza',
            'kind': 'keyword',
            'label': 'pizza',
            'typed': 'pizza',
            'filter': {'keyword': ['pizza']},
            'source': 'parser',
            'applied': False,
            'alternatives': [],
        },
        {
            'chip_id': 'place:locality:2988507',
            'kind': 'place',
            'label': 'Paris',
            'typed': 'Paris',
            'filter': {'place': ['locality:2988507']},
            'source': 'parser',
            'applied': True,
            'alternatives': [sample(ChipAlternative)],
        },
    )

    chip_id: str = Field(description='`<kind>:<value>`, stable for the same sentence and library.')
    kind: ChipKind
    label: str = Field(description='Served words in the library language.')
    typed: str = Field(description='The words of the sentence this chip came from.')
    filter: LibraryFilter = Field(
        description="The chip's own terms: empty for `meaning`; only `rule` set for a `rule` chip."
    )
    source: ChipSource
    applied: bool = Field(
        description='True when `filter` is part of `Understood.filter` and the chip left the search words. '
        'False for a chip only offered: a keyword, an object class, an any-of rule of nothing else, and a meaning; a negation ("without dogs") is applied. '
        'Send its id in `apply` to turn an offered chip into a filter; a meaning has no terms to apply.'
    )
    alternatives: list[ChipAlternative] = Field(default_factory=list)

    @model_validator(mode='after')
    def _terms_fit_the_kind(self) -> Self:
        terms = self.filter.model_dump(exclude_none=True, exclude_defaults=True)
        if self.kind == 'meaning' and terms:
            raise ValueError('a meaning chip holds words, not filter terms')
        if self.kind == 'meaning' and self.applied:
            raise ValueError('a meaning chip has no terms to apply')
        if self.kind == 'rule' and set(terms) != {'rule'}:
            raise ValueError('a rule chip holds `rule` in its filter and no other term')
        return self


class UnderstandQuery(LibraryWire):
    """``GET {L}/search/understand``."""

    model_config = example(q='pizza in Italy 2019', drop=[], pick=[], apply=[])

    q: str = Field(min_length=1, max_length=SENTENCE_MAX)
    drop: list[ChipId] = Field(
        default_factory=list,
        max_length=CHIP_IDS_MAX,
        description='Chips taken away: their typed words go back into the search words.',
    )
    pick: list[ChipId] = Field(
        default_factory=list,
        max_length=CHIP_IDS_MAX,
        description='Alternatives chosen in place of a chip first read.',
    )
    apply: list[ChipId] = Field(
        default_factory=list,
        max_length=CHIP_IDS_MAX,
        description='Offered chips turned into filters: their terms join `filter` and their words leave `query`. '
        'An id that is no offered chip of this sentence changes nothing.',
    )


class Understood(LibraryResponse):
    """A sentence split into chips, the words left over and the merged filter of the chips."""

    model_config = examples(
        {
            'sentence': 'pizza in Italy 2019',
            'chips': [sample(QueryChip, 4), sample(QueryChip, 0), sample(QueryChip, 1)],
            'words': None,
            'query': 'pizza',
            'filter': {
                'place': ['country:IT'],
                'taken_from': '2019-01-01',
                'taken_to': '2019-12-31',
            },
            'unsure': False,
            'note': None,
            'language': 'en',
        },
        {
            'sentence': 'cats or dogs',
            'chips': [sample(QueryChip, 3)],
            'words': None,
            'query': 'cats or dogs',
            'filter': {},
            'unsure': False,
            'note': None,
            'language': 'en',
        },
    )

    sentence: str = Field(description='The sentence as typed.')
    chips: list[QueryChip]
    words: str | None = Field(description='The words no chip took, the little words aside.')
    query: str | None = Field(
        description='The `q` of the search: the sentence as typed without the words of the applied chips '
        '(little words and the words of an offered chip stay), or null when nothing is left.'
    )
    filter: LibraryFilter = Field(
        description="The applied chips' terms merged; pass it to the search with `query`."
    )
    unsure: bool = Field(description='Nothing was matched: the sentence is searched as typed.')
    note: str | None = Field(description='A served sentence, or null.')
    language: str = Field(
        description='The code of the language the sentence was read in (`en` when it is English or a '
        'language the library did not choose). Pass it as `language` of the search with `query`, so the '
        'words left over are searched in the language of the whole sentence.'
    )


class AskRequest(LibraryWire):
    """``POST {L}/search/ask``: answers a ``JobRefWire``."""

    model_config = example(question='photos of the kids at the lake when it snowed')

    question: StoredText = Field(min_length=1, max_length=QUESTION_MAX)


class AskAnswer(LibraryResponse):
    """``GET {L}/search/ask/{job_id}``."""

    model_config = example(
        state='done',
        understood=sample(Understood),
        note='The question was understood with the help of the model.',
        model_label='Qwen3-VL 4B',
    )

    state: AskState
    understood: Understood | None = Field(description='Set when `state` is `done`.')
    note: str = Field(description='A served sentence for the state.')
    model_label: str | None = Field(description='The catalog name of the model, or null.')


class LookUpAnswer(LibraryResponse):
    """``GET {L}/photos/{image_id}/lookup/{job_id}``: model text shown once, never stored."""

    model_config = example(
        state='done',
        answer='A red fox standing in a field of dry grass.',
        caveat='A model wrote this from the picture; it can be wrong. It is not saved.',
        model_label='Qwen3-VL 4B',
    )

    state: LookUpState
    answer: str | None = Field(max_length=LOOKUP_ANSWER_MAX)
    caveat: str = Field(description='A served sentence shown with the answer.')
    model_label: str | None


WIRE_MODELS = collect_wire_models(__name__, globals())
