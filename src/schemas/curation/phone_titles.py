"""Title drafts of chapter 17 (INTERFACE sections 7 and 10): what the server tells a phone about a memory, and
the draft the phone sends back.

The facts are words the memory's title template fills from, never a picture and never a face. A draft is a
suggestion: it becomes the memory's title only through the person's own title edit, so no model here sets a
title. ``TitleDraftView`` (the draft as the memory's detail serves it) is in ``library_create``.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import Field, StringConstraints

from src.domain import phone_words
from src.schemas.curation.library_create import MEMORY_ID, MemoryKind
from src.schemas.curation.library_organise import collect_wire_models
from src.schemas.curation.phone import DEVICE_ID, DeviceId
from src.schemas.curation.wire_base import LibraryResponse, LibraryWire, example, sample


MAX_TITLE_DRAFT: Final = 80
MAX_TITLE_REQUESTS: Final = 50
MAX_FACT_WORDS: Final = 10

FactWord = Annotated[str, StringConstraints(min_length=1, max_length=100)]
TitleDraftText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_TITLE_DRAFT, pattern=r'^[^\r\n]+$'
    ),
]


class TitleFacts(LibraryResponse):
    """What the memory's template title is filled from, as served words."""

    model_config = example(
        kind='trip',
        period='June 2026',
        days=5,
        places=['Lisbon', 'Sintra'],
        people=['Ana'],
        season='summer',
        events=['city break'],
    )

    kind: MemoryKind
    period: FactWord = Field(description='The period in served words, e.g. "June 2026".')
    days: int = Field(ge=1, description='Days the memory spans.')
    places: list[FactWord] = Field(max_length=MAX_FACT_WORDS)
    people: list[FactWord] = Field(
        max_length=MAX_FACT_WORDS, description='Only people the person named.'
    )
    season: str | None = Field(description='Served word of the season; null when none.')
    events: list[FactWord] = Field(
        max_length=MAX_FACT_WORDS, description='Words of the event meanings the memory matches.'
    )


class TitleRequest(LibraryResponse):
    model_config = example(memory_id=MEMORY_ID, facts_revision=4, facts=sample(TitleFacts))

    memory_id: str
    facts_revision: int = Field(
        ge=0, description='Send back with the draft: a draft of an older revision is refused.'
    )
    facts: TitleFacts


class TitleRequests(LibraryResponse):
    """``GET {L}/phone/title_requests?device_id=&cursor=``: the memories that want a draft from this phone."""

    model_config = example(items=[sample(TitleRequest)], next_cursor=None)

    items: list[TitleRequest] = Field(max_length=MAX_TITLE_REQUESTS)
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class TitleDraftItem(LibraryWire):
    model_config = example(memory_id=MEMORY_ID, facts_revision=4, draft='Five days in Lisbon')

    memory_id: str
    facts_revision: int = Field(ge=0)
    draft: TitleDraftText = Field(description='One line of at most 80 characters.')


class TitleDraftBatch(LibraryWire):
    """``POST {L}/phone/title_drafts``."""

    model_config = example(device_id=DEVICE_ID, items=[sample(TitleDraftItem)])

    device_id: DeviceId
    items: list[TitleDraftItem] = Field(min_length=1, max_length=MAX_TITLE_REQUESTS)


class TitleDraftRefusal(LibraryResponse):
    model_config = example(
        memory_id=MEMORY_ID,
        code='title_facts_changed',
        sentence=phone_words.FEATURE_REFUSAL_WORDS['title_facts_changed'],
    )

    memory_id: str
    code: Literal['title_facts_changed']
    sentence: str = Field(description='Served words for the code.')


class TitleDraftAnswer(LibraryResponse):
    model_config = example(stored=0, refused=[sample(TitleDraftRefusal)])

    stored: int = Field(ge=0, description='Drafts kept as offered.')
    refused: list[TitleDraftRefusal] = Field(max_length=MAX_TITLE_REQUESTS)


WIRE_MODELS = collect_wire_models(__name__, globals())
