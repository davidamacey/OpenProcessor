"""Chapter 8 wire models (today, calendar albums, notes, birth dates, the beacon, the ranking):
examples, refusals, the interface rules (chapter 8 INTERFACE sections 5 to 9), the export."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_today as wire
from src.schemas.curation.library_calendar import SourceTrust
from src.schemas.curation.library_create import FactItem, MemoryKindCount
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample
from src.schemas.curation.library_today import (
    WIRE_MODELS,
    BirthDate,
    CalendarAlbumCreate,
    EventPatch,
    MemoryPhotosAddRequest,
    PhotosViewedRequest,
    RankingPatch,
    SmartAlbumModePatch,
    SmartAlbumPhotosRequest,
    Today,
)


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'TodayMemory',
    'TodayBirthday',
    'CalendarAlbumCard',
    'CalendarAlbums',
    'Today',
    'CalendarAlbumCreate',
    'SmartAlbumPhotosRequest',
    'SmartAlbumModePatch',
    'SmartAlbumTakeOut',
    'SmartAlbumCandidates',
    'EventPatch',
    'CollectionHit',
    'BirthDate',
    'MemoryPhotosAddRequest',
    'MemoryCandidate',
    'MemoryCandidates',
    'MemoryCandidatesQuery',
    'PhotosViewedRequest',
    'RankingStatus',
    'RankingPatch',
}
# The card lists 19 models, plus three added later (the take-out answer, the album candidates page and the paged memory candidates query); three are
# defined beside the models that hold them (import cycle).
ALL_MODELS: tuple[type[BaseModel], ...] = (*WIRE_MODELS, FactItem, MemoryKindCount, SourceTrust)
BESIDE_THEIR_HOLDER = {'FactItem', 'MemoryKindCount', 'SourceTrust'}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


@MODELS
def test_every_model_has_an_example_that_validates_and_round_trips(model: type[BaseModel]) -> None:
    body = _example(model)
    assert model.model_validate(body).model_dump(mode='json', by_alias=True) == body


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model',
    [m for m in ALL_MODELS if issubclass(m, LibraryResponse)],
    ids=lambda m: m.__name__,
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(_example(model)) == {f.alias or n for n, f in model.model_fields.items()}


def test_the_models_are_the_card_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert not BESIDE_THEIR_HOLDER & EXPECTED
    assert len(EXPECTED - {'MemoryCandidate'}) + len(BESIDE_THEIR_HOLDER) == 22


def test_no_field_holds_an_integer_key() -> None:
    for model in ALL_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_the_lists_are_counted_pages() -> None:
    assert issubclass(wire.CalendarAlbums, CountedPage)


def test_a_count_is_not_negative() -> None:
    row = {**_example(wire.CalendarAlbumCard), 'photo_count': -1}
    with pytest.raises(ValidationError):
        wire.CalendarAlbumCard.model_validate(row)
    with pytest.raises(ValidationError):
        MemoryKindCount.model_validate({**_example(MemoryKindCount), 'count': -1})


# --- today ---------------------------------------------------------------------------


def test_today_has_a_date_without_a_time_and_at_most_two_album_suggestions() -> None:
    row = _example(Today)
    assert Today.model_validate(row).day.isoformat() == '2026-11-27'
    with pytest.raises(ValidationError):
        Today.model_validate({**row, 'day': '2026-11-27T10:00:00'})
    album = _example(wire.CalendarAlbumCard)
    Today.model_validate({**row, 'album_suggestions': [album, album]})
    with pytest.raises(ValidationError):
        Today.model_validate({**row, 'album_suggestions': [album] * 3})


def test_a_surfaced_reason_is_one_of_the_stored_six() -> None:
    row = _example(wire.TodayMemory)
    for reason in ('new', 'anniversary', 'occasion', 'rediscover', 'tradition', 'year_in_review'):
        assert wire.TodayMemory.model_validate({**row, 'reason_kind': reason}).reason_kind == reason
    with pytest.raises(ValidationError):
        wire.TodayMemory.model_validate({**row, 'reason_kind': 'random'})


# --- ids and bounds of the requests -----------------------------------------------------------


def test_a_calendar_album_create_is_an_entry_and_a_mode() -> None:
    assert set(CalendarAlbumCreate.model_fields) == {'calendar_event_id', 'mode'}
    for bad in ('sometimes', None):
        with pytest.raises(ValidationError):
            CalendarAlbumCreate.model_validate({**_example(CalendarAlbumCreate), 'mode': bad})
    assert SmartAlbumModePatch.model_validate({'mode': 'add_only'}).mode == 'add_only'


@pytest.mark.parametrize(
    ('model', 'limit'),
    [(PhotosViewedRequest, 200), (MemoryPhotosAddRequest, 200), (SmartAlbumPhotosRequest, 500)],
    ids=lambda v: getattr(v, '__name__', str(v)),
)
def test_an_id_list_is_bounded(model: type[BaseModel], limit: int) -> None:
    model.model_validate({'image_ids': ['a'] * limit})
    for bad in ([], ['a'] * (limit + 1)):
        with pytest.raises(ValidationError):
            model.model_validate({'image_ids': bad})


# --- notes -----------------------------------------------------------------------------------


def test_an_event_patch_needs_a_revision_and_a_note_or_null() -> None:
    assert EventPatch.model_validate({'note': 'x', 'expected_revision': 0}).note == 'x'
    assert (
        'note' in EventPatch.model_validate({'note': None, 'expected_revision': 0}).model_fields_set
    )
    for bad in ({'note': 'x'}, {'expected_revision': 1}, {'note': '', 'expected_revision': 1}):
        with pytest.raises(ValidationError):
            EventPatch.model_validate(bad)
    EventPatch.model_validate({'note': 'x' * 2000, 'expected_revision': 1})
    with pytest.raises(ValidationError):
        EventPatch.model_validate({'note': 'x' * 2001, 'expected_revision': 1})


# --- birth dates -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    'body',
    [
        {'month': 4, 'day': 31, 'year': None},
        {'month': 2, 'day': 30, 'year': None},
        {'month': 13, 'day': 1, 'year': None},
        {'month': 0, 'day': 1, 'year': None},
        {'month': 1, 'day': 32, 'year': None},
        {'month': 3, 'day': 14, 'year': 1700},
        {'month': 3, 'day': 14, 'year': 2201},
        {'month': 3, 'day': 14},
    ],
)
def test_a_birth_date_the_calendar_cannot_have_is_refused(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        BirthDate.model_validate(body)


@pytest.mark.parametrize('year', [None, 2024, 2023])
def test_29_february_is_allowed_with_or_without_a_year(year: int | None) -> None:
    assert BirthDate.model_validate({'month': 2, 'day': 29, 'year': year}).day == 29


def test_a_birth_date_shape_is_the_same_as_request_and_answer() -> None:
    assert not issubclass(BirthDate, LibraryResponse)
    assert all(f.is_required() for f in BirthDate.model_fields.values())


# --- the ranking -----------------------------------------------------------------------------


def test_the_ranking_state_is_one_of_five_words() -> None:
    row = _example(wire.RankingStatus)
    for state in ('not_enough', 'no_gain', 'offered', 'on', 'off'):
        assert wire.RankingStatus.model_validate({**row, 'state': state}).state == state
    with pytest.raises(ValidationError):
        wire.RankingStatus.model_validate({**row, 'state': 'maybe'})


def test_a_ranking_patch_turns_it_on_or_off_and_reset_goes_with_off() -> None:
    assert RankingPatch.model_validate({'state': 'on'}).reset is False
    assert RankingPatch.model_validate({'state': 'off', 'reset': True}).reset is True
    for bad in ({'state': 'offered'}, {'state': 'on', 'reset': True}, {}):
        with pytest.raises(ValidationError):
            RankingPatch.model_validate(bad)


# --- the leaf models beside their holders ----------------------------------------------------


def test_a_fact_carries_a_link_only_for_a_person_or_place() -> None:
    row = _example(FactItem)
    assert (
        FactItem.model_validate({**row, 'value': 365, 'ref_kind': None, 'ref_id': None}).value
        == 365
    )
    with pytest.raises(ValidationError):
        FactItem.model_validate({**row, 'ref_kind': 'event'})


def test_a_trust_rate_is_between_zero_and_one() -> None:
    row = _example(SourceTrust)
    assert SourceTrust.model_validate({**row, 'rate': None, 'offer': None}).offer is None
    with pytest.raises(ValidationError):
        SourceTrust.model_validate({**row, 'rate': 1.5})
    with pytest.raises(ValidationError):
        SourceTrust.model_validate({**row, 'offer': 'delete'})


# --- the export ------------------------------------------------------------------------------


def test_the_library_document_and_typescript_hold_every_model_of_the_chapter() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    text = export.render_library_wire_ts()
    for name in EXPECTED | BESIDE_THEIR_HOLDER:
        assert name in schemas, name
        assert f'export interface {name} {{' in text or f'export type {name} =' in text, name


def test_the_export_lists_the_module() -> None:
    assert wire.__name__ in export.LIBRARY_MODEL_MODULES


def test_a_birthday_serves_only_what_the_read_fills() -> None:
    """The card links to the person's page by label; a cover the read never filled is not on the wire."""
    assert set(wire.TodayBirthday.model_fields) == {'person_id', 'name', 'turns', 'label'}
