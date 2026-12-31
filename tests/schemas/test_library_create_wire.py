"""Create-phase wire models (events, calendar, memories, music, renders, things): examples,
refusals, the interface rules (chapter 5 INTERFACE sections 7, 8, 12, 13), the export."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import (
    library_calendar as calendar_wire,
    library_create as wire,
    library_meanings as meanings_wire,
    library_timeline as timeline_wire,
)
from src.schemas.curation.library_calendar import CaldavRequest, CalendarEventsQuery
from src.schemas.curation.library_create import (
    WIRE_MODELS as CREATE_MODELS,
    Event,
    EventMeaning,
    LibrarySettings,
    LibrarySettingsPatch,
    Memory,
    MemoryPatch,
    MusicTrack,
    Render,
    RenderStaleDetail,
)
from src.schemas.curation.library_meanings import MeaningsBuildRequest
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample
from src.schemas.curation.library_timeline import MemoryTimelineWrite, TimelineMotion


WIRE_MODELS = (
    *CREATE_MODELS,
    *meanings_wire.WIRE_MODELS,
    *timeline_wire.WIRE_MODELS,
    *calendar_wire.WIRE_MODELS,
)
OWN_MODULES = {m.__name__ for m in (wire, meanings_wire, timeline_wire, calendar_wire)}
MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    # events and settings
    'EventCard',
    'EventPhotosQuery',
    'EventsQuery',
    'Events',
    'EventChapter',
    'Event',
    'EventsRebuildRequest',
    'CalendarMatchRef',
    'LibrarySettings',
    'LibrarySettingsPatch',
    # calendar and holidays
    'CalendarAccount',
    'CalendarLabels',
    'CalendarAccounts',
    'GoogleStartRequest',
    'OAuthStart',
    'GoogleCompleteRequest',
    'IcsUrlRequest',
    'CaldavRequest',
    'CaldavConnection',
    'CalendarDisconnectQuery',
    'CalendarDisconnect',
    'CalendarSource',
    'CalendarSources',
    'CalendarSourceToggle',
    'CalendarSourcesPatch',
    'CalendarEventsQuery',
    'CalendarEventRow',
    'CalendarEntryRow',
    'CalendarEvents',
    'CalendarMatchesQuery',
    'ReasonItem',
    'CalendarMatch',
    'CalendarMatches',
    'CalendarMatchResult',
    'BirthdayLink',
    'BirthdayLinkRequest',
    'HolidaysQuery',
    'Holiday',
    'Holidays',
    'HolidayPlace',
    'HolidayCountries',
    'HolidayRegions',
    # memories and the slideshow timeline
    'MemoryCard',
    'MemoryPhoto',
    'MemoryAboutFact',
    'MemoryChapter',
    'TitleDraftView',
    'Memory',
    'MemoriesQuery',
    'Memories',
    'MemoryPatch',
    'MemoryPhotosRemoveRequest',
    'MemoriesBuildRequest',
    'MemoryFromPromptRequest',
    'TimelineMotion',
    'TimelineSplit',
    'TimelineMusic',
    'TimelineTitleCard',
    'TimelineEndCard',
    'TimelineClip',
    'TimelineShot',
    'TimelineDocument',
    'MemoryTimeline',
    'MemoryTimelineWrite',
    'FeaturedPhoto',
    'Featured',
    # music and renders
    'MusicTrack',
    'MusicTracks',
    'MusicTrackUpload',
    'MusicSuggested',
    'RenderRequest',
    'RenderStarted',
    'Render',
    'RenderStaleDetail',
    'MemoryRender',
    'MemoryRenders',
    # the things routes
    'PhotoMeaning',
    'EventMeaning',
    'MeaningItem',
    'MeaningGroup',
    'MeaningsQuery',
    'MeaningPage',
    'MeaningStatus',
    'PhotoMeaningsQuery',
    'PhotoMeanings',
    'MeaningPhotosQuery',
    'MeaningsBuildRequest',
    # chapter 8 leaves that sit beside the models that hold them
    'FactItem',
    'MemoryKindCount',
    'SourceTrust',
}
SECRET_WORDS = re.compile(r'secret|token|password|ciphertext|credential|key_id', re.IGNORECASE)


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


def _wire_names(model: type[BaseModel]) -> set[str]:
    return {f.alias or n for n, f in model.model_fields.items()}


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(_example(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(_example(model)) == _wire_names(model)


def test_the_models_are_exactly_the_card_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert all(m.__module__ in OWN_MODULES for m in WIRE_MODELS)


def test_no_name_is_shared_with_another_library_module() -> None:
    others: set[str] = set()
    for name in export.LIBRARY_MODEL_MODULES:
        if name in OWN_MODULES:
            continue
        module = __import__(name, fromlist=['WIRE_MODELS'])
        others |= {m.__name__ for m in module.WIRE_MODELS}
    assert not others & EXPECTED
    assert {'Track', 'Tracks'} <= others


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_no_answer_carries_a_secret_or_a_token() -> None:
    for model in WIRE_MODELS:
        if issubclass(model, LibraryResponse):
            assert not [n for n in model.model_fields if SECRET_WORDS.search(n)], model.__name__


def test_the_lists_are_counted_pages() -> None:
    for module, name in (
        (wire, 'Events'),
        (wire, 'Memories'),
        (calendar_wire, 'CalendarEvents'),
        (calendar_wire, 'CalendarMatches'),
    ):
        assert issubclass(getattr(module, name), CountedPage), name


# --- the things (meanings): the detail answers carry `meanings` --------------------


@pytest.mark.parametrize('model', [Event, Memory])
def test_a_detail_answer_carries_meanings_and_an_empty_list_validates(
    model: type[BaseModel],
) -> None:
    assert 'meanings' in model.model_fields
    assert model.model_validate({**_example(model), 'meanings': []}).model_dump()['meanings'] == []


@pytest.mark.parametrize('model', [Event, Memory])
def test_a_detail_answer_holds_at_most_ten_meanings(model: type[BaseModel]) -> None:
    meaning = sample(EventMeaning)
    model.model_validate({**_example(model), 'meanings': [meaning] * 10})
    with pytest.raises(ValidationError):
        model.model_validate({**_example(model), 'meanings': [meaning] * 11})


def test_an_event_meaning_has_a_share_that_may_be_null() -> None:
    row = {**sample(EventMeaning), 'share': None}
    assert EventMeaning.model_validate(row).share is None


def test_the_meaning_build_names_up_to_a_thousand_photos() -> None:
    assert MeaningsBuildRequest.model_validate({}).photo_ids is None
    MeaningsBuildRequest.model_validate({'photo_ids': ['a'] * 1000})
    for bad in ([], ['a'] * 1001):
        with pytest.raises(ValidationError):
            MeaningsBuildRequest.model_validate({'photo_ids': bad})


def test_the_meaning_status_has_a_served_reason() -> None:
    assert {'state', 'reason', 'model', 'n_meanings', 'n_not_measured', 'last_run_at'} == set(
        meanings_wire.MeaningStatus.model_fields
    )


def test_the_meaning_item_names_its_group_and_cap() -> None:
    assert {
        'meaning_id',
        'name',
        'label',
        'kind',
        'group',
        'count',
        'count_capped',
        'threshold',
        'cover_url',
        'redact',
        'redact_pending',
    } == set(meanings_wire.MeaningItem.model_fields)
    assert (
        meanings_wire.MeaningItem.model_validate(_example(meanings_wire.MeaningItem)).threshold
        == 'measured'
    )
    with pytest.raises(ValidationError):
        meanings_wire.MeaningItem.model_validate(
            {**_example(meanings_wire.MeaningItem), 'threshold': 'guessed'}
        )


# --- memories, moods, music --------------------------------------------------------


def test_a_memory_carries_a_mood_that_may_be_null_and_the_period_kind() -> None:
    card = _example(wire.MemoryCard)
    for mood in ('calm', 'warm', 'upbeat', None):
        assert wire.MemoryCard.model_validate({**card, 'mood': mood}).mood == mood
    with pytest.raises(ValidationError):
        wire.MemoryCard.model_validate({**card, 'mood': 'sad'})
    assert wire.MemoryCard.model_validate({**card, 'kind': 'period'}).kind == 'period'


def test_the_memory_list_query_takes_the_period_kind() -> None:
    assert wire.MemoriesQuery.model_validate({'kind': 'period'}).kind == 'period'


def test_a_memory_patch_names_a_revision_and_a_change() -> None:
    assert MemoryPatch.model_validate({'title': 'Summer', 'expected_revision': 2}).title == 'Summer'
    for bad in ({'title': 'x'}, {'expected_revision': 1}):
        with pytest.raises(ValidationError):
            MemoryPatch.model_validate(bad)


def test_a_music_track_carries_a_mood_and_is_not_the_gps_track() -> None:
    assert 'mood' in MusicTrack.model_fields
    assert MusicTrack.__name__ != 'Track'
    assert set(_example(wire.MusicTracks)) == {'tracks'}


def test_the_suggested_track_may_be_none() -> None:
    assert wire.MusicSuggested.model_validate({'track': None}).track is None


def test_a_music_upload_may_leave_the_mood_out_and_refuses_a_bad_one() -> None:
    body = {**_example(wire.MusicTrackUpload)}
    body.pop('mood', None)
    assert wire.MusicTrackUpload.model_validate(body).mood is None
    with pytest.raises(ValidationError):
        wire.MusicTrackUpload.model_validate({**body, 'mood': 'sad'})


# --- the timeline ------------------------------------------------------------------


def test_the_timeline_motion_uses_the_documents_from_and_to() -> None:
    assert set(_example(TimelineMotion)) == {'from', 'to', 'kind'}
    motion = TimelineMotion.model_validate(_example(TimelineMotion))
    assert motion.model_dump(by_alias=True) == _example(TimelineMotion)


@pytest.mark.parametrize(
    'rect',
    [[0.5, 0.0, 0.5, 1.0], [0.0, 0.0, 1.2, 1.0], [0.0, 0.0, 1.0], [-0.1, 0.0, 1.0, 1.0]],
)
def test_a_motion_rectangle_is_four_numbers_inside_the_frame(rect: list[float]) -> None:
    with pytest.raises(ValidationError):
        TimelineMotion.model_validate({'from': rect, 'to': [0.0, 0.0, 1.0, 1.0]})


def test_a_timeline_write_needs_its_revision() -> None:
    body = _example(MemoryTimelineWrite)
    MemoryTimelineWrite.model_validate(body)
    body = {k: v for k, v in body.items() if k != 'expected_revision'}
    with pytest.raises(ValidationError):
        MemoryTimelineWrite.model_validate(body)


def test_a_timeline_holds_a_bounded_number_of_shots() -> None:
    body = _example(MemoryTimelineWrite)
    shot = body['timeline']['items'][0]
    body['timeline']['items'] = [shot] * (timeline_wire.MAX_TIMELINE_SHOTS + 1)
    with pytest.raises(ValidationError):
        MemoryTimelineWrite.model_validate(body)


# --- settings ----------------------------------------------------------------------


def test_the_settings_answer_serves_the_languages_and_a_home_suggestion() -> None:
    fields = set(LibrarySettings.model_fields)
    assert {
        'language',
        'language_options',
        'home_inferred',
        'home_inferred_since',
        'revision',
    } <= fields
    assert 'home_place_suggestion' not in fields
    assert {'home_place', 'holiday_country', 'holiday_subdivision'} <= fields
    assert {'memories_enabled', 'vlm_titles', 'calendar_store_descriptions'} <= fields
    assert {'hide_low_quality', 'body_link'} <= fields
    assert 'home_inferred' not in LibrarySettingsPatch.model_fields
    assert 'language_options' not in LibrarySettingsPatch.model_fields


def test_the_settings_defaults_are_the_interface_defaults() -> None:
    row = _example(LibrarySettings)
    assert row['language'] == 'en'
    assert row['memories_enabled'] is True
    assert row['vlm_titles'] == 'off'
    assert row['calendar_store_descriptions'] is False
    assert row['hide_low_quality'] is False
    assert row['body_link'] is False


def test_vlm_titles_has_no_local_value() -> None:
    body = {'vlm_titles': 'hosted_text_only', 'expected_revision': 1}
    assert LibrarySettingsPatch.model_validate(body).vlm_titles == 'hosted_text_only'
    with pytest.raises(ValidationError):
        LibrarySettingsPatch.model_validate({'vlm_titles': 'local', 'expected_revision': 1})


def test_a_settings_patch_needs_a_revision_and_a_change() -> None:
    LibrarySettingsPatch.model_validate({'language': 'en', 'expected_revision': 0})
    for bad in ({'language': 'en'}, {'expected_revision': 3}):
        with pytest.raises(ValidationError):
            LibrarySettingsPatch.model_validate(bad)


def test_a_settings_patch_can_clear_the_home_place() -> None:
    patch = LibrarySettingsPatch.model_validate({'home_place': None, 'expected_revision': 1})
    assert 'home_place' in patch.model_fields_set
    assert patch.home_place is None


# --- calendar ----------------------------------------------------------------------


def test_the_calendar_account_has_no_secret_field() -> None:
    assert {
        'account_id',
        'provider',
        'display_name',
        'status',
        'last_sync_at',
        'last_error',
        'sources_enabled',
        'n_events',
        'n_matches',
    } == set(calendar_wire.CalendarAccount.model_fields)


def test_a_caldav_password_is_not_echoed() -> None:
    body = _example(CaldavRequest)
    request = CaldavRequest.model_validate(body)
    assert body['password'] not in repr(request)
    assert body['password'] not in request.model_dump_json()


def test_the_calendar_window_query_uses_from_and_to() -> None:
    query = CalendarEventsQuery.model_validate({'from': '2026-06-01', 'to': '2026-06-30'})
    assert query.from_ == '2026-06-01'
    with pytest.raises(ValidationError):
        CalendarEventsQuery.model_validate({'from_': '2026-06-01', 'to': '2026-06-30'})


def test_the_start_answer_names_its_browser_path() -> None:
    row = _example(calendar_wire.OAuthStart)
    assert (
        calendar_wire.OAuthStart.model_validate({**row, 'browser_hint': 'paste'}).browser_hint
        == 'paste'
    )
    with pytest.raises(ValidationError):
        calendar_wire.OAuthStart.model_validate({**row, 'browser_hint': 'popup'})


def test_the_holidays_query_takes_a_year() -> None:
    assert calendar_wire.HolidaysQuery.model_validate({'year': 2026}).year == 2026
    with pytest.raises(ValidationError):
        calendar_wire.HolidaysQuery.model_validate({'year': 'next'})


# --- renders -----------------------------------------------------------------------


def test_a_render_can_be_stale_and_a_stale_file_has_an_error_model() -> None:
    row = _example(Render)
    assert Render.model_validate({**row, 'status': 'stale'}).status == 'stale'
    detail = RenderStaleDetail.model_validate(_example(RenderStaleDetail))
    assert detail.error == 'render_stale'
    with pytest.raises(ValidationError):
        RenderStaleDetail.model_validate({**_example(RenderStaleDetail), 'error': 'gone'})


def test_the_render_presets_are_the_three_designed() -> None:
    body = {'preset': 'portrait_1080p'}
    assert wire.RenderRequest.model_validate(body).preset == 'portrait_1080p'
    with pytest.raises(ValidationError):
        wire.RenderRequest.model_validate({'preset': 'cinema_4k'})


# --- the export --------------------------------------------------------------------


def test_the_library_document_holds_every_create_model() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert set(schemas) >= EXPECTED


def test_the_export_lists_the_create_module() -> None:
    assert set(export.LIBRARY_MODEL_MODULES) >= OWN_MODULES


def test_the_typescript_has_every_create_model() -> None:
    text = export.render_library_wire_ts()
    for name in EXPECTED:
        assert f'export interface {name} {{' in text, name


# --- chapter 8: the fields added to the models of chapter 5 -----------------------------------


def _without(model: type[BaseModel], *names: str) -> dict[str, Any]:
    return {k: v for k, v in _example(model).items() if k not in names}


def test_a_chapter_5_event_answer_still_validates_with_the_new_fields_at_their_defaults() -> None:
    row = Event.model_validate(_without(Event, 'note', 'note_suggestion', 'revision'))
    assert (row.note, row.note_suggestion, row.revision) == (None, None, 0)
    assert set(_example(Event)) >= {'note', 'note_suggestion', 'revision'}


def test_a_chapter_5_memory_answer_still_validates_with_the_new_fields_at_their_defaults() -> None:
    card = wire.MemoryCard.model_validate(
        _without(wire.MemoryCard, 'stage', 'n_new_photos', 'surfaced')
    )
    assert (card.stage, card.n_new_photos, card.surfaced) == ('ready', 0, None)
    memory = Memory.model_validate(
        _without(Memory, 'stage', 'n_new_photos', 'surfaced', 'note', 'facts', 'n_added')
    )
    assert (memory.note, memory.facts, memory.n_added) == (None, [], 0)


def test_the_two_new_memory_kinds_and_the_lifecycle_stage() -> None:
    card = _example(wire.MemoryCard)
    for kind in ('rediscover', 'tradition'):
        assert wire.MemoryCard.model_validate({**card, 'kind': kind}).kind == kind
    for stage in ('draft', 'ready'):
        assert wire.MemoryCard.model_validate({**card, 'stage': stage}).stage == stage
    with pytest.raises(ValidationError):
        wire.MemoryCard.model_validate({**card, 'stage': 'done'})
    assert wire.MemoriesQuery.model_validate({}).stage is None
    assert wire.MemoriesQuery.model_validate({'stage': 'draft'}).stage == 'draft'
    assert not hasattr(wire, 'MemoryStage')


def test_the_memory_list_serves_the_kinds_and_defaults_to_none() -> None:
    page = _without(wire.Memories, 'kinds')
    assert wire.Memories.model_validate(page).kinds == []
    assert _example(wire.Memories)['kinds']


def test_a_memory_patch_can_set_or_clear_a_note() -> None:
    assert MemoryPatch.model_validate({'note': 'x', 'expected_revision': 1}).note == 'x'
    cleared = MemoryPatch.model_validate({'note': None, 'expected_revision': 1})
    assert 'note' in cleared.model_fields_set
    with pytest.raises(ValidationError):
        MemoryPatch.model_validate({'note': 'x' * 2001, 'expected_revision': 1})
    with pytest.raises(ValidationError):
        MemoryPatch.model_validate({'expected_revision': 1})


def test_the_settings_serve_a_time_zone_and_its_options() -> None:
    row = LibrarySettings.model_validate(
        _without(LibrarySettings, 'time_zone', 'time_zone_options')
    )
    assert (row.time_zone, row.time_zone_options) == (None, [])
    assert 'time_zone_options' not in LibrarySettingsPatch.model_fields
    cleared = LibrarySettingsPatch.model_validate({'time_zone': None, 'expected_revision': 1})
    assert 'time_zone' in cleared.model_fields_set


def test_a_calendar_source_serves_its_switches_and_trust() -> None:
    row = calendar_wire.CalendarSource.model_validate(
        _without(
            calendar_wire.CalendarSource, 'auto_album_min_photos', 'auto_accept_min_score', 'trust'
        )
    )
    assert (row.auto_album_min_photos, row.auto_accept_min_score, row.trust) == (None, None, None)
    assert 'trust' not in calendar_wire.CalendarSourceToggle.model_fields


def test_a_toggle_leaving_a_switch_out_means_unchanged_and_null_means_off() -> None:
    toggle = calendar_wire.CalendarSourceToggle
    left_out = toggle.model_validate({'source_id': 's', 'enabled': True})
    assert not {'auto_album_min_photos', 'auto_accept_min_score'} & left_out.model_fields_set
    off = toggle.model_validate(
        {
            'source_id': 's',
            'enabled': True,
            'auto_album_min_photos': None,
            'auto_accept_min_score': None,
        }
    )
    assert {'auto_album_min_photos', 'auto_accept_min_score'} <= off.model_fields_set
    for bad in (
        {'auto_album_min_photos': 0},
        {'auto_accept_min_score': 0.4},
        {'auto_accept_min_score': 1.1},
    ):
        with pytest.raises(ValidationError):
            toggle.model_validate({'source_id': 's', 'enabled': True, **bad})


def test_a_match_says_who_decided_it() -> None:
    row = _without(calendar_wire.CalendarMatch, 'decided_by')
    assert calendar_wire.CalendarMatch.model_validate(row).decided_by is None
    for who in ('person', 'auto'):
        assert (
            calendar_wire.CalendarMatch.model_validate({**row, 'decided_by': who}).decided_by == who
        )
    with pytest.raises(ValidationError):
        calendar_wire.CalendarMatch.model_validate({**row, 'decided_by': 'machine'})
