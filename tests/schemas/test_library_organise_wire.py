"""The gallery's organise-phase wire models: examples, refusals, the interface rules, the export."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.db.models.gallery import FILE_ROLES
from src.db.models.photos import SOURCE_STATES
from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import PENDING
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation import (
    library_browse,
    library_organise as wire,
    library_photo_detail,
    library_rules,
    library_search,
    library_trash,
)
from src.schemas.curation.library_create import LibrarySettings, LibrarySettingsPatch
from src.schemas.curation.library_organise import (
    WIRE_BASES,
    WIRE_MODELS,
    AnnotationsRequest,
    CaptureLocationWire,
    CaptureWire,
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibrarySelection,
    PhotoTile,
    TimelineLocateQuery,
    TimelinePhotosQuery,
    sample,
)
from src.schemas.curation.library_photo_detail import ExcludedBy, PhotoDetail, PhotoMotion
from src.schemas.curation.library_trash import KeptForModels, TrashEmptyRequest, TrashEmptyResponse
from src.services.library import query


# the organise phase's models: its saved rules (library_rules), trash (library_trash) and search
# (library_search) included
ORGANISE = (
    *WIRE_MODELS,
    *library_photo_detail.WIRE_MODELS,
    *library_browse.WIRE_MODELS,
    *library_rules.WIRE_MODELS,
    *library_trash.WIRE_MODELS,
    *library_search.WIRE_MODELS,
)
MODELS = pytest.mark.parametrize('model', ORGANISE, ids=lambda m: m.__name__)
SCHEMA_DIR = Path(__file__).resolve().parents[2] / 'src' / 'schemas' / 'curation'
FORBIDDEN_WORDS = ('opensearch', 'projection', 'drain', 'search_after', 'estimate', 'size_class')


def _all_examples(model: type[BaseModel]) -> list[dict[str, Any]]:
    extra = model.model_config.get('json_schema_extra')
    assert isinstance(extra, dict), f'{model.__name__} has no example'
    return list(extra['examples'])  # type: ignore[arg-type]


@MODELS
def test_every_model_has_examples_that_validate(model: type[BaseModel]) -> None:
    for item in _all_examples(model):
        model.model_validate(item)


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_all_examples(model)[0], 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in ORGANISE if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    # The frontend stubs use the example as the served answer, so it must not leave a field out.
    for item in _all_examples(model):
        names = {f.alias or n for n, f in model.model_fields.items()} | set(
            model.model_computed_fields
        )
        assert set(item) == names, f'{model.__name__}: missing {names - set(item)}'


def test_every_model_of_the_file_is_exported() -> None:
    defined = {
        v
        for v in vars(wire).values()
        if isinstance(v, type) and issubclass(v, BaseModel) and v.__module__ == wire.__name__
    }
    assert set(WIRE_MODELS) == defined - WIRE_BASES


def test_no_field_names_the_search_service_a_projection_or_a_drain() -> None:
    for model in ORGANISE:
        for name in model.model_fields:
            assert not any(word in name for word in FORBIDDEN_WORDS), f'{model.__name__}.{name}'


def test_every_list_answer_carries_a_cursor_and_the_totals() -> None:
    pages = [m for m in ORGANISE if issubclass(m, CountedPage)]
    assert {m.__name__ for m in pages} >= {'TimelinePhotos', 'TrashPage', 'LibrarySearch', 'Places'}
    for model in pages:
        assert {'next_cursor', 'total', 'total_capped', 'total_unknown'} <= set(model.model_fields)


# --- the selection, the filter and the acts ---------------------------------


def test_a_selection_is_ids_a_filter_or_both_never_neither() -> None:
    # change note 1 of lane L-A3: named photos and a filter (with its months) are one selection
    LibrarySelection(image_ids=['a'])
    LibrarySelection(filter=LibraryFilter(favourite=True), buckets=['2019-06'])
    LibrarySelection.model_validate({'image_ids': ['a'], 'filter': {}, 'buckets': ['2019-06']})
    for bad in (
        {},
        {'image_ids': ['a'], 'buckets': ['2019-06']},
    ):
        with pytest.raises(ValidationError):
            LibrarySelection.model_validate(bad)


def test_a_selection_of_ids_is_bounded_and_has_no_exclusion_list() -> None:
    with pytest.raises(ValidationError):
        LibrarySelection(image_ids=[str(i) for i in range(wire.MAX_SELECTION_IDS + 1)])
    with pytest.raises(ValidationError, match='extra_forbidden'):
        LibrarySelection.model_validate({'filter': {}, 'except_ids': ['a']})


def test_the_filter_has_the_person_terms_and_a_default_visibility() -> None:
    f = LibraryFilter(person=['p1'], person_any=['p2', 'p3'])
    assert f.person == ['p1']
    assert f.visibility == 'default'
    assert LibraryFilter(geo_bbox=[-10, 36, -6, 42]).geo_bbox == [-10, 36, -6, 42]
    with pytest.raises(ValidationError):
        LibraryFilter(geo_bbox=[1, 2, 3])


def test_the_filter_has_the_curate_terms_and_a_list_that_sends_none_sends_none() -> None:
    f = LibraryFilter(collapse_stacks=True, quality='low')
    assert (f.collapse_stacks, f.quality) == (True, 'low')
    blank = LibraryFilter()
    assert (blank.collapse_stacks, blank.quality) == (None, None)
    with pytest.raises(ValidationError):
        LibraryFilter(quality='bad')


def test_an_annotation_names_at_least_one_field_under_the_key_set() -> None:
    body = {'selection': {'image_ids': ['a']}, 'set': {'pick': 'reject'}}
    assert AnnotationsRequest.model_validate(body).set_.pick == 'reject'
    with pytest.raises(ValidationError):
        AnnotationsRequest.model_validate({**body, 'set': {}})


def test_emptying_the_trash_needs_the_count_the_person_saw() -> None:
    TrashEmptyRequest(dry_run=True)
    TrashEmptyRequest(confirm_count=12)
    with pytest.raises(ValidationError):
        TrashEmptyRequest()


def test_locate_takes_one_of_a_date_and_a_photo() -> None:
    TimelineLocateQuery(date='2019-06-14')
    TimelineLocateQuery(image_id='a')
    for bad in ({}, {'date': '2019-06-14', 'image_id': 'a'}):
        with pytest.raises(ValidationError):
            TimelineLocateQuery.model_validate(bad)


def test_the_timeline_order_has_added_and_the_page_is_bounded() -> None:
    assert TimelinePhotosQuery(bucket='2019-06', order='added').order == 'added'
    with pytest.raises(ValidationError):
        TimelinePhotosQuery(bucket='2019-06', limit=wire.MAX_PAGE + 1)


# --- the photo models -------------------------------------------------------


def test_a_tile_can_carry_live_and_raw_and_a_detail_files_and_faces() -> None:
    tile = PhotoTile.model_validate({**sample(PhotoTile), 'badges': ['live', 'raw']})
    assert tile.badges == ['live', 'raw']
    detail = PhotoDetail.model_validate(sample(PhotoDetail))
    assert detail.files[0].role == 'raw'
    assert detail.faces[0].box == [0.3, 0.1, 0.5, 0.4]
    assert detail.people[0].person_id == detail.faces[0].person_id


def test_a_tile_names_its_stack_and_a_detail_the_rules_that_exclude_it() -> None:
    tile = PhotoTile.model_validate({**sample(PhotoTile), 'badges': ['stack'], 'stack_size': 4})
    assert (tile.badges, tile.stack_size) == (['stack'], 4)
    assert PhotoTile.model_validate(sample(PhotoTile)).stack_size is None
    detail = PhotoDetail.model_validate(sample(PhotoDetail))
    assert [e.level for e in detail.excluded_by] == ['show_less']
    assert set(ExcludedBy.model_fields) == {'rule_id', 'level', 'reason_label'}
    bare = {k: v for k, v in sample(PhotoDetail).items() if k != 'excluded_by'}
    assert PhotoDetail.model_validate(bare).excluded_by == []
    with pytest.raises(ValidationError):
        ExcludedBy.model_validate({**sample(ExcludedBy), 'level': 'loud'})


def test_the_wire_words_match_the_stored_vocabularies() -> None:
    assert set(wire.FileRole.__args__) == set(FILE_ROLES)  # type: ignore[attr-defined]
    assert set(wire.SourceState.__args__) == set(SOURCE_STATES)  # type: ignore[attr-defined]


#: The one field the wire names differently: the full serial is never served, only its end.
CAPTURE_RENAMES = {'camera_serial': 'serial_suffix'}
CAPTURE_NOT_SERVED = {
    'content_identifier',
    'exported_edits',
    'face_regions',
    'hdr_kind',
    'projection',
}
"""Never served in ``capture``: ``exported_edits`` and ``face_regions`` are the input of an import (they become
claims at ingest, never a value the file has); ``projection`` is served as the photo's ``panorama``;
``content_identifier`` is the key that pairs a Live photo with its clip, kept in ``photo_capture``;
``hdr_kind`` is served on the photo's info (``PhotoDetail.hdr_kind``) and in the phone feed, not in ``capture``."""


def test_capture_wire_has_every_field_of_capture_metadata() -> None:
    domain = {
        CAPTURE_RENAMES.get(n, n)
        for n in CaptureMetadata.__dataclass_fields__
        if n not in CAPTURE_NOT_SERVED
    }
    assert domain == set(CaptureWire.model_fields)


def test_capture_location_wire_has_every_field_of_capture_location() -> None:
    assert set(CaptureLocation.__dataclass_fields__) == set(CaptureLocationWire.model_fields)


def test_the_wire_serves_four_characters_of_the_serial_at_most() -> None:
    assert 'camera_serial' not in CaptureWire.model_fields
    example = sample(CaptureWire)
    assert len(example['serial_suffix']) <= 4
    assert CaptureWire.model_validate(example).keywords_read == ['food', 'lisbon']


# --- kept for models --------------------------------------------------------


def test_kept_for_models_with_nothing_kept_and_with_two_projects() -> None:
    none, two = (KeptForModels.model_validate(e) for e in _all_examples(KeptForModels))
    assert none.n_photos == 0
    assert none.projects == []
    assert [p.project for p in two.projects] == ['cars', 'vans']
    assert sum(p.n_photos for p in two.projects) == two.n_photos


def test_the_empty_trash_answers_carry_kept_for_models() -> None:
    assert 'kept_for_models' in TrashEmptyResponse.model_fields
    assert 'kept_for_models' in library_trash.TrashEmptyJobResult.model_fields


def test_kept_for_models_is_defined_once_in_the_schemas() -> None:
    hits = [
        p.name
        for p in SCHEMA_DIR.glob('*.py')
        if re.search(r'^class KeptForModels\b', p.read_text(), re.M)
    ]
    assert hits == ['library_trash.py']


# --- the export -------------------------------------------------------------


def test_the_library_document_has_no_paths_and_every_model_once() -> None:
    doc = json.loads(export.render_library_models_json())
    assert doc['paths'] == {}
    names = set(doc['components']['schemas'])
    assert {m.__name__ for m in ORGANISE} <= names
    assert 'JobRefWire' in names
    assert not [n for n in names if n.endswith(('-Input', '-Output'))]


def test_answers_are_exported_with_every_field_required_and_requests_with_defaults_optional() -> (
    None
):
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert 'total_capped' in schemas['TimelinePhotos']['required']
    assert 'visibility' not in schemas['LibraryFilter'].get('required', [])
    assert schemas['AnnotationsRequest']['required'] == ['selection', 'set']


# --- chapter 8: smart albums of calendar entries, the age beside a person, collections ------------


def test_a_chapter_5_smart_album_answer_validates_with_the_new_fields_at_their_defaults() -> None:
    row = {
        k: v
        for k, v in sample(library_rules.SmartAlbum).items()
        if k not in {'state', 'mode', 'calendar_event', 'n_added', 'n_removed'}
    }
    album = library_rules.SmartAlbum.model_validate(row)
    assert (album.state, album.mode, album.calendar_event) == ('saved', 'sync', None)
    assert (album.n_added, album.n_removed) == (0, 0)


def test_a_calendar_album_is_served_but_never_written_by_hand() -> None:
    row = {**sample(library_rules.SmartAlbum), 'kind': 'calendar_album'}
    assert library_rules.SmartAlbum.model_validate(row).kind == 'calendar_album'
    body = {**sample(library_rules.SmartAlbumWrite), 'kind': 'calendar_album'}
    with pytest.raises(ValidationError):
        library_rules.SmartAlbumWrite.model_validate(body)
    assert library_rules.SmartAlbumWrite.model_validate({**body, 'kind': 'saved_search'})


def test_the_photo_person_has_an_age_that_defaults_to_none() -> None:
    row = {
        k: v for k, v in sample(library_photo_detail.PhotoPersonWire).items() if k != 'age_years'
    }
    assert library_photo_detail.PhotoPersonWire.model_validate(row).age_years is None
    assert 'age_years' in sample(library_photo_detail.PhotoPersonWire)


def test_the_search_answer_carries_collections_and_defaults_to_none_found() -> None:
    row = {k: v for k, v in sample(library_search.LibrarySearch).items() if k != 'collections'}
    assert library_search.LibrarySearch.model_validate(row).collections == []
    assert sample(library_search.LibrarySearch)['collections']


# --- chapter 9: the new filter terms, the new fields and the pending families -----------------

SCOPE = FilterScope(project_id=uuid.uuid4())


def test_a_filter_that_sends_none_of_the_chapter_9_terms_sends_none() -> None:
    blank = LibraryFilter()
    assert (blank.folder, blank.rule, blank.size_min_bytes, blank.size_max_bytes, blank.colour) == (
        None,
        None,
        None,
        None,
        None,
    )


def test_no_filter_term_is_pending_so_every_chapter_9_term_compiles() -> None:
    assert dict(PENDING) == {}
    terms: list[dict[str, Any]] = [
        {'folder': 'source/nas/Trips/'},
        {'size_min_bytes': 1_000_000},
        {'size_max_bytes': 5_000_000},
        {'colour': ['red']},
    ]
    for term in terms:
        query.build(SCOPE, query.ListSpec(query.spec_of(LibraryFilter(**term))))


def test_a_list_that_sets_none_builds_the_statement_it_built_before() -> None:
    built = query.build(SCOPE, query.ListSpec(query.spec_of(LibraryFilter())))
    before = query.build(SCOPE, query.ListSpec(LibraryFilterSpec()))
    assert (built.where, dict(built.params), built.segments) == (
        before.where,
        dict(before.params),
        before.segments,
    )


def test_the_chapter_9_terms_reach_the_spec_with_their_values() -> None:
    spec = query.spec_of(LibraryFilter(colour=['red', 'blue'], size_min_bytes=1, folder='a/b'))
    assert (spec.colour, spec.size_min_bytes, spec.folder) == (('red', 'blue'), 1, 'a/b')


def test_the_rule_term_is_a_library_rule_as_json() -> None:
    rule = {'match': 'any', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    assert LibraryFilter(rule=json.dumps(rule)).rule == json.dumps(rule)
    for bad in ('not json', '{}', json.dumps({'match': 'all', 'rules': []}), '[]'):
        with pytest.raises(ValidationError):
            LibraryFilter(rule=bad)


def test_a_size_range_is_not_negative_and_not_upside_down() -> None:
    assert LibraryFilter(size_min_bytes=0, size_max_bytes=0)
    for bad in ({'size_min_bytes': -1}, {'size_min_bytes': 5, 'size_max_bytes': 4}):
        with pytest.raises(ValidationError):
            LibraryFilter(**bad)


def test_old_tile_and_detail_answers_validate_with_the_new_fields_at_their_defaults() -> None:
    tile = {k: v for k, v in sample(PhotoTile).items() if k != 'motion_url'}
    assert PhotoTile.model_validate(tile).motion_url is None
    detail = {k: v for k, v in sample(PhotoDetail).items() if k != 'has_text_lines'}
    assert PhotoDetail.model_validate(detail).has_text_lines is False
    assert {'motion_url'} <= set(sample(PhotoTile))
    assert {'has_text_lines'} <= set(sample(PhotoDetail))


def test_old_settings_answers_and_patches_validate_with_the_chapter_9_keys_at_their_defaults() -> (
    None
):
    keys = {
        'faces_enabled': True,
        'quarantine': False,
        'quarantine_days': 30,
        'face_regions_import': False,
        'face_regions_export': False,
        'storage_tree': False,
        'storage_tree_template': '{yyyy}/{yyyy}-{MM}-{dd}/{filename}',
        'health_check_minutes': 60,
        'health_check_share': 0.05,
    }
    full = sample(LibrarySettings)
    old = {k: v for k, v in full.items() if k not in keys}
    served = LibrarySettings.model_validate(old)
    assert {k: getattr(served, k) for k in keys} == keys
    assert set(keys) <= set(full)
    assert set(keys) <= set(LibrarySettingsPatch.model_fields)
    patch = LibrarySettingsPatch.model_validate({'quarantine': True, 'expected_revision': 3})
    assert patch.quarantine is True
    for bad in (
        {'quarantine_days': 0},
        {'health_check_minutes': 0},
        {'health_check_share': 1.5},
        {'health_check_share': 0},
    ):
        with pytest.raises(ValidationError):
            LibrarySettingsPatch.model_validate({**bad, 'expected_revision': 3})


def test_a_folder_answer_is_a_counted_page_of_named_nodes() -> None:
    assert issubclass(library_browse.Folders, CountedPage)
    node = sample(library_browse.FolderNode)
    assert {'name', 'path', 'count', 'count_capped', 'has_children'} <= set(node)


def test_a_text_line_has_a_box_and_a_polygon_in_the_displayed_frame() -> None:
    line = sample(wire.PhotoTextLine)
    assert wire.PhotoTextLine.model_validate(line).box == line['box']
    for bad in ({'box': [0.1, 0.2, 0.3]}, {'box': [0.5, 0.1, 0.4, 0.2]}, {'seq': -1}):
        with pytest.raises(ValidationError):
            wire.PhotoTextLine.model_validate({**line, **bad})


def test_the_presets_are_served_rules_and_a_saved_search_carries_words_or_an_example() -> None:
    preset = library_rules.RulePreset.model_validate(sample(library_rules.RulePreset))
    assert library_rules.LibraryRule.model_validate(preset.rule.model_dump())
    body = sample(library_rules.SearchSaveRequest)
    assert library_rules.SearchSaveRequest.model_validate(body)
    for bad in ({'title': ''}, {'q': 'x' * 501}):
        with pytest.raises(ValidationError):
            library_rules.SearchSaveRequest.model_validate({**body, **bad})


def test_the_colour_choices_are_served_with_the_count_of_photos_without_colours() -> None:
    assert {'colours', 'without_colours', 'sentence'} <= set(
        library_search.ColourChoices.model_fields
    )
    assert {'name', 'label', 'swatch'} == set(library_search.ColourChoice.model_fields)


def test_tile_and_detail_carry_the_panorama_kind_defaulting_to_null() -> None:
    for model in (PhotoTile, PhotoDetail):
        body = sample(model)
        assert 'panorama' in body
        assert model.model_validate(body).panorama is None
        assert model.model_validate({**body, 'panorama': 'equirectangular'}).panorama == (
            'equirectangular'
        )
        with pytest.raises(ValidationError):
            model.model_validate({**body, 'panorama': 'cylindrical'})


def test_a_photo_detail_serves_its_motion_refusal_as_a_code_and_a_sentence_or_null() -> None:
    from pydantic import ValidationError

    assert PhotoDetail.model_validate(sample(PhotoDetail)).motion is None
    assert 'motion_note' not in PhotoDetail.model_fields
    refused = PhotoMotion.model_validate(sample(PhotoMotion))
    assert (refused.code, refused.note.endswith('.')) == ('outside_file', True)
    with pytest.raises(ValidationError):
        PhotoMotion.model_validate({'code': 'made_up', 'note': 'x'})
