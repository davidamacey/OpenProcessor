"""The gallery's organise-phase wire models: examples, refusals, the interface rules, the export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.db.models.gallery import FILE_ROLES
from src.db.models.photos import SOURCE_STATES
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.schemas.curation import (
    library_organise as wire,
    library_rules,
    library_search,
    library_trash,
)
from src.schemas.curation.library_organise import (
    WIRE_BASES,
    WIRE_MODELS,
    AnnotationsRequest,
    CaptureLocationWire,
    CaptureWire,
    CountedPage,
    ExcludedBy,
    LibraryFilter,
    LibraryResponse,
    LibrarySelection,
    PhotoDetail,
    PhotoTile,
    TimelineLocateQuery,
    TimelinePhotosQuery,
    sample,
)
from src.schemas.curation.library_trash import KeptForModels, TrashEmptyRequest, TrashEmptyResponse


# the organise phase's models: its saved rules (library_rules), trash (library_trash) and search
# (library_search) included
ORGANISE = (
    *WIRE_MODELS,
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
        names = {f.alias or n for n, f in model.model_fields.items()}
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
CAPTURE_NOT_SERVED = {'exported_edits'}
"""The input of an import: it becomes claims at ingest and is never a value the file has."""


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
    row = {k: v for k, v in sample(wire.PhotoPersonWire).items() if k != 'age_years'}
    assert wire.PhotoPersonWire.model_validate(row).age_years is None
    assert 'age_years' in sample(wire.PhotoPersonWire)


def test_the_search_answer_carries_collections_and_defaults_to_none_found() -> None:
    row = {k: v for k, v in sample(library_search.LibrarySearch).items() if k != 'collections'}
    assert library_search.LibrarySearch.model_validate(row).collections == []
    assert sample(library_search.LibrarySearch)['collections']
