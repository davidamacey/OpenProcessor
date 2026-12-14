"""The gallery's metadata-phase wire models: examples, refusals, the interface rules, the export."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_metadata as wire
from src.schemas.curation.library_metadata import (
    WIRE_MODELS,
    CaptureTimeRequest,
    GeotagRequest,
    KeywordPatch,
    KeywordsRequest,
    LocationRequest,
    MediaMetadata,
    MediaSelection,
    SidecarExportRequest,
    TextRequest,
    TrackCard,
    TracksQuery,
)
from src.schemas.curation.library_organise import CaptureWire, CountedPage, LibraryResponse, sample


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
SEL = {'media_ids': ['a']}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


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
    names = {f.alias or n for n, f in model.model_fields.items()}
    assert set(_example(model)) == names


def test_the_models_are_every_model_of_the_file_and_none_of_organise() -> None:
    assert all(m.__module__ == wire.__name__ for m in WIRE_MODELS)
    assert {m.__name__ for m in WIRE_MODELS} >= {
        'MetadataReport',
        'MediaMetadata',
        'Track',
        'Videos',
    }


def test_every_list_answer_carries_a_cursor_and_the_totals() -> None:
    pages = [m for m in WIRE_MODELS if issubclass(m, CountedPage)]
    assert {m.__name__ for m in pages} == {
        'KeywordTree',
        'Tracks',
        'GpxUpload',
        'Videos',
        'LibraryOperations',
    }
    for model in pages:
        assert {'next_cursor', 'total', 'total_capped', 'total_unknown'} <= set(model.model_fields)


def test_the_metadata_models_reuse_the_capture_wire_of_organise() -> None:
    assert MediaMetadata.model_fields['read'].annotation is CaptureWire
    assert MediaMetadata.model_fields['effective'].annotation is CaptureWire
    assert not any(m.__name__ == 'CaptureWire' for m in WIRE_MODELS)


# --- selection and edits ----------------------------------------------------


def test_a_media_selection_is_ids_or_a_filter_never_both_nor_neither() -> None:
    MediaSelection(media_ids=['a'])
    MediaSelection.model_validate({'filter': {'serial_suffix': '4821'}})
    for bad in ({}, {'media_ids': ['a'], 'filter': {}}):
        with pytest.raises(ValidationError):
            MediaSelection.model_validate(bad)
    with pytest.raises(ValidationError, match='extra_forbidden'):
        MediaSelection.model_validate({'filter': {}, 'except_ids': ['a']})


def test_a_media_selection_of_ids_is_bounded() -> None:
    with pytest.raises(ValidationError):
        MediaSelection(media_ids=[str(i) for i in range(5_001)])


def test_a_capture_time_edit_gives_exactly_one_change() -> None:
    CaptureTimeRequest.model_validate({'selection': SEL, 'shift_minutes': -30})
    CaptureTimeRequest.model_validate({'selection': SEL, 'set_taken_local': '2019-06-14T18:22:05'})
    for bad in (
        {},
        {'shift_minutes': 1, 'set_offset_minutes': 60},
        {'set_offset_minutes': 15 * 60},
    ):
        with pytest.raises(ValidationError):
            CaptureTimeRequest.model_validate({'selection': SEL, **bad})


def test_a_location_must_be_a_real_position() -> None:
    LocationRequest.model_validate({'selection': SEL, 'lat': 38.7, 'lon': -9.1})
    for bad in ({'lat': 91, 'lon': 0}, {'lat': 0, 'lon': 181}):
        with pytest.raises(ValidationError):
            LocationRequest.model_validate({'selection': SEL, **bad})


def test_a_text_edit_and_a_keyword_edit_change_something() -> None:
    TextRequest.model_validate({'selection': SEL, 'caption': ''})
    KeywordsRequest.model_validate({'selection': SEL, 'remove': ['Travel']})
    with pytest.raises(ValidationError):
        TextRequest.model_validate({'selection': SEL})
    with pytest.raises(ValidationError):
        KeywordsRequest.model_validate({'selection': SEL})
    with pytest.raises(ValidationError):
        KeywordPatch.model_validate({})


def test_dry_run_is_off_by_default_on_every_edit() -> None:
    assert (
        CaptureTimeRequest.model_validate({'selection': SEL, 'shift_minutes': 1}).dry_run is False
    )
    assert GeotagRequest().dry_run is False
    assert GeotagRequest().selection is None


def test_a_sidecar_export_goes_to_the_mirror_unless_asked_otherwise() -> None:
    assert SidecarExportRequest().destination == 'mirror'
    assert SidecarExportRequest(destination='beside_original').destination == 'beside_original'
    with pytest.raises(ValidationError):
        SidecarExportRequest.model_validate({'destination': 'elsewhere'})


def test_the_track_window_is_read_from_the_keys_from_and_to() -> None:
    q = TracksQuery.model_validate({'from': '2019-06-01', 'to': '2019-06-30', 'limit': 50})
    assert (q.time_from, q.to, q.limit) == ('2019-06-01', '2019-06-30', 50)


def test_a_track_card_serves_the_video_it_was_read_from_null_for_a_gpx_track() -> None:
    card = _example(TrackCard)
    assert 'image_id' in TrackCard.model_fields
    assert card['image_id'] is None
    assert TrackCard.model_validate(card).image_id is None
    assert TrackCard.model_validate({**card, 'image_id': 'vid-1'}).image_id == 'vid-1'
    assert 'image_id' in _example(wire.Track)


def test_no_field_names_the_search_service_a_projection_or_a_drain() -> None:
    for model in WIRE_MODELS:
        for name in model.model_fields:
            assert not any(w in name for w in ('opensearch', 'projection', 'drain', 'estimate'))


# --- the export -------------------------------------------------------------


def test_the_library_document_holds_every_model_of_this_phase() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert 'MetadataOpResponse' in schemas
    assert 'CaptureWire' in schemas
