"""Chapter 9 wire models of the tidy and in-and-out screens: examples, refusals, bounds, the export."""

from __future__ import annotations

import json
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.domain.location_policy import LOCATION_POLICIES
from src.schemas.curation import library_tidy as wire
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample
from src.schemas.curation.library_tidy import WIRE_MODELS


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'Cleanup',
    'CleanupCategory',
    'DuplicateFiles',
    'DuplicateFile',
    'CleanupMergeRequest',
    'CleanupSkippedStack',
    'CleanupMergeResult',
    'Quarantine',
    'QuarantineItem',
    'QuarantineRestoreRequest',
    'ZipChoice',
    'ZipEstimateRequest',
    'ZipEstimate',
    'ZipExportRequest',
    'ZipExport',
    'StorageTree',
    'ImportBatchRequest',
    'ImportItem',
    'ImportedItem',
    'ImportBatchResult',
    'Imports',
    'Automation',
    'Automations',
    'AutomationOption',
    'AutomationAction',
    'AutomationTrigger',
    'AutomationPreview',
    'AutomationRun',
    'AutomationRuns',
    'ExportTemplate',
    'ExportTemplatePut',
}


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
def test_an_answer_example_names_every_field_and_round_trips(model: type[BaseModel]) -> None:
    body = _example(model)
    assert set(body) == {f.alias or n for n, f in model.model_fields.items()}
    assert model.model_validate(body).model_dump(mode='json', exclude_unset=True) == body


def test_the_models_are_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_the_paged_lists_are_counted_pages() -> None:
    for model in (wire.DuplicateFiles, wire.Quarantine, wire.Imports, wire.Automations):
        assert issubclass(model, CountedPage), model.__name__
    assert issubclass(wire.AutomationRuns, CountedPage)


def test_the_five_cleanup_categories_are_the_interface_list() -> None:
    kinds = get_args(wire.CleanupCategory.model_fields['kind'].annotation)
    assert set(kinds) == {'duplicate_files', 'near_copies', 'utility', 'blurry', 'large_videos'}


def test_a_category_serves_its_three_byte_figures_apart() -> None:
    fields = set(wire.CleanupCategory.model_fields)
    assert {'bytes', 'bytes_freed', 'bytes_moved', 'sentence'} <= fields
    with pytest.raises(ValidationError):
        wire.CleanupCategory.model_validate({**_example(wire.CleanupCategory), 'bytes_moved': -1})


def test_the_zip_location_choices_map_one_to_one_onto_the_location_policies() -> None:
    choices = get_args(wire.ZipExportRequest.model_fields['location'].annotation)
    assert set(choices) == {'keep', 'coarse', 'drop', 'strip'}
    mapped = {'keep': 'store', 'coarse': 'store_coarse', 'drop': 'drop', 'strip': 'drop'}
    assert set(mapped.values()) == set(LOCATION_POLICIES)
    with pytest.raises(ValidationError):
        wire.ZipExportRequest.model_validate({**_example(wire.ZipExportRequest), 'location': 'x'})


def test_a_merge_names_stacks_or_all_never_neither_or_both() -> None:
    ok: dict[str, Any] = {'dry_run': True}
    assert wire.CleanupMergeRequest.model_validate({**ok, 'stack_ids': ['a']})
    assert wire.CleanupMergeRequest.model_validate({**ok, 'all_near_copies': True})
    bad_bodies: list[dict[str, Any]] = [
        {},
        {'stack_ids': ['a'], 'all_near_copies': True},
        {'stack_ids': []},
    ]
    for bad in bad_bodies:
        with pytest.raises(ValidationError):
            wire.CleanupMergeRequest.model_validate({**ok, **bad})


@pytest.mark.parametrize(
    ('model', 'field', 'limit'),
    [
        (wire.QuarantineRestoreRequest, 'item_ids', 500),
        (wire.ImportBatchRequest, 'items', 500),
    ],
    ids=lambda v: getattr(v, '__name__', str(v)),
)
def test_a_batch_is_bounded(model: type[BaseModel], field: str, limit: int) -> None:
    one = _example(model)[field][0]
    model.model_validate({field: [one] * limit})
    for bad in ([], [one] * (limit + 1)):
        with pytest.raises(ValidationError):
            model.model_validate({field: bad})


def test_an_import_item_needs_what_its_subject_needs() -> None:
    row = _example(wire.ImportItem)
    assert wire.ImportItem.model_validate(row).subject_kind == 'photo'
    with pytest.raises(ValidationError):
        wire.ImportItem.model_validate({**row, 'image_id': None})
    with pytest.raises(ValidationError):
        wire.ImportItem.model_validate({**row, 'latitude': None})
    with pytest.raises(ValidationError):
        wire.ImportItem.model_validate({**row, 'subject_kind': 'album', 'title': None})
    with pytest.raises(ValidationError):
        wire.ImportItem.model_validate({**row, 'subject_kind': 'video'})


def test_the_import_result_counts_the_three_outcomes() -> None:
    assert {'written', 'unchanged', 'kept_person_change'} <= set(
        wire.ImportBatchResult.model_fields
    )


def test_the_automation_lists_are_closed() -> None:
    assert set(get_args(wire.AutomationTrigger.model_fields['kind'].annotation)) == {
        'ingested',
        'text_read',
        'meanings_done',
        'person_confirmed',
    }
    assert set(get_args(wire.AutomationAction.model_fields['kind'].annotation)) == {
        'add_to_album',
        'add_keyword',
        'set_favourite',
        'archive',
    }
    assert 'action_id' in wire.AutomationAction.model_fields


def test_an_action_carries_exactly_what_its_kind_needs() -> None:
    album = {'kind': 'add_to_album', 'album_id': 'a'}
    assert wire.AutomationAction.model_validate(album).action_id is None
    for bad in (
        {'kind': 'add_to_album'},
        {'kind': 'add_keyword'},
        {'kind': 'archive', 'album_id': 'a'},
        {'kind': 'set_favourite', 'keyword': 'x'},
        {**album, 'keyword': 'x'},
    ):
        with pytest.raises(ValidationError):
            wire.AutomationAction.model_validate(bad)


def test_an_automation_has_one_to_ten_actions_and_a_request_leaves_identity_out() -> None:
    row = _example(wire.Automation)
    assert wire.Automation.model_validate(row).rule_id == row['rule_id']
    bare = {k: v for k, v in row.items() if k not in {'rule_id', 'revision'}}
    parsed = wire.Automation.model_validate(bare)
    assert (parsed.rule_id, parsed.revision) == (None, None)
    for bad in ([], [bare['actions'][0]] * 11):
        with pytest.raises(ValidationError):
            wire.Automation.model_validate({**bare, 'actions': bad})


def test_the_models_are_exported_once_each() -> None:
    names = set(json.loads(export.render_library_models_json())['components']['schemas'])
    assert names >= EXPECTED
