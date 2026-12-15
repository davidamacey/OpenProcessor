"""Wire models of chapter 12 (prints and books): examples, refusals, the interface rules
(chapter 12 INTERFACE sections 5, 6, 11 and 12), the export."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.domain.print_words import RESOLUTION_WORDS
from src.routers.curation import library_prints as prints_router
from src.routers.curation._common import router
from src.schemas.curation import library_prints as wire
from src.schemas.curation.library_organise import LibraryResponse, PhotoTile, sample


# the plan-test frame imports its seed helpers by bare name, as every tests/db file does
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

WIRE_MODELS = wire.WIRE_MODELS
MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
SECRET_WORDS = re.compile(r'secret|token|password|ciphertext|credential|key_id', re.IGNORECASE)
STEP_1 = {
    'PrintRange',
    'PrintSource',
    'PageSize',
    'PrintSize',
    'PrintProfile',
    'PrintKindInfo',
    'PrintProfiles',
    'TemplateSlot',
    'TemplateText',
    'PrintTemplate',
    'PrintTemplates',
    'BookOptions',
    'CalendarOptions',
    'PrintsOptions',
    'CollageOptions',
    'ContactSheetOptions',
    'PrintCreate',
    'PrintStarted',
}
STEP_2 = {
    'PrintSlot',
    'PrintText',
    'PrintShape',
    'PrintPage',
    'PrintWarning',
    'PrintOutput',
    'PrintDocument',
    'PrintCard',
    'Prints',
    'SlotEdit',
    'TextEdit',
    'PageEdit',
    'PrintEdit',
    'PrintRelayout',
}
STEP_3 = {'PrintCandidate', 'PrintCandidates', 'PrintOutputStarted'}
EXPECTED = STEP_1 | STEP_2 | STEP_3


def _examples(model: type[BaseModel]) -> list[dict[str, Any]]:
    extra = model.model_config.get('json_schema_extra')
    assert isinstance(extra, dict), model.__name__
    return extra['examples']  # type: ignore[return-value]


def _wire_names(model: type[BaseModel]) -> set[str]:
    return {f.alias or n for n, f in model.model_fields.items()}


@MODELS
def test_every_model_has_examples_that_validate(model: type[BaseModel]) -> None:
    for body in _examples(model):
        model.model_validate(body)


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**sample(model), 'not_a_field': 1})


def test_an_answer_example_names_every_field() -> None:
    for model in WIRE_MODELS:
        if issubclass(model, LibraryResponse):
            assert set(sample(model)) == _wire_names(model), model.__name__


def test_the_models_are_exactly_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert all(m.__module__ == wire.__name__ for m in WIRE_MODELS)


def test_no_name_is_shared_with_another_library_module() -> None:
    others: set[str] = set()
    for name in export.LIBRARY_MODEL_MODULES:
        if name == wire.__name__:
            continue
        module = __import__(name, fromlist=['WIRE_MODELS'])
        others |= {m.__name__ for m in module.WIRE_MODELS}
    assert not others & EXPECTED


def test_no_field_holds_an_integer_key_or_a_secret() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__
        if issubclass(model, LibraryResponse):
            assert not [n for n in model.model_fields if SECRET_WORDS.search(n)], model.__name__


# --- the source ----------------------------------------------------------------------


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'memory_id': 'm', 'album_id': 'a'},
        {'album_id': 'a', 'range': {'start': '2019-06-01', 'end': '2019-06-02'}},
        {'selection': {'image_ids': ['i']}, 'memory_id': 'm'},
    ],
)
def test_a_source_with_two_forms_or_none_is_refused(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match='exactly one'):
        wire.PrintSource.model_validate(body)


@pytest.mark.parametrize(
    'body',
    [
        {'memory_id': 'm'},
        {'album_id': 'a'},
        {'range': {'start': '2019-06-01', 'end': '2019-06-01'}},
        {'selection': {'image_ids': ['i']}},
    ],
)
def test_each_one_form_of_a_source_is_accepted(body: dict[str, Any]) -> None:
    source = wire.PrintSource.model_validate(body)
    assert source.model_dump(mode='json', exclude_unset=True) == body


def test_a_range_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ValidationError, match='before'):
        wire.PrintRange.model_validate({'start': '2019-06-02', 'end': '2019-06-01'})


@pytest.mark.parametrize('day', ['2019-02-31', '2019-6-1', 'June 1'])
def test_a_range_day_that_is_not_an_iso_date_is_refused(day: str) -> None:
    with pytest.raises(ValidationError):
        wire.PrintRange.model_validate({'start': day, 'end': '2019-12-31'})


# --- the options and the create request -------------------------------------------------


@pytest.mark.parametrize('month', [0, 13, -1])
def test_a_start_month_outside_one_to_twelve_is_refused(month: int) -> None:
    body = {**sample(wire.CalendarOptions), 'start_month': month}
    with pytest.raises(ValidationError):
        wire.CalendarOptions.model_validate(body)


@pytest.mark.parametrize('columns', [2, 9])
def test_contact_sheet_columns_outside_three_to_eight_are_refused(columns: int) -> None:
    body = {**sample(wire.ContactSheetOptions), 'columns': columns}
    with pytest.raises(ValidationError):
        wire.ContactSheetOptions.model_validate(body)


@pytest.mark.parametrize('columns', [3, 8])
def test_contact_sheet_columns_three_and_eight_are_accepted(columns: int) -> None:
    body = {**sample(wire.ContactSheetOptions), 'columns': columns}
    assert wire.ContactSheetOptions.model_validate(body).columns == columns


def test_a_calendar_create_with_book_options_is_refused() -> None:
    calendar = _examples(wire.PrintCreate)[1]
    with pytest.raises(ValidationError, match='options of kind'):
        wire.PrintCreate.model_validate({**calendar, 'options': {'kind': 'book', 'captions': True}})


def test_a_create_picks_the_options_model_by_its_kind() -> None:
    book, calendar = (wire.PrintCreate.model_validate(b) for b in _examples(wire.PrintCreate))
    assert isinstance(book.options, wire.BookOptions)
    assert isinstance(calendar.options, wire.CalendarOptions)
    assert calendar.options.birthdays is True


def test_options_with_no_kind_or_an_unknown_kind_are_refused() -> None:
    book = _examples(wire.PrintCreate)[0]
    for options in ({'captions': True}, {'kind': 'poster'}):
        with pytest.raises(ValidationError):
            wire.PrintCreate.model_validate({**book, 'options': options})


def test_the_book_example_is_summer_in_lisbon_on_the_prodigi_profile() -> None:
    book = _examples(wire.PrintCreate)[0]
    assert (book['title'], book['profile_id'], book['page_size_id']) == (
        'Summer in Lisbon',
        'prodigi_book',
        'prodigi_210x210',
    )


# --- the document and its edits ---------------------------------------------------------


def _document() -> dict[str, Any]:
    return json.loads(json.dumps(sample(wire.PrintDocument)))


def test_the_document_example_is_a_cover_a_title_two_photo_pages_and_a_chapter() -> None:
    pages = wire.PrintDocument.model_validate(wire.DOCUMENT_EXAMPLE).pages
    assert [p.role for p in pages] == ['cover', 'title', 'photos', 'photos', 'chapter']
    slots = [s for p in pages for s in p.slots]
    assert [s.ppi_level for s in slots].count('soft') == 1
    assert {s.ppi_level for s in slots} <= {'ok', 'soft'}


def test_the_document_example_keeps_every_box_inside_the_trim_or_the_bleed() -> None:
    for page in wire.PrintDocument.model_validate(wire.DOCUMENT_EXAMPLE).pages:
        width, height = page.trim_mm
        for box in (*(s.box_mm for s in page.slots), *(t.box_mm for t in page.texts)):
            assert -page.bleed_mm <= box[0] < box[2] <= width + page.bleed_mm
            assert -page.bleed_mm <= box[1] < box[3] <= height + page.bleed_mm


@pytest.mark.parametrize('colour', ['#fff', '#ffffff80', 'ffffff', '#GGGGGG', 'white', '#FFFFFF'])
def test_a_colour_that_is_not_lower_case_rrggbb_is_refused(colour: str) -> None:
    for model, field in (
        (wire.PrintText, 'colour'),
        (wire.PrintShape, 'fill'),
        (wire.PrintShape, 'stroke'),
    ):
        with pytest.raises(ValidationError):
            model.model_validate({**sample(model), field: colour})


@pytest.mark.parametrize(
    'crop', [[-0.1, 0.0, 1.0, 1.0], [0.0, 0.0, 1.2, 1.0], [0.5, 0.0, 0.5, 1.0], [0.0, 0.0, 1.0]]
)
def test_a_slot_crop_outside_zero_to_one_is_refused(crop: list[float]) -> None:
    with pytest.raises(ValidationError):
        wire.PrintSlot.model_validate({**sample(wire.PrintSlot), 'crop': crop})
    with pytest.raises(ValidationError):
        wire.SlotEdit.model_validate({'slot_id': 's1', 'crop': crop})


def test_a_box_with_its_corners_reversed_is_refused() -> None:
    with pytest.raises(ValidationError):
        wire.PrintSlot.model_validate({**sample(wire.PrintSlot), 'box_mm': [10.0, 10.0, 5.0, 20.0]})


def test_a_slot_in_the_bleed_may_start_below_zero() -> None:
    slot = wire.PrintSlot.model_validate(
        {**sample(wire.PrintSlot), 'box_mm': [-3.0, -3.0, 213.0, 100.0]}
    )
    assert list(slot.box_mm) == [-3.0, -3.0, 213.0, 100.0]


def test_a_stale_slot_has_no_photo_and_no_resolution() -> None:
    stale = {
        **sample(wire.PrintSlot),
        'image_id': None,
        'thumb_url': None,
        'ppi': None,
        'ppi_level': None,
        'ppi_words': None,
        'stale': True,
    }
    assert wire.PrintSlot.model_validate(stale).stale is True


def test_the_resolution_level_is_one_of_three() -> None:
    assert set(get_args(wire.PpiLevel)) == {'ok', 'soft', 'low'}
    with pytest.raises(ValidationError):
        wire.PrintSlot.model_validate({**sample(wire.PrintSlot), 'ppi_level': 'great'})


def _edit(pages: int) -> dict[str, Any]:
    return {
        **sample(wire.PrintEdit),
        'pages': [{'page_id': f'p{i}', 'remove': True} for i in range(pages)],
    }


def test_an_edit_of_a_thousand_pages_is_accepted_and_one_more_is_refused() -> None:
    wire.PrintEdit.model_validate(_edit(1_000))
    with pytest.raises(ValidationError):
        wire.PrintEdit.model_validate(_edit(1_001))


def test_an_edit_needs_its_revision() -> None:
    body = {k: v for k, v in sample(wire.PrintEdit).items() if k != 'expected_revision'}
    with pytest.raises(ValidationError):
        wire.PrintEdit.model_validate(body)


def test_an_edit_that_changes_nothing_in_a_slot_is_refused() -> None:
    with pytest.raises(ValidationError, match='changes something'):
        wire.SlotEdit.model_validate({'slot_id': 's1'})
    with pytest.raises(ValidationError, match='stands alone'):
        wire.SlotEdit.model_validate({'slot_id': 's1', 'reset': True, 'locked': True})
    assert wire.SlotEdit.model_validate({'slot_id': 's1', 'reset': True}).reset is True


def test_a_new_page_names_a_template_and_a_removed_page_nothing_else() -> None:
    wire.PageEdit.model_validate(
        {'page_id': None, 'template_id': 'book_3_row', 'after_page_id': 'p2'}
    )
    for bad in (
        {'page_id': None},
        {'page_id': None, 'template_id': 't', 'remove': True},
        {'page_id': 'p1', 'remove': True, 'template_id': 't'},
    ):
        with pytest.raises(ValidationError):
            wire.PageEdit.model_validate(bad)


def test_a_relayout_keeps_edited_work_unless_told_not_to() -> None:
    assert wire.PrintRelayout.model_validate({}).keep_edited is True


def test_the_list_is_at_most_fifty_cards() -> None:
    body = sample(wire.Prints)
    wire.Prints.model_validate({**body, 'prints': [sample(wire.PrintCard)] * 50})
    with pytest.raises(ValidationError):
        wire.Prints.model_validate({**body, 'prints': [sample(wire.PrintCard)] * 51})


# --- the candidates, the output, the skeletons other lanes append to --------------------


def test_a_candidate_is_a_photo_tile_with_its_resolution_in_the_slot() -> None:
    assert issubclass(wire.PrintCandidate, PhotoTile)
    candidate = wire.PrintCandidate.model_validate(sample(wire.PrintCandidate))
    assert (candidate.ppi_level, candidate.ppi_words) == ('ok', RESOLUTION_WORDS['ok'])


def test_a_page_of_candidates_is_at_most_fifty() -> None:
    body = sample(wire.PrintCandidates)
    wire.PrintCandidates.model_validate({**body, 'candidates': [sample(wire.PrintCandidate)] * 50})
    with pytest.raises(ValidationError):
        wire.PrintCandidates.model_validate(
            {**body, 'candidates': [sample(wire.PrintCandidate)] * 51}
        )


@pytest.mark.parametrize('status', ['queued', 'running', 'done', 'failed'])
def test_an_output_has_one_of_the_four_states(status: str) -> None:
    assert wire.PrintOutput.model_validate({**sample(wire.PrintOutput), 'status': status})


def test_an_output_in_another_state_or_medium_is_refused() -> None:
    for patch in (
        {'status': 'swept'},
        {'media': 'epub'},
        {'progress': 1.5},
        {'layout_revision': -1},
    ):
        with pytest.raises(ValidationError):
            wire.PrintOutput.model_validate({**sample(wire.PrintOutput), **patch})


def test_the_three_resolution_levels_have_their_sentences() -> None:
    assert set(RESOLUTION_WORDS) == set(get_args(wire.PpiLevel))
    assert 'may look soft at this size' in RESOLUTION_WORDS['soft'].lower()
    assert RESOLUTION_WORDS['low'].startswith('Too small to print sharp here')
    assert all(s.endswith('.') for s in RESOLUTION_WORDS.values())


def test_the_example_slot_words_are_the_served_words() -> None:
    document = wire.PrintDocument.model_validate(wire.DOCUMENT_EXAMPLE)
    for slot in (s for p in document.pages for s in p.slots):
        assert slot.ppi_words == RESOLUTION_WORDS[slot.ppi_level or '']


def test_an_output_may_read_stale_and_says_which_revision_it_was_made_from() -> None:
    stale = wire.PrintOutput.model_validate({**sample(wire.PrintOutput), 'status': 'stale'})
    assert stale.layout_revision == sample(wire.PrintOutput)['layout_revision']


def test_the_router_module_exists_with_its_tag_and_every_print_route_is_tagged() -> None:
    assert prints_router.TAG == 'Library prints'
    found = [r for r in router.routes if '/prints' in getattr(r, 'path', '')]
    assert {r.path for r in found} >= {  # type: ignore[attr-defined]
        '/library/prints/{print_id}/export',
        '/library/prints/{print_id}/output',
        '/library/prints/{print_id}/output/file',
    }
    assert all(prints_router.TAG in r.tags for r in found)  # type: ignore[attr-defined]


def test_the_plan_test_frame_is_marked_for_the_database_suite() -> None:
    from tests.db import test_prints_plans

    assert test_prints_plans.pytestmark.name == 'db'


# --- the export ------------------------------------------------------------------------


def test_the_library_document_holds_every_model() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert set(schemas) >= EXPECTED


def test_the_export_lists_the_module() -> None:
    assert wire.__name__ in export.LIBRARY_MODEL_MODULES


def test_the_typescript_has_every_model_and_the_options_union() -> None:
    text = export.render_library_wire_ts()
    for name in EXPECTED:
        assert f'export interface {name} {{' in text, name
    assert (
        '  options: BookOptions | CalendarOptions | PrintsOptions | CollageOptions'
        ' | ContactSheetOptions;'
    ) in text


def test_the_typescript_export_reads_a_discriminated_union_as_a_union() -> None:
    # Pydantic writes `Field(discriminator=...)` as `oneOf` plus a `discriminator` mapping
    # (https://pydantic.dev/docs/validation/latest/concepts/unions/).
    schema = {
        'oneOf': [{'$ref': '#/$defs/A'}, {'$ref': '#/$defs/B'}],
        'discriminator': {'propertyName': 'kind'},
    }
    refs: set[str] = set()
    assert export.ts_type(schema, refs) == 'A | B'
    assert refs == {'A', 'B'}
