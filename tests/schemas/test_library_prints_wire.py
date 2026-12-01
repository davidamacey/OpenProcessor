"""Wire models of chapter 12 (prints and books): examples, refusals, the interface rules
(chapter 12 INTERFACE sections 5, 6, 11 and 12), the export."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_prints as wire
from src.schemas.curation.library_organise import LibraryResponse, sample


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
EXPECTED = STEP_1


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
    wire.PrintSource.model_validate(body)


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
