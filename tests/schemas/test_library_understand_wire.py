"""Chapter 10 wire models (the understood sentence, the question, the look-up) and the two settings
fields: examples, refusals, the interface rules (chapter 10 INTERFACE sections 3, 4, 5, 11, 12), the
export (offline)."""

from __future__ import annotations

import json
from typing import Any, cast, get_args

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_understand as wire
from src.schemas.curation.library_create import (
    LibrarySettings,
    LibrarySettingsPatch,
    QuestionsSetting,
)
from src.schemas.curation.library_organise import LibraryFilter, LibraryResponse, sample
from src.schemas.curation.library_understand import (
    WIRE_MODELS,
    AskAnswer,
    AskRequest,
    ChipAlternative,
    LookUpAnswer,
    QueryChip,
    UnderstandQuery,
    Understood,
)
from src.services.library import settings


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'ChipAlternative',
    'QueryChip',
    'UnderstandQuery',
    'Understood',
    'AskRequest',
    'AskAnswer',
    'LookUpAnswer',
}


def _examples(model: type[BaseModel]) -> list[dict[str, Any]]:
    extra = model.model_config['json_schema_extra']
    assert isinstance(extra, dict)
    return cast('list[dict[str, Any]]', extra['examples'])


def _terms(chip: QueryChip) -> dict[str, Any]:
    return chip.filter.model_dump(exclude_none=True, exclude_defaults=True)


def test_the_models_are_exactly_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert all(m.__module__ == wire.__name__ for m in WIRE_MODELS)


@MODELS
def test_every_example_validates(model: type[BaseModel]) -> None:
    for body in _examples(model):
        model.model_validate(body)


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**sample(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    for body in _examples(model):
        assert set(body) == {f.alias or n for n, f in model.model_fields.items()}


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_the_literals_are_the_interface_words() -> None:
    assert get_args(wire.ChipKind) == (
        'person', 'place', 'date', 'camera', 'album', 'keyword', 'class', 'meaning', 'rule', 'pet',
        'favourite', 'text', 'media', 'colour',
    )  # fmt: skip
    assert get_args(wire.ChipSource) == ('parser', 'model')
    assert get_args(wire.AskState) == ('off', 'running', 'done', 'failed')
    assert get_args(wire.LookUpState) == ('running', 'done', 'failed', 'unavailable')
    assert get_args(QuestionsSetting) == ('off', 'local', 'hosted_text_only')


# --- the understood sentence ----------------------------------------------------------------


def test_the_first_understood_example_is_pizza_in_italy_2019() -> None:
    first = Understood.model_validate(_examples(Understood)[0])
    assert first.sentence == 'pizza in Italy 2019'
    assert [(c.chip_id, c.applied) for c in first.chips] == [
        ('keyword:pizza', False),
        ('place:country:IT', True),
        ('date:2019-01-01..2019-12-31', True),
    ]
    # the keyword is offered: its word stays in the search words, its term out of the filter
    assert first.words is None
    assert first.query == 'pizza'
    assert first.filter.keyword is None
    assert first.filter.place == ['country:IT']
    assert (first.filter.taken_from, first.filter.taken_to) == ('2019-01-01', '2019-12-31')
    assert first.unsure is False
    assert first.note is None


def test_the_second_understood_example_is_one_offered_rule_chip_for_cats_or_dogs() -> None:
    second = Understood.model_validate(_examples(Understood)[1])
    assert second.sentence == 'cats or dogs'
    assert [(c.kind, c.applied) for c in second.chips] == [('rule', False)]
    assert second.chips[0].filter.rule is not None
    assert second.filter == LibraryFilter()
    assert second.query == 'cats or dogs'
    assert second.chips[0].chip_id.startswith('rule:')
    assert len(second.chips[0].chip_id) == len('rule:') + 12


def test_a_meaning_chip_is_never_applied() -> None:
    body = next(b for b in _examples(QueryChip) if b['kind'] == 'meaning')
    assert QueryChip.model_validate(body).applied is False
    with pytest.raises(ValidationError, match='no terms to apply'):
        QueryChip.model_validate({**body, 'applied': True})


def test_a_chip_names_whether_it_is_applied() -> None:
    body = _examples(QueryChip)[0]
    assert QueryChip.model_validate(body).applied is True
    without = {k: v for k, v in body.items() if k != 'applied'}
    with pytest.raises(ValidationError, match='applied'):
        QueryChip.model_validate(without)


def test_a_meaning_chip_has_an_empty_filter_in_its_example() -> None:
    meaning = [b for b in _examples(QueryChip) if b['kind'] == 'meaning']
    assert meaning
    for body in meaning:
        assert _terms(QueryChip.model_validate(body)) == {}


def test_a_rule_chip_filter_has_only_rule_set_in_its_example() -> None:
    rules = [b for b in _examples(QueryChip) if b['kind'] == 'rule']
    assert rules
    for body in rules:
        assert set(_terms(QueryChip.model_validate(body))) == {'rule'}


def test_a_meaning_chip_with_a_filter_term_is_refused() -> None:
    body = {**next(b for b in _examples(QueryChip) if b['kind'] == 'meaning')}
    with pytest.raises(ValidationError, match='meaning'):
        QueryChip.model_validate({**body, 'filter': {'place': ['country:IT']}})


def test_a_rule_chip_filter_with_another_term_or_no_rule_is_refused() -> None:
    body = {**next(b for b in _examples(QueryChip) if b['kind'] == 'rule')}
    rule = body['filter']['rule']
    with pytest.raises(ValidationError, match='rule'):
        QueryChip.model_validate({**body, 'filter': {'rule': rule, 'favourite': True}})
    with pytest.raises(ValidationError, match='rule'):
        QueryChip.model_validate({**body, 'filter': {}})


@pytest.mark.parametrize('source', ['parser', 'model'])
def test_a_chip_source_is_parser_or_model(source: str) -> None:
    body = {**_examples(QueryChip)[0], 'source': source}
    assert QueryChip.model_validate(body).source == source


@pytest.mark.parametrize('source', ['user', 'rule', '', None])
def test_any_other_chip_source_is_refused(source: object) -> None:
    with pytest.raises(ValidationError):
        QueryChip.model_validate({**_examples(QueryChip)[0], 'source': source})


def test_a_chip_kind_outside_the_interface_is_refused() -> None:
    with pytest.raises(ValidationError):
        QueryChip.model_validate({**_examples(QueryChip)[0], 'kind': 'banana'})


def test_a_chip_answer_without_alternatives_validates_with_an_empty_list() -> None:
    body = {k: v for k, v in _examples(QueryChip)[0].items() if k != 'alternatives'}
    assert QueryChip.model_validate(body).alternatives == []


def test_a_chip_alternative_is_an_id_and_a_label() -> None:
    assert set(ChipAlternative.model_fields) == {'chip_id', 'label'}


# --- the request of the understand route ----------------------------------------------------


def test_the_sentence_is_one_to_500_characters() -> None:
    assert UnderstandQuery.model_validate({'q': 'x' * 500}).q == 'x' * 500
    for bad in ('', 'x' * 501):
        with pytest.raises(ValidationError):
            UnderstandQuery.model_validate({'q': bad})


def test_the_sentence_limit_is_the_one_of_the_search() -> None:
    assert LibraryFilter.model_fields  # the search's own limit lives on SearchTerms.q
    from src.schemas.curation.library_organise import SearchTerms

    meta = SearchTerms.model_fields['q'].metadata
    assert [m.max_length for m in meta if hasattr(m, 'max_length')] == [500]


@pytest.mark.parametrize('field', ['drop', 'pick', 'apply'])
def test_at_most_20_chip_ids_are_dropped_picked_or_applied(field: str) -> None:
    assert UnderstandQuery.model_validate({'q': 'a', field: ['x'] * 20}).model_dump()[field]
    with pytest.raises(ValidationError):
        UnderstandQuery.model_validate({'q': 'a', field: ['x'] * 21})


def test_drop_pick_and_apply_default_to_empty_lists() -> None:
    query = UnderstandQuery.model_validate({'q': 'beach'})
    assert (query.drop, query.pick, query.apply) == ([], [], [])


# --- the question and the look-up -----------------------------------------------------------


def test_a_question_is_one_to_300_characters() -> None:
    assert AskRequest.model_validate({'question': 'x' * 300}).question == 'x' * 300
    for bad in ('', 'x' * 301):
        with pytest.raises(ValidationError):
            AskRequest.model_validate({'question': bad})


def test_an_ask_answer_without_a_parse_validates_in_every_state() -> None:
    for state in ('off', 'running', 'failed'):
        answer = AskAnswer.model_validate(
            {**_examples(AskAnswer)[0], 'state': state, 'understood': None}
        )
        assert answer.understood is None


def test_an_ask_answer_state_outside_the_interface_is_refused() -> None:
    with pytest.raises(ValidationError):
        AskAnswer.model_validate({**_examples(AskAnswer)[0], 'state': 'queued'})


def test_a_look_up_answer_is_at_most_400_characters_or_null() -> None:
    body = _examples(LookUpAnswer)[0]
    assert LookUpAnswer.model_validate({**body, 'answer': 'x' * 400}).answer == 'x' * 400
    assert LookUpAnswer.model_validate({**body, 'answer': None}).answer is None
    with pytest.raises(ValidationError):
        LookUpAnswer.model_validate({**body, 'answer': 'x' * 401})


def test_a_look_up_state_outside_the_interface_is_refused() -> None:
    with pytest.raises(ValidationError):
        LookUpAnswer.model_validate({**_examples(LookUpAnswer)[0], 'state': 'queued'})


# --- the settings fields --------------------------------------------------------------------


def test_the_settings_answer_serves_questions_off_and_no_look_up() -> None:
    row = sample(LibrarySettings)
    assert row['questions'] == 'off'
    assert row['lookup_available'] is False
    served = LibrarySettings.model_validate(row)
    assert (served.questions, served.lookup_available) == ('off', False)


def test_a_settings_answer_of_chapter_9_still_validates_with_the_new_fields_at_their_defaults() -> (
    None
):
    old = {
        k: v
        for k, v in sample(LibrarySettings).items()
        if k not in ('questions', 'lookup_available')
    }
    served = LibrarySettings.model_validate(old)
    assert (served.questions, served.lookup_available) == ('off', False)


def test_a_library_never_set_reads_questions_off() -> None:
    assert settings.values_of({}).questions == 'off'
    assert LibrarySettings.model_fields['questions'].default == settings.values_of({}).questions


@pytest.mark.parametrize('value', ['off', 'local', 'hosted_text_only'])
def test_the_questions_patch_takes_the_three_choices(value: str) -> None:
    body = {'questions': value, 'expected_revision': 1}
    assert LibrarySettingsPatch.model_validate(body).questions == value
    assert settings.patched({}, LibrarySettingsPatch.model_validate(body))['questions'] == value


@pytest.mark.parametrize('value', ['hosted', 'on', 'text', ''])
def test_an_unknown_questions_value_is_refused(value: str) -> None:
    with pytest.raises(ValidationError):
        LibrarySettingsPatch.model_validate({'questions': value, 'expected_revision': 1})


def test_the_look_up_flag_is_read_only() -> None:
    assert 'lookup_available' not in LibrarySettingsPatch.model_fields
    with pytest.raises(ValidationError, match='extra_forbidden'):
        LibrarySettingsPatch.model_validate({'lookup_available': True, 'expected_revision': 1})


def test_a_stored_questions_value_is_read_back() -> None:
    assert settings.values_of({'questions': 'local'}).questions == 'local'


# --- the export -----------------------------------------------------------------------------


def test_the_exporter_lists_the_module_once() -> None:
    assert export.LIBRARY_MODEL_MODULES.count(wire.__name__) == 1


def test_the_library_document_holds_every_model() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert set(schemas) >= EXPECTED


def test_the_typescript_has_the_three_answers_and_every_model() -> None:
    text = export.render_library_wire_ts()
    for name in ('Understood', 'AskAnswer', 'LookUpAnswer', *EXPECTED):
        assert f'export interface {name} {{' in text, name
