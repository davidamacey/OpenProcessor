"""The privacy wire: examples, the mode rules, the six actions, the write's bounds."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import privacy as wire
from src.schemas.curation.library_organise import LibraryResponse, sample
from src.schemas.curation.library_plate_text import MODES_OFFERED, PlateTextMode
from src.schemas.curation.privacy import (
    MAX_RETENTION_DAYS,
    WIRE_MODELS,
    PrivacySettings,
    PrivacyUpdate,
)


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
SHOW = {'in_app': 'show', 'shares': 'show', 'exports': 'show'}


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


def test_the_settings_examples_show_raw_and_off() -> None:
    extra: Any = PrivacySettings.model_config['json_schema_extra']
    shown = [PrivacySettings.model_validate(e) for e in extra['examples']]
    assert {p.effective_mode for p in shown} == {'raw', 'off'}


def test_the_settings_offer_off_and_raw_only() -> None:
    assert MODES_OFFERED == ('off', 'raw')
    assert set(PlateTextMode.__args__) == set(MODES_OFFERED)  # type: ignore[attr-defined]
    keyed = {**_example(PrivacySettings), 'plate_mode': 'keyed'}
    with pytest.raises(ValidationError):
        PrivacySettings.model_validate(keyed)


@pytest.mark.parametrize(
    ('mode', 'ceiling', 'effective', 'ok'),
    [
        ('raw', 'raw', 'raw', True),
        ('raw', 'off', 'off', True),
        ('off', 'raw', 'off', True),
        ('raw', 'off', 'raw', False),
        ('off', 'raw', 'raw', False),
        ('raw', 'raw', 'off', False),
    ],
)
def test_the_effective_mode_is_the_lower_of_the_two(
    mode: str, ceiling: str, effective: str, ok: bool
) -> None:
    body = {
        **_example(PrivacySettings),
        'plate_mode': mode,
        'ceiling': ceiling,
        'effective_mode': effective,
    }
    if ok:
        PrivacySettings.model_validate(body)
    else:
        with pytest.raises(ValidationError, match='lower of plate_mode and ceiling'):
            PrivacySettings.model_validate(body)


def test_every_action_is_show_blur_or_hide_on_every_surface() -> None:
    for action in ('show', 'blur', 'hide'):
        update = {**_example(PrivacyUpdate), 'faces': dict.fromkeys(SHOW, action)}
        assert PrivacyUpdate.model_validate(update).faces.in_app == action
    for bad in ('cover', 'Show', '', None, True):
        with pytest.raises(ValidationError):
            PrivacyUpdate.model_validate(
                {**_example(PrivacyUpdate), 'plates': {**SHOW, 'exports': bad}}
            )


def test_a_write_names_all_six_actions_the_mode_and_the_revision() -> None:
    whole = _example(PrivacyUpdate)
    PrivacyUpdate.model_validate(whole)
    for left_out in ('plate_mode', 'faces', 'plates', 'expected_revision'):
        with pytest.raises(ValidationError):
            PrivacyUpdate.model_validate({k: v for k, v in whole.items() if k != left_out})
    for surface in SHOW:
        thin = {**whole, 'faces': {k: v for k, v in SHOW.items() if k != surface}}
        with pytest.raises(ValidationError):
            PrivacyUpdate.model_validate(thin)


def test_a_write_bounds_the_retention_and_the_revision() -> None:
    whole = _example(PrivacyUpdate)
    for bad in (
        {'expected_revision': -1},
        {'raw_retention_days': 0},
        {'raw_retention_days': MAX_RETENTION_DAYS + 1},
        {'plate_mode': 'keyed'},
    ):
        with pytest.raises(ValidationError):
            PrivacyUpdate.model_validate({**whole, **bad})
    PrivacyUpdate.model_validate({**whole, 'raw_retention_days': None})


def test_the_library_document_holds_every_model_of_this_file() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert {'plate_mode', 'faces', 'plates', 'expected_revision'} <= set(
        schemas['PrivacyUpdate']['required']
    )
    assert {'faces_enabled', 'outbound_covers'} <= set(schemas['PrivacySettings']['required'])
    assert wire.__name__ in export.LIBRARY_MODEL_MODULES
