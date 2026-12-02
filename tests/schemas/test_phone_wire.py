"""Chapter 16 wire models of the phone app: examples, the feed's tagged union, bounds, refusals, words."""

from __future__ import annotations

import json
from typing import Any, get_args

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from scripts.codegen import export_api_contracts as export
from src.domain import phone_words
from src.schemas.curation import library_tidy, phone as wire
from src.schemas.curation.config_common import ErrorCode
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, PhotoTile, sample
from src.schemas.curation.phone import WIRE_MODELS


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'SyncStreamRequest',
    'PhotoRow',
    'AlbumRow',
    'AlbumMemberRow',
    'PhotoGone',
    'AlbumGone',
    'AlbumMemberGone',
    'ResetData',
    'CompleteData',
    'PhotoLine',
    'PhotoDeleteLine',
    'AlbumLine',
    'AlbumDeleteLine',
    'AlbumMemberLine',
    'AlbumMemberDeleteLine',
    'ResetLine',
    'CompleteLine',
    'SyncAckRequest',
    'SyncResetRequest',
    'PhoneConfig',
    'PhoneConnect',
    'DeviceConnectRequest',
    'DeviceConnectAnswer',
    'DeviceTokenRequest',
    'DeviceReport',
    'PhoneDevice',
    'PhoneDevices',
    'CheckItem',
    'BackupCheckRequest',
    'CheckResult',
    'BackupCheckAnswer',
    'VerifyItem',
    'VerifyRequest',
    'VerifyOutcome',
    'VerifyAnswer',
}
LINE_TYPES = {
    wire.PhotoLine: 'photo.v1',
    wire.PhotoDeleteLine: 'photo.delete.v1',
    wire.AlbumLine: 'album.v1',
    wire.AlbumDeleteLine: 'album.delete.v1',
    wire.AlbumMemberLine: 'album_member.v1',
    wire.AlbumMemberDeleteLine: 'album_member.delete.v1',
    wire.ResetLine: 'sync.reset.v1',
    wire.CompleteLine: 'sync.complete.v1',
}
LINES = TypeAdapter(wire.SyncLine)


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


@MODELS
def test_every_model_has_an_example_that_validates(model: type[BaseModel]) -> None:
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


def test_the_hand_off_to_the_front_is_internal_and_validates() -> None:
    for model in (wire.AdoptRequest, wire.AdoptAnswer):
        assert model not in WIRE_MODELS
        example = _example(model)
        assert model.model_validate(example)
        with pytest.raises(ValidationError, match='extra_forbidden'):
            model.model_validate({**example, 'not_a_field': 1})


def test_the_devices_page_is_a_counted_page() -> None:
    assert issubclass(wire.PhoneDevices, CountedPage)


# --- the tagged union ---------------------------------------------------------------------


@pytest.mark.parametrize(('model', 'tag'), list(LINE_TYPES.items()), ids=lambda v: str(v))
def test_a_line_round_trips_through_json_to_its_own_model(model: type[BaseModel], tag: str) -> None:
    text = json.dumps(_example(model))
    line = LINES.validate_json(text)
    assert type(line) is model
    assert json.loads(LINES.dump_json(line, exclude_unset=True)) == _example(model)
    assert json.loads(text)['type'] == tag


def test_every_line_model_is_in_the_union_once() -> None:
    members = set(get_args(get_args(wire.SyncLine)[0]))
    assert members == set(LINE_TYPES)


def test_an_unknown_line_type_is_refused() -> None:
    with pytest.raises(ValidationError, match='union_tag_invalid'):
        LINES.validate_python({**_example(wire.PhotoLine), 'type': 'photo.v2'})


def test_a_line_whose_data_is_another_types_is_refused() -> None:
    with pytest.raises(ValidationError):
        LINES.validate_python({**_example(wire.PhotoLine), 'data': _example(wire.AlbumRow)})


def test_a_reset_line_carries_no_ack() -> None:
    assert 'ack' not in wire.ResetLine.model_fields
    with pytest.raises(ValidationError, match='extra_forbidden'):
        LINES.validate_python({**_example(wire.ResetLine), 'ack': 'photo.v1:1:0:0'})


@pytest.mark.parametrize(
    'ack',
    [
        'photo.v1',
        'photo.v1:1:2',
        'photo:1:2:3',
        'Photo.v1:1:2:3',
        'photo.v1:a:2:3',
        'photo.v1:1:2:-3',
        'photo.v1:1:2:3\n',
        ' photo.v1:1:2:3',
        '',
    ],
)
def test_a_wrong_ack_text_is_refused(ack: str) -> None:
    with pytest.raises(ValidationError):
        wire.PhotoLine.model_validate({**_example(wire.PhotoLine), 'ack': ack})
    with pytest.raises(ValidationError):
        wire.SyncAckRequest.model_validate({**_example(wire.SyncAckRequest), 'acks': [ack]})


@pytest.mark.parametrize('ack', ['photo.v1:0:0:0', 'album_member.v1:7330300:44:1882'])
def test_a_well_formed_ack_text_is_accepted(ack: str) -> None:
    assert wire.SyncAckRequest.model_validate({**_example(wire.SyncAckRequest), 'acks': [ack]})


# --- bounds and refusals ------------------------------------------------------------------


@pytest.mark.parametrize(
    ('model', 'field', 'limit'),
    [
        (wire.BackupCheckRequest, 'items', 1_000),
        (wire.VerifyRequest, 'items', 500),
    ],
    ids=lambda v: getattr(v, '__name__', str(v)),
)
def test_a_batch_is_bounded(model: type[BaseModel], field: str, limit: int) -> None:
    base = _example(model)
    one = base[field][0]
    model.model_validate({**base, field: [one] * limit})
    for bad in ([], [one] * (limit + 1)):
        with pytest.raises(ValidationError):
            model.model_validate({**base, field: bad})


def test_the_kinds_list_holds_one_to_eight() -> None:
    base = _example(wire.SyncStreamRequest)
    kinds = ['photo.v1'] * 8
    assert wire.SyncStreamRequest.model_validate({**base, 'kinds': kinds})
    for bad in ([], [*kinds, 'photo.v1']):
        with pytest.raises(ValidationError):
            wire.SyncStreamRequest.model_validate({**base, 'kinds': bad})
        with pytest.raises(ValidationError):
            wire.SyncResetRequest.model_validate({'device_id': base['device_id'], 'kinds': bad})


def test_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValidationError):
        wire.SyncStreamRequest.model_validate(
            {**_example(wire.SyncStreamRequest), 'kinds': ['photo.v2']}
        )


def test_a_device_id_is_a_uuid() -> None:
    for bad in ('', 'not-a-uuid', '12'):
        with pytest.raises(ValidationError):
            wire.SyncStreamRequest.model_validate(
                {**_example(wire.SyncStreamRequest), 'device_id': bad}
            )


def test_a_key_field_is_refused_on_a_request() -> None:
    for model in (wire.BackupCheckRequest, wire.DeviceReport):
        with pytest.raises(ValidationError, match='extra_forbidden'):
            model.model_validate({**_example(model), 'device_key': 3})


def test_a_verify_item_needs_a_lowercase_sha256_of_64_digits() -> None:
    base = _example(wire.VerifyItem)
    for bad in ('', 'abc', base['sha256'].upper(), base['sha256'] + '0'):
        with pytest.raises(ValidationError):
            wire.VerifyItem.model_validate({**base, 'sha256': bad})


def test_a_device_report_is_bounded() -> None:
    base = _example(wire.DeviceReport)
    for bad in (
        {'name': ''},
        {'name': 'x' * 81},
        {'platform': 'symbian'},
        {'backed_up': -1},
        {'last_error': 'x' * 501},
        {'settings': {f's{i}': True for i in range(33)}},
    ):
        with pytest.raises(ValidationError):
            wire.DeviceReport.model_validate({**base, **bad})
    assert wire.DeviceReport.model_validate({**base, 'last_error': 'x' * 500})


def test_the_connect_challenge_and_verifier_follow_rfc_7636() -> None:
    request = _example(wire.DeviceConnectRequest)
    for bad in ('short', request['challenge'] + 'x', request['challenge'][:-1] + '='):
        with pytest.raises(ValidationError):
            wire.DeviceConnectRequest.model_validate({**request, 'challenge': bad})
    token = _example(wire.DeviceTokenRequest)
    for bad in ('x' * 42, 'x' * 129, 'x' * 42 + ' '):
        with pytest.raises(ValidationError):
            wire.DeviceTokenRequest.model_validate({**token, 'code_verifier': bad})


def test_a_photo_row_mirrors_the_tile_fields_it_shares() -> None:
    shared = {'image_id', 'aspect', 'thumbhash', 'taken_local', 'favourite', 'badges', 'alt'}
    for name in shared:
        assert (
            wire.PhotoRow.model_fields[name].annotation == PhotoTile.model_fields[name].annotation
        ), name
    assert (
        wire.PhotoRow.model_fields['stack_pick'].annotation
        == PhotoTile.model_fields['pick'].annotation
    )
    assert set(get_args(wire.PhotoRow.model_fields['media'].annotation)) == {
        'photo',
        'video',
        'live',
    }


# --- the import source, the words, the refusal codes, the contracts -----------------------


def test_the_import_source_accepts_phone() -> None:
    assert 'phone' in get_args(library_tidy.ImportSource)
    body = {**_example(library_tidy.Imports)}
    body['imports'] = [{**body['imports'][0], 'source_kind': 'phone'}]
    assert library_tidy.Imports.model_validate(body).imports[0].source_kind == 'phone'


def test_every_refusal_code_has_a_sentence_and_is_an_error_code() -> None:
    assert set(phone_words.REFUSAL_CODES) == {
        'device_not_found',
        'sync_type_unknown',
        'photo_withheld',
        'digest_mismatch',
        'upload_too_large',
        'upload_role_invalid',
        'upload_original_unknown',
        'library_not_writable',
        'credential_refused',
        'device_code_invalid',
        'quota_exceeded',
    }
    codes = set(get_args(ErrorCode))
    for code, sentence in phone_words.REFUSAL_WORDS.items():
        assert sentence.strip().endswith('.'), code
        assert code in codes, code


def test_every_device_state_has_words() -> None:
    assert set(phone_words.DEVICE_STATE_WORDS) == set(phone_words.DEVICE_STATES)
    assert set(phone_words.DEVICE_STATES) == set(
        get_args(wire.PhoneDevice.model_fields['state'].annotation)
    )
    assert phone_words.not_seen_words(1) == 'Not seen for 1 day'
    assert phone_words.not_seen_words(9) == 'Not seen for 9 days'


def test_the_models_are_exported_and_the_union_has_its_contract() -> None:
    assert 'src.schemas.curation.phone' in export.LIBRARY_MODEL_MODULES
    schemas = export._library_schemas()
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert not {'AdoptRequest', 'AdoptAnswer'} & set(schemas)
    rendered = export.render(['phone-lines'])
    text = rendered[export.PHONE_LINES_JSON]
    union = json.loads(text)
    assert union['discriminator']['propertyName'] == 'type'
    assert set(union['discriminator']['mapping']) == set(LINE_TYPES.values())
