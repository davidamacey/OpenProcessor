"""Chapter 16 wire models of the phone app: examples, the feed's tagged union, bounds, refusals, words."""

from __future__ import annotations

import json
from typing import Any, get_args

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from scripts.codegen import export_api_contracts as export
from src.domain import phone_words
from src.schemas.curation import (
    library_tidy,
    phone as wire,
    phone_backup,
    phone_hints,
    phone_shared,
    phone_titles,
)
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
    'AlbumLine',
    'AlbumDeleteLine',
    'AlbumMemberLine',
    'AlbumMemberDeleteLine',
    'ResetLine',
    'CompleteLine',
    'SyncAckRequest',
    'SyncResetRequest',
    'PhoneConfig',
    # the sentences of the Phones page the page itself decides none of (served words)
    'PhoneScreenWords',
    'PhoneConnect',
    'LocalCaHelp',
    'DeviceConnectRequest',
    'DeviceConnectAnswer',
    'DeviceTokenRequest',
    # the pairing on the signed-in computer (lane c-pwsignin)
    'PhonePairingRequest',
    'PhonePairing',
    'PhonePairingStarted',
    'DevicePairingCode',
    'DevicePairingPreview',
    'DevicePairingClaim',
    'DeviceReport',
    'PhoneDevice',
    'PhoneDevices',
    'HintItem',
    'HintBatch',
    'HintBatchAnswer',
    'PhotoV2Line',
    'PhotoV2DeleteLine',
    'SharedAlbumLine',
    'SharedAlbumDeleteLine',
    'SharedAlbumMemberLine',
    'SharedAlbumMemberDeleteLine',
    'SharedAlbumSetLine',
}
LINE_TYPES = {
    wire.AlbumLine: 'album.v1',
    wire.AlbumDeleteLine: 'album.delete.v1',
    wire.AlbumMemberLine: 'album_member.v1',
    wire.AlbumMemberDeleteLine: 'album_member.delete.v1',
    wire.ResetLine: 'sync.reset.v1',
    wire.CompleteLine: 'sync.complete.v1',
    wire.PhotoV2Line: 'photo.v2',
    wire.PhotoV2DeleteLine: 'photo.delete.v2',
    wire.SharedAlbumLine: 'shared_album.v1',
    wire.SharedAlbumDeleteLine: 'shared_album.delete.v1',
    wire.SharedAlbumMemberLine: 'shared_album_member.v1',
    wire.SharedAlbumMemberDeleteLine: 'shared_album_member.delete.v1',
    wire.SharedAlbumSetLine: 'shared_album.set.v1',
}
LINES = TypeAdapter(wire.SyncLine)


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
        LINES.validate_python({**_example(wire.PhotoV2Line), 'type': 'photo.v9'})


def test_a_line_whose_data_is_another_types_is_refused() -> None:
    with pytest.raises(ValidationError):
        LINES.validate_python({**_example(wire.PhotoV2Line), 'data': _example(wire.AlbumRow)})


def test_a_reset_line_carries_no_ack() -> None:
    assert 'ack' not in wire.ResetLine.model_fields
    with pytest.raises(ValidationError, match='extra_forbidden'):
        LINES.validate_python({**_example(wire.ResetLine), 'ack': 'photo.v2:1:0:0'})


@pytest.mark.parametrize(
    'ack',
    [
        'photo.v2',
        'photo.v2:1:2',
        'photo:1:2:3',
        'Photo.v1:1:2:3',
        'photo.v2:a:2:3',
        'photo.v2:1:2:-3',
        'photo.v2:1:2:3\n',
        ' photo.v2:1:2:3',
        '',
    ],
)
def test_a_wrong_ack_text_is_refused(ack: str) -> None:
    with pytest.raises(ValidationError):
        wire.PhotoV2Line.model_validate({**_example(wire.PhotoV2Line), 'ack': ack})
    with pytest.raises(ValidationError):
        wire.SyncAckRequest.model_validate({**_example(wire.SyncAckRequest), 'acks': [ack]})


@pytest.mark.parametrize('ack', ['photo.v2:0:0:0', 'album_member.v1:7330300:44:1882'])
def test_a_well_formed_ack_text_is_accepted(ack: str) -> None:
    assert wire.SyncAckRequest.model_validate({**_example(wire.SyncAckRequest), 'acks': [ack]})


# --- bounds and refusals ------------------------------------------------------------------


@pytest.mark.parametrize(
    ('model', 'field', 'limit'),
    [
        (phone_backup.BackupCheckRequest, 'items', 1_000),
        (phone_backup.VerifyRequest, 'items', 500),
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
    kinds = ['photo.v2'] * 8
    assert wire.SyncStreamRequest.model_validate({**base, 'kinds': kinds})
    for bad in ([], [*kinds, 'photo.v2']):
        with pytest.raises(ValidationError):
            wire.SyncStreamRequest.model_validate({**base, 'kinds': bad})
        with pytest.raises(ValidationError):
            wire.SyncResetRequest.model_validate({'device_id': base['device_id'], 'kinds': bad})


def test_an_unknown_kind_is_refused() -> None:
    """The service refuses it, not the schema: a schema enum would answer the framework's ``validation_failed``; the app is told ``sync_type_unknown``
    (``tests/phone/test_sync_offline.py``)."""
    asked = wire.SyncStreamRequest.model_validate(
        {**_example(wire.SyncStreamRequest), 'kinds': ['photo.v9']}
    )
    assert asked.kinds == ['photo.v9']


def test_a_device_id_is_a_uuid() -> None:
    for bad in ('', 'not-a-uuid', '12'):
        with pytest.raises(ValidationError):
            wire.SyncStreamRequest.model_validate(
                {**_example(wire.SyncStreamRequest), 'device_id': bad}
            )


def test_a_key_field_is_refused_on_a_request() -> None:
    for model in (phone_backup.BackupCheckRequest, wire.DeviceReport):
        with pytest.raises(ValidationError, match='extra_forbidden'):
            model.model_validate({**_example(model), 'device_key': 3})


def test_a_verify_item_needs_a_lowercase_sha256_of_64_digits() -> None:
    base = _example(phone_backup.VerifyItem)
    for bad in ('', 'abc', base['sha256'].upper(), base['sha256'] + '0'):
        with pytest.raises(ValidationError):
            phone_backup.VerifyItem.model_validate({**base, 'sha256': bad})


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
        'photo_too_large',
        'upload_role_invalid',
        'upload_original_unknown',
        'library_not_writable',
        'credential_refused',
        'device_code_invalid',
        # an upload kept and queued: the backlog bound at creation, a part whose photo was refused, a file the server
        # could not process (a stored row's sentence, served by verify and the Phones page)
        'processing_backlog',
        'upload_original_not_stored',
        'processing_failed',
        # RFC 8628 section 3.5 answers of the pairing poll, and the computer's pairing refusals
        'authorization_pending',
        'slow_down',
        'access_denied',
        'expired_token',
        'pairing_not_found',
        'pairing_not_waiting',
        'quota_exceeded',
    }
    codes = set(get_args(ErrorCode))
    for code, sentence in phone_words.REFUSAL_WORDS.items():
        assert sentence.strip().endswith('.'), code
        assert code in codes, code


def test_the_results_of_an_upload_are_the_three_the_phone_reads() -> None:
    assert phone_words.UPLOAD_RESULTS == ('accepted', 'duplicate', 'member')
    assert 'ingested' not in phone_words.UPLOAD_RESULTS


def test_a_verify_answer_names_what_the_server_holds_and_when_to_ask_again() -> None:
    assert 'processing' in get_args(phone_backup.VerifyResult)
    example = _example(phone_backup.VerifyAnswer)
    assert example['recheck_after_s'] is None
    assert example['items'][0]['reason'] is None
    answer = phone_backup.VerifyAnswer.model_validate(
        {
            'items': [{'ref': 'a', 'result': 'processing', 'reason': 'The engine is not running.'}],
            'recheck_after_s': 60,
        }
    )
    assert answer.items[0].result == 'processing'
    for bad in (0, 601):
        with pytest.raises(ValidationError):
            phone_backup.VerifyAnswer.model_validate({'items': [], 'recheck_after_s': bad})
    with pytest.raises(ValidationError):
        phone_backup.VerifyOutcome.model_validate(
            {'ref': 'a', 'result': 'kept', 'reason': 'x' * 501}
        )


def test_the_device_example_serves_what_the_server_holds_of_its_uploads() -> None:
    example = _example(wire.PhoneDevice)
    assert (example['processing'], example['not_stored']) == (0, 0)
    assert example['processing_note'] is None
    assert example['not_stored_note'] is None
    for field in ('processing', 'processing_note', 'not_stored', 'not_stored_note'):
        assert wire.PhoneDevice.model_fields[field].is_required(), field


def test_every_device_state_has_words() -> None:
    assert set(phone_words.DEVICE_STATE_WORDS) == set(phone_words.DEVICE_STATES)
    assert set(phone_words.DEVICE_STATES) == set(
        get_args(wire.PhoneDevice.model_fields['state'].annotation)
    )
    assert phone_words.DEVICE_STATE_WORDS['processing'] == 'Processing on the server'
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


# --- chapter 17: photo.v2, hints, title drafts, shared albums -------------------------------


def _v17_models() -> list[type[BaseModel]]:
    return [*phone_titles.WIRE_MODELS, *phone_shared.WIRE_MODELS, *phone_backup.WIRE_MODELS]


TITLE_EXPECTED = {
    'TitleFacts',
    'TitleRequest',
    'TitleRequests',
    'TitleDraftItem',
    'TitleDraftBatch',
    'TitleDraftRefusal',
    'TitleDraftAnswer',
}
SHARED_EXPECTED = {
    'SharedAlbumRow',
    'SharedAlbumMemberRow',
    'SharedAlbumGone',
    'SharedAlbumMemberGone',
    'SharedAlbumSet',
}
ALL_MODELS = pytest.mark.parametrize(
    'model',
    [*phone_titles.WIRE_MODELS, *phone_shared.WIRE_MODELS, *phone_backup.WIRE_MODELS],
    ids=lambda m: m.__name__,
)
HINT_MODELS = pytest.mark.parametrize(
    'model',
    [
        phone_hints.TextHintLine,
        phone_hints.TextHintPayload,
        phone_hints.LabelHint,
        phone_hints.LabelsHintPayload,
        phone_hints.ScoreHintPayload,
        phone_hints.PhotoHint,
    ],
    ids=lambda m: m.__name__,
)


@ALL_MODELS
def test_every_model_of_chapter_17_has_an_example_that_validates(model: type[BaseModel]) -> None:
    body = _example(model)
    assert model.model_validate(body)
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**body, 'not_a_field': 1})


@HINT_MODELS
def test_every_hint_model_has_an_example_that_validates(model: type[BaseModel]) -> None:
    body = _example(model)
    assert model.model_validate(body)
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**body, 'not_a_field': 1})


def test_the_title_and_shared_modules_hold_exactly_their_models() -> None:
    assert {m.__name__ for m in phone_titles.WIRE_MODELS} == TITLE_EXPECTED
    assert {m.__name__ for m in phone_shared.WIRE_MODELS} == SHARED_EXPECTED


def test_no_chapter_17_field_holds_an_integer_key() -> None:
    for model in [*_v17_models(), *WIRE_MODELS]:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_a_photo_row_serves_the_hdr_kind_of_a_photo_or_null() -> None:
    base = _example(wire.PhotoRow)
    assert 'hdr_kind' in base
    for good in ('none', 'gain_map', 'pq', 'hlg', None):
        assert wire.PhotoRow.model_validate({**base, 'hdr_kind': good}).hdr_kind == good
    for bad in ('sdr', 'HDR', 'dolby', ''):
        with pytest.raises(ValidationError):
            wire.PhotoRow.model_validate({**base, 'hdr_kind': bad})
    with pytest.raises(ValidationError):
        wire.PhotoRow.model_validate({k: v for k, v in base.items() if k != 'hdr_kind'})


def test_a_photo_line_carries_the_row_and_the_delete_payload() -> None:
    assert wire.PhotoV2Line.model_fields['data'].annotation is wire.PhotoRow
    assert wire.PhotoV2DeleteLine.model_fields['data'].annotation is wire.PhotoGone


def test_the_feed_kinds_name_the_v2_and_shared_kinds() -> None:
    kinds = set(get_args(wire.FeedKind))
    assert {'photo.v2', 'shared_album.v1', 'shared_album_member.v1'} <= kinds


def test_the_set_line_carries_no_ack_and_lists_wire_ids() -> None:
    assert 'ack' not in wire.SharedAlbumSetLine.model_fields
    set_ids = _example(wire.SharedAlbumSetLine)['data']['share_ids']
    assert set_ids
    assert all(isinstance(i, str) for i in set_ids)
    with pytest.raises(ValidationError):
        phone_shared.SharedAlbumSet.model_validate({'share_ids': ['x'] * 10_001})


# --- hints -------------------------------------------------------------------------------


def _hint(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {**_example(wire.HintItem), 'kind': kind, 'payload': payload}


TEXT = {'lines': [{'text': 'EXIT', 'box': [0.1, 0.1, 0.3, 0.2], 'confidence': 0.9}]}
LABELS = {'labels': [{'label': 'dog', 'confidence': 0.8}]}
SCORE = {'name': 'overallScore', 'value': 0.5}


@pytest.mark.parametrize(
    ('kind', 'payload'),
    [
        ('text', TEXT),
        ('text', {'lines': []}),
        ('labels', LABELS),
        ('quality', {'name': 'captureQuality', 'value': 0.0}),
        ('quality', {'name': 'captureQuality', 'value': 1.0}),
        ('aesthetics', {'name': 'overallScore', 'value': -1.0}),
        ('aesthetics', SCORE),
    ],
)
def test_a_hint_of_each_kind_validates(kind: str, payload: dict[str, Any]) -> None:
    assert wire.HintItem.model_validate(_hint(kind, payload)).kind == kind


@pytest.mark.parametrize(
    ('kind', 'payload'),
    [
        ('text', LABELS),
        ('text', SCORE),
        ('labels', TEXT),
        ('quality', LABELS),
        ('aesthetics', TEXT),
        ('quality', {'name': 'captureQuality', 'value': 1.01}),
        ('quality', {'name': 'captureQuality', 'value': -0.01}),
        ('aesthetics', {'name': 'overallScore', 'value': 1.01}),
        ('aesthetics', {'name': 'overallScore', 'value': -1.01}),
        ('aesthetics', {'name': 'overallScore', 'value': float('nan')}),
        ('text', {'lines': [{'text': 'x', 'box': [0.5, 0.1, 0.3, 0.2], 'confidence': 0.9}]}),
        ('text', {'lines': [{'text': 'x', 'box': [0.1, 0.1, 0.3], 'confidence': 0.9}]}),
        ('text', {'lines': [{'text': 'x', 'box': [0.1, 0.1, 1.3, 0.2], 'confidence': 0.9}]}),
        ('text', {'lines': [{'text': '', 'box': [0.1, 0.1, 0.3, 0.2], 'confidence': 0.9}]}),
        ('text', {'lines': [{'text': 'x' * 201, 'box': [0.1, 0.1, 0.3, 0.2], 'confidence': 0.9}]}),
        ('labels', {'labels': [{'label': 'dog', 'confidence': 1.5}]}),
        ('labels', {'labels': [{'label': '', 'confidence': 0.5}]}),
        ('quality', {'name': '', 'value': 0.5}),
        ('flash', SCORE),
    ],
)
def test_a_hint_with_the_wrong_payload_or_range_is_refused(
    kind: str, payload: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        wire.HintItem.model_validate(_hint(kind, payload))


def test_a_text_hint_holds_at_most_200_lines_and_a_labels_hint_30() -> None:
    line = {'text': 'a', 'box': [0.1, 0.1, 0.3, 0.2], 'confidence': 0.9}
    assert wire.HintItem.model_validate(_hint('text', {'lines': [line] * 200}))
    with pytest.raises(ValidationError):
        wire.HintItem.model_validate(_hint('text', {'lines': [line] * 201}))
    label = {'label': 'a', 'confidence': 0.5}
    assert wire.HintItem.model_validate(_hint('labels', {'labels': [label] * 30}))
    with pytest.raises(ValidationError):
        wire.HintItem.model_validate(_hint('labels', {'labels': [label] * 31}))


def test_a_hint_payload_over_the_tables_32768_bytes_is_refused() -> None:
    line = {'text': 'x' * 200, 'box': [0.1, 0.1, 0.3, 0.2], 'confidence': 0.9}
    assert wire.HintItem.model_validate(_hint('text', {'lines': [line] * 100}))
    with pytest.raises(ValidationError, match='32768 bytes'):
        wire.HintItem.model_validate(_hint('text', {'lines': [line] * 200}))


def test_a_hint_batch_holds_one_to_200_items() -> None:
    base = _example(wire.HintBatch)
    one = base['items'][0]
    assert wire.HintBatch.model_validate({**base, 'items': [one] * 200})
    for bad in ([], [one] * 201):
        with pytest.raises(ValidationError):
            wire.HintBatch.model_validate({**base, 'items': bad})


def test_a_hint_names_a_wire_id_and_a_phone_by_uuid() -> None:
    with pytest.raises(ValidationError):
        wire.HintBatch.model_validate({**_example(wire.HintBatch), 'device_id': 'phone'})
    for model in (wire.HintItem, wire.HintBatch):
        assert not [n for n in model.model_fields if n.endswith('_key')]


def test_the_served_hint_checks_its_payload_against_its_kind_too() -> None:
    body = _example(phone_hints.PhotoHint)
    with pytest.raises(ValidationError):
        phone_hints.PhotoHint.model_validate({**body, 'kind': 'text'})


def test_the_hint_answer_counts_what_it_dropped_with_a_served_sentence() -> None:
    body = _example(wire.HintBatchAnswer)
    assert body['dropped'] >= 1
    assert body['dropped_sentence'] == phone_words.HINT_WORDS['hint_photo_not_in_view']


# --- the photo's detail and the memory's detail ---------------------------------------------


def test_the_photo_detail_serves_the_hdr_kind_with_its_word_and_the_phone_hints() -> None:
    from src.schemas.curation.library_photo_detail import PhotoDetail

    body = sample(PhotoDetail)
    assert {'hdr_kind', 'hdr_label', 'phone_hints'} <= set(body)
    detail = PhotoDetail.model_validate(body)
    assert [h.kind for h in detail.phone_hints] == ['labels']
    for kind in get_args(phone_words.HdrKind):
        assert PhotoDetail.model_validate({**body, 'hdr_kind': kind}).hdr_kind == kind
    with pytest.raises(ValidationError):
        PhotoDetail.model_validate({**body, 'hdr_kind': 'sdr'})
    without = {k: v for k, v in body.items() if k not in ('hdr_kind', 'hdr_label', 'phone_hints')}
    bare = PhotoDetail.model_validate(without)
    assert (bare.hdr_kind, bare.hdr_label, bare.phone_hints) == (None, None, [])


def test_the_memory_detail_serves_the_draft_view_or_null() -> None:
    from src.schemas.curation.library_create import Memory, TitleDraftView

    body = sample(Memory)
    assert 'title_draft' in body
    assert Memory.model_validate(body).title_draft is None
    view = sample(TitleDraftView)
    assert set(view) == {'text', 'device', 'state'}
    assert Memory.model_validate({**body, 'title_draft': view}).title_draft is not None
    for bad in ('used?', 'taken'):
        with pytest.raises(ValidationError):
            TitleDraftView.model_validate({**view, 'state': bad})
    assert TitleDraftView.model_validate({**view, 'device': None})
    assert not [n for n in TitleDraftView.model_fields if n.endswith('_key')]


# --- title drafts ---------------------------------------------------------------------------


def test_a_draft_is_one_line_of_one_to_80_characters() -> None:
    base = _example(phone_titles.TitleDraftItem)
    assert phone_titles.TitleDraftItem.model_validate({**base, 'draft': 'x' * 80})
    for bad in ('', '   ', 'x' * 81, 'two\nlines', 'cr\rline'):
        with pytest.raises(ValidationError):
            phone_titles.TitleDraftItem.model_validate({**base, 'draft': bad})


def test_a_draft_is_stored_trimmed() -> None:
    base = _example(phone_titles.TitleDraftItem)
    item = phone_titles.TitleDraftItem.model_validate({**base, 'draft': '  Lisbon  '})
    assert item.draft == 'Lisbon'


def test_a_draft_batch_holds_one_to_50_items_and_a_phone() -> None:
    base = _example(phone_titles.TitleDraftBatch)
    one = base['items'][0]
    assert phone_titles.TitleDraftBatch.model_validate({**base, 'items': [one] * 50})
    for bad in ([], [one] * 51):
        with pytest.raises(ValidationError):
            phone_titles.TitleDraftBatch.model_validate({**base, 'items': bad})
    with pytest.raises(ValidationError):
        phone_titles.TitleDraftBatch.model_validate({**base, 'device_id': 'phone'})


def test_the_title_facts_are_words_and_the_requests_are_bounded() -> None:
    names = set(phone_titles.TitleFacts.model_fields)
    assert names == {'kind', 'period', 'days', 'places', 'people', 'season', 'events'}
    facts = _example(phone_titles.TitleFacts)
    for field in ('places', 'people', 'events'):
        assert phone_titles.TitleFacts.model_validate({**facts, field: ['a'] * 10})
        with pytest.raises(ValidationError):
            phone_titles.TitleFacts.model_validate({**facts, field: ['a'] * 11})
    with pytest.raises(ValidationError):
        phone_titles.TitleFacts.model_validate({**facts, 'kind': 'photo_dump'})
    page = _example(phone_titles.TitleRequests)
    one = page['items'][0]
    assert phone_titles.TitleRequests.model_validate({**page, 'items': [one] * 50})
    with pytest.raises(ValidationError):
        phone_titles.TitleRequests.model_validate({**page, 'items': [one] * 51})


def test_the_refusal_sentence_of_a_stale_draft_is_served() -> None:
    body = _example(phone_titles.TitleDraftRefusal)
    assert body['sentence'] == phone_words.FEATURE_REFUSAL_WORDS['title_facts_changed']
    with pytest.raises(ValidationError):
        phone_titles.TitleDraftRefusal.model_validate({**body, 'code': 'other'})


# --- shared albums --------------------------------------------------------------------------

WITHHELD = ('text', 'box', 'face', 'favourite', 'pick', 'note', 'person', 'name_of', 'key')


@pytest.mark.parametrize('model', phone_shared.WIRE_MODELS, ids=lambda m: m.__name__)
def test_a_shared_row_has_no_field_chapter_15_withholds(model: type[BaseModel]) -> None:
    for name in model.model_fields:
        assert not any(word in name for word in WITHHELD), (model.__name__, name)


def test_a_shared_member_row_withholds_a_field_by_being_null() -> None:
    row = _example(phone_shared.SharedAlbumMemberRow)
    stripped = {**row, 'taken_local': None, 'taken_utc': None, 'place': None, 'file_name': None}
    assert phone_shared.SharedAlbumMemberRow.model_validate(stripped)
    for field in ('taken_local', 'taken_utc', 'place', 'file_name'):
        with pytest.raises(ValidationError):
            phone_shared.SharedAlbumMemberRow.model_validate(
                {k: v for k, v in row.items() if k != field}
            )


def test_a_shared_album_row_names_its_share_and_the_details_choice() -> None:
    row = _example(phone_shared.SharedAlbumRow)
    for choice in ('keep', 'coarse', 'drop', 'strip'):
        assert phone_shared.SharedAlbumRow.model_validate({**row, 'details': choice})
    with pytest.raises(ValidationError):
        phone_shared.SharedAlbumRow.model_validate({**row, 'details': 'everything'})
    assert {'share_id', 'allow_download', 'details'} <= set(
        phone_shared.SharedAlbumRow.model_fields
    )


# --- words and contracts --------------------------------------------------------------------


def test_every_hdr_kind_and_hint_kind_has_served_words() -> None:
    assert set(phone_words.HDR_KIND_WORDS) == set(get_args(phone_words.HdrKind))
    assert set(phone_words.HINT_KIND_WORDS) == set(get_args(phone_words.HintKind))
    assert phone_words.HDR_KIND_WORDS['gain_map'] == 'HDR (gain map)'
    for sentence in phone_words.HDR_KIND_WORDS.values():
        assert sentence
        assert sentence == sentence.strip()


def test_the_feature_sentences_are_served_words() -> None:
    assert set(phone_words.FEATURE_REFUSAL_WORDS) == {
        'hints_off',
        'title_drafts_off',
        'title_facts_changed',
    }
    assert set(phone_words.HINT_WORDS) == {'hint_photo_not_in_view', 'hint_kind_not_kept'}
    for sentence in [*phone_words.FEATURE_REFUSAL_WORDS.values(), *phone_words.HINT_WORDS.values()]:
        assert sentence.strip().endswith('.')


def test_the_union_contract_maps_every_line_type_and_the_new_models_are_exported() -> None:
    union = json.loads(export.render(['phone-lines'])[export.PHONE_LINES_JSON])
    assert set(union['discriminator']['mapping']) == set(LINE_TYPES.values())
    for module in ('src.schemas.curation.phone_titles', 'src.schemas.curation.phone_shared'):
        assert module in export.LIBRARY_MODEL_MODULES
    schemas = export._library_schemas()
    assert {m.__name__ for m in _v17_models()} <= set(schemas)
    assert {'PhotoHint', 'TextHintPayload', 'LabelsHintPayload', 'ScoreHintPayload'} <= set(schemas)
