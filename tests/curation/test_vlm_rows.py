"""The one builder of a VLM class opinion row and of an assist answer row (pure, no database)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy.sql.functions import now

from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.vlm_class_attempt import EmptyClassReason
from src.services.curation.vlm_rows import (
    assist_analyser_key,
    assist_answer_row,
    combined_opinion,
    opinion_row,
    prediction_opinion,
    preview_class_fields,
    vlm_analyser_key,
)
from src.services.labeling.vlm_models import AttributeValue, VlmClassPrediction, VlmCombinedReply


NAMES = ['car', 'truck']
NAME_TO_ID = {'car': 7, 'truck': 9}
KEYS = {
    'source',
    'class_name',
    'class_id_hint',
    'outcome',
    'confidence_cat',
    'raw_label',
    'raw_class',
    'proposed_class',
    'empty_reason',
    'via',
    'created_at',
}


def _resolve(raw: str, *, confidence: str | None = None) -> str | None:
    return raw if raw in NAME_TO_ID else None


def _pred(name: str, **kw: Any) -> VlmClassPrediction:
    return VlmClassPrediction(img_id='c1', class_name=name, confidence='high', **kw)


def _batch(pred: VlmClassPrediction) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    return prediction_opinion(pred, name_to_id=NAME_TO_ID, resolve=_resolve)


def test_every_row_has_the_same_keys_and_the_attempt_time_is_the_database_clock() -> None:
    row = opinion_row(outcome='empty', empty_reason='no_answer')
    assert set(row) == KEYS
    assert row['source'] == 'vlm'
    assert isinstance(row['created_at'], now)
    assert set(opinion_row(outcome='matched', class_name='car')) == KEYS


def test_a_matched_batch_answer_names_the_class_and_the_raw_label() -> None:
    row, proposal = _batch(_pred('car'))
    assert proposal is None
    assert row is not None
    assert (row['outcome'], row['class_name'], row['class_id_hint']) == ('matched', 'car', 7)
    assert (row['confidence_cat'], row['raw_label'], row['via']) == ('high', 'car', None)
    assert row['empty_reason'] is None


def test_an_answer_outside_the_registry_is_unmatched_and_keeps_the_label() -> None:
    row, proposal = _batch(_pred('banana'))
    assert proposal is None
    assert row is not None
    assert (row['outcome'], row['class_name'], row['class_id_hint']) == ('unmatched', None, None)
    assert (row['raw_class'], row['raw_label']) == ('banana', 'banana')


def test_a_new_class_proposal_is_pending_and_is_returned_for_the_queue() -> None:
    row, proposal = _batch(_pred('__new__', proposed_class='van'))
    assert row is not None
    assert (row['outcome'], row['proposed_class'], row['raw_label']) == (
        'new_class_pending',
        'van',
        'van',
    )
    assert row['class_name'] is None
    assert proposal == {'crop_id': 'c1', 'proposed_class': 'van'}


def test_a_new_class_the_registry_already_has_is_matched_and_keeps_the_proposed_name() -> None:
    row, proposal = _batch(_pred('__new__', proposed_class='truck'))
    assert proposal is None
    assert row is not None
    assert (row['outcome'], row['class_name'], row['raw_class']) == ('matched', 'truck', 'truck')


@pytest.mark.parametrize(
    ('pred', 'reason'),
    [
        (_pred(''), EmptyClassReason.NO_ANSWER),
        (_pred('__new__'), EmptyClassReason.NO_MATCH),
        (_pred('', failure='unparseable'), EmptyClassReason.UNPARSEABLE),
    ],
)
def test_an_answer_without_a_class_is_an_empty_row_with_its_reason(
    pred: VlmClassPrediction, reason: EmptyClassReason
) -> None:
    row, proposal = _batch(pred)
    assert proposal is None
    assert row is not None
    assert row['outcome'] == 'empty'
    assert row['empty_reason'] == reason.value
    assert (row['class_name'], row['raw_label'], row['raw_class']) == (None, None, None)


def test_a_failed_request_is_no_row_at_all() -> None:
    assert _batch(_pred('', failure='request_failed')) == (None, None)


def _reply(**kw: Any) -> VlmCombinedReply:
    return VlmCombinedReply(img_id='c1', **kw)


def test_the_combined_reply_matches_by_index_and_marks_its_origin() -> None:
    row = combined_opinion(_reply(class_id=1, class_confidence='medium'), NAMES, NAME_TO_ID)
    assert row is not None
    assert (row['outcome'], row['class_name'], row['class_id_hint']) == ('matched', 'truck', 9)
    assert (row['via'], row['confidence_cat'], row['raw_label']) == ('combined', 'medium', 'truck')


def test_a_combined_match_whose_name_has_no_registry_id_carries_no_hint() -> None:
    """The index into the asked names is not a class id: a name renamed while the call ran must
    not point at whichever class has that number."""
    row = combined_opinion(_reply(class_id=1), NAMES, {'car': 7})
    assert row is not None
    assert (row['class_name'], row['class_id_hint']) == ('truck', None)


def test_a_combined_match_without_a_confidence_is_low() -> None:
    row = combined_opinion(_reply(class_id=0), NAMES, NAME_TO_ID)
    assert row is not None
    assert row['confidence_cat'] == 'low'


def test_a_combined_label_outside_the_catalog_is_unmatched() -> None:
    row = combined_opinion(_reply(class_raw='banana'), NAMES, NAME_TO_ID)
    assert row is not None
    assert (row['outcome'], row['raw_class'], row['raw_label'], row['class_name']) == (
        'unmatched',
        'banana',
        'banana',
        None,
    )


@pytest.mark.parametrize(
    ('class_id', 'reason'),
    [(None, 'no_answer'), (-1, 'no_match'), (5, 'invalid_index')],
)
def test_a_combined_reply_without_a_class_is_empty_with_its_reason(
    class_id: int | None, reason: str
) -> None:
    row = combined_opinion(_reply(class_id=class_id), NAMES, NAME_TO_ID)
    assert row is not None
    assert (row['outcome'], row['empty_reason'], row['via']) == ('empty', reason, 'combined')


def test_a_call_that_did_not_ask_the_class_has_no_opinion() -> None:
    assert combined_opinion(_reply(class_id=0), [], NAME_TO_ID) is None
    assert combined_opinion(_reply(class_id=0), None, NAME_TO_ID) is None


def test_the_vlm_analyser_is_the_model_the_pack_stamp_and_the_endpoint() -> None:
    assert vlm_analyser_key('qwen', 'pack@3', 'ep@2') == (
        ('vlm', 'qwen', '1'),
        {'prompt_pack': 'pack@3', 'vlm_endpoint': 'ep@2'},
    )


RUN = uuid.uuid4()


def _meta(run_id: str = str(RUN)) -> RunMeta:
    return RunMeta(
        run_id=run_id,
        created_at='2026-11-20T10:00:00+00:00',
        vlm_endpoint='ep1',
        vlm_model='qwen',
        prompt_pack='pack',
        prompt_pack_revision=4,
    )


def test_an_assist_row_carries_the_run_and_the_attribute_list() -> None:
    row = assist_answer_row(
        _meta(),
        class_name='car',
        class_confidence='high',
        attributes={'colour': AttributeValue(value='red', confidence='medium')},
    )
    assert row == {
        'run_id': RUN,
        'run_created_at': datetime(2026, 11, 20, 10, tzinfo=UTC),
        'class_name': 'car',
        'class_confidence': 'high',
        'attributes': [{'key': 'colour', 'value': 'red', 'confidence': 'medium'}],
    }


def test_an_assist_row_without_a_class_has_no_confidence() -> None:
    row = assist_answer_row(_meta(), class_name=None, class_confidence='high', attributes={})
    assert (row['class_name'], row['class_confidence'], row['attributes']) == (None, None, [])


def test_a_run_id_that_is_not_a_uuid_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match='rw_abc123'):
        assist_answer_row(_meta('rw_abc123'), class_name=None, class_confidence=None, attributes={})


def test_the_assist_analyser_carries_the_fields_that_have_no_column() -> None:
    assert assist_analyser_key(_meta()) == (
        ('assist', 'qwen', '1'),
        {'vlm_endpoint': 'ep1', 'prompt_pack': 'pack', 'prompt_pack_revision': 4},
    )


@pytest.mark.parametrize(
    ('row', 'source'),
    [
        (opinion_row(outcome='matched', class_name='car', class_id_hint=7), 'vlm'),
        (opinion_row(outcome='unmatched', raw_class='x'), 'vlm_unmatched'),
        (opinion_row(outcome='new_class_pending', proposed_class='van'), 'vlm_new_class_pending'),
    ],
)
def test_a_preview_serves_the_class_source_the_fold_serves(
    row: dict[str, Any], source: str
) -> None:
    fields = preview_class_fields(row, model='qwen', now='t')
    assert fields['class_source'] == source
    assert fields['vlm_class_attempted_at'] == 't'
    assert fields['vlm_class_empty_reason'] is None


def test_a_matched_preview_names_the_class_and_its_provenance() -> None:
    row = opinion_row(outcome='matched', class_name='car', class_id_hint=7, confidence_cat='high')
    fields = preview_class_fields(row, model='qwen', now='t')
    assert (fields['class_id'], fields['class_name'], fields['class_labeler']) == (7, 'car', 'qwen')
    assert fields['vlm_confidence'] == 'high'


def test_an_empty_preview_changes_no_class_field_and_records_the_attempt() -> None:
    row = opinion_row(outcome='empty', empty_reason='no_match')
    assert preview_class_fields(row, model='qwen', now='t') == {
        'vlm_class_attempted_at': 't',
        'vlm_class_empty_reason': 'no_match',
    }
