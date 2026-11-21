"""An empty VLM class answer is not ``vlm_unmatched``.

Live evidence (2026-09-24): 2,927 of 3,102 ``vlm_unmatched`` items carried
``vlm_raw_class=''`` -- the VLM reply had no class at all, yet every writer
recorded it as "the VLM answered a label not in the registry", replacing a
proposal's proposal source / a classifier label's source with
``vlm_unmatched`` and dropping the item out of every later VLM pass.

Now an empty answer (no class, ``null``, ``-1``, out-of-range index, or no
parseable entry) leaves the class fields untouched and records the attempt
(``vlm_class_attempted_at`` + ``vlm_class_empty_reason``). ``vlm_unmatched``
is kept for a real, non-empty label with ``vlm_raw_class`` preserved. Any
class write that does happen snapshots the pre-write class state
(``record_class_snapshot``, restorable).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from _embedding_registry_fake import DEFAULT_STATE_FIELDS, DEFAULT_WRITE_FIELDS

from curation.query_fakes import QueryFakeOpenSearch
from scripts.curation.worker.verify import _combined_class_update
from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project
from src.config.vlm_class_attempt import (
    VLM_CLASS_ATTEMPTED_AT_FIELD as ATTEMPTED,
    VLM_CLASS_EMPTY_REASON_FIELD as REASON,
)
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import VlmClassPrediction, VlmCombinedReply
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


ITEMS = base_curation_config().items_index
CLASS_KEYS = {
    'class_id',
    'class_name',
    'class_source',
    'label_source',
    'class_validated',
    'vlm_confidence',
    'vlm_raw_class',
    'vlm_raw_label',
}


# ---------------------------------------------------------------- combined reply


pytestmark = pytest.mark.usefixtures('vlm_env_active')


class TestCombinedClassUpdate:
    NAMES = ['widget', 'gadget']

    @pytest.mark.parametrize(
        ('class_id', 'reason'),
        [(None, 'no_answer'), (-1, 'no_match'), (2, 'invalid_index'), (99, 'invalid_index')],
    )
    def test_empty_answer_is_an_empty_opinion_with_its_reason(
        self, class_id: int | None, reason: str
    ) -> None:
        reply = VlmCombinedReply(img_id='c', class_id=class_id, class_confidence='low')
        parts = _combined_class_update(reply, self.NAMES, now='2026-09-24T12:00:00+00:00')
        opinion = parts.opinion
        assert opinion is not None
        assert (opinion['outcome'], opinion['empty_reason']) == ('empty', reason)
        assert (opinion['class_name'], opinion['raw_class'], opinion['raw_label']) == (
            None,
            None,
            None,
        )
        assert not CLASS_KEYS & parts.update.keys()
        # The region-side fields are unaffected.
        assert parts.update['updated_at'] == '2026-09-24T12:00:00+00:00'

    def test_named_label_outside_registry_is_unmatched_with_raw_label(self) -> None:
        reply = VlmCombinedReply(
            img_id='c', class_id=None, class_raw='zeppelin', class_confidence='medium'
        )
        opinion = _combined_class_update(reply, self.NAMES, now='t').opinion
        assert opinion is not None
        assert opinion['outcome'] == 'unmatched'
        assert opinion['raw_class'] == 'zeppelin'
        assert opinion['raw_label'] == 'zeppelin'
        assert opinion['confidence_cat'] == 'medium'
        assert opinion['empty_reason'] is None

    def test_resolved_class_is_a_matched_opinion_without_an_empty_reason(self) -> None:
        reply = VlmCombinedReply(img_id='c', class_id=1, class_confidence='high')
        opinion = _combined_class_update(
            reply, self.NAMES, now='t', name_to_id={'widget': 10, 'gadget': 11}
        ).opinion
        assert opinion is not None
        assert (opinion['class_id_hint'], opinion['outcome']) == (11, 'matched')
        assert opinion['empty_reason'] is None

    def test_classification_not_requested_has_no_opinion(self) -> None:
        reply = VlmCombinedReply(img_id='c', class_id=None)
        assert _combined_class_update(reply, None, now='t').opinion is None


@pytest.mark.asyncio
async def test_worker_combined_class_write_appends_an_opinion_and_keeps_the_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The combined write onto a proposal (no class yet) appends one VLM class opinion row
    and writes nothing else of the class: the proposal's own opinion row stays, so the prior
    class state needs no snapshot."""
    from curation.record_stand_in import RecordStandIn
    from scripts.curation.worker.bulk_writer import _bulk_update
    from scripts.curation.worker.state import _ItemTask
    from src.config import get_region_fields
    from src.services.curation.vlm_rows import combined_opinion

    F = get_region_fields()
    record = RecordStandIn(
        {'crop-1': {F.status: 'pending_detection', 'class_source': 'det_proposal'}}
    )
    record.install(monkeypatch)
    t = _ItemTask(
        project=current_project().record,
        crop_id='crop-1',
        image_path='/dev/null/never-read',
        item_bbox_norm=(0.1, 0.1, 0.5, 0.5),
        region_status='pending_detection',
        class_name='',
        group='',
    )
    t.update_doc = {F.status: 'detected'}
    t.opinion_row = combined_opinion(
        VlmCombinedReply(img_id='crop-1', class_id=0, class_confidence='high'),
        ['camaro'],
        {'camaro': 9},
    )
    await _bulk_update([t])
    write = record.writes_of('crop-1')[0]
    (opinion,) = write.table('class_opinions')
    assert (opinion['source'], opinion['outcome'], opinion['class_name']) == (
        'vlm',
        'matched',
        'camaro',
    )
    assert opinion['via'] == 'combined'
    assert set(write.rows) == {'item_region_results', 'class_opinions'}


# ---------------------------------------------------------------- label_batch route


def _item(crop_id: str, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'image_id': f'img-{crop_id}',
        'image_path': f'/data/{crop_id}.jpg',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_id': 3,
        'class_name': 'widget',
        'class_source': 'item_model',
        'label_source': 'item_model',
        'class_detector': 'item',
        'class_labeler': 'ingest',
        'class_validated': False,
        'confidence': 0.4,
        'pe_embedding': [0.1],
        **extra,
    }


def _proposal(crop_id: str) -> dict[str, Any]:
    return _item(
        crop_id,
        class_id=None,
        class_name=None,
        class_source='det_proposal',
        label_source='det_proposal',
        class_detector='det',
    )


async def _run_label_batch(
    monkeypatch: pytest.MonkeyPatch, preds: dict[str, VlmClassPrediction]
) -> dict[str, dict[str, Any]]:
    """The opinion row stored for each answered crop."""
    from curation.vlm_record_world import VlmWorld, item
    from src.services.curation.vlm_batch import run_label_batch

    world = VlmWorld({cid: item() for cid in preds})
    world.registry.add('widget')
    world.registry.add('gadget')
    world.install(monkeypatch)

    class _Labeler:
        identity = VlmIdentity('env@None', 'test-vlm')
        _pack = GENERIC_ITEM_PACK

        async def label_or_propose_batch(
            self, crops: list[Any], _names: list[str], **_k: Any
        ) -> list[Any]:
            return [preds[c.img_id] for c in crops]

    await run_label_batch(_Labeler(), list(preds))
    return world.written


def _pred(cid: str, name: str, **kw: Any) -> VlmClassPrediction:
    return VlmClassPrediction(img_id=cid, class_name=name, confidence=kw.pop('conf', 'low'), **kw)


@pytest.mark.asyncio
async def test_label_batch_empty_answers_record_the_attempt_without_a_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preds = {
        'p_empty': _pred('p_empty', ''),
        'c_empty': _pred('c_empty', ''),
        'c_garbled': _pred('c_garbled', '', failure='unparseable'),
        'c_new_no_name': _pred('c_new_no_name', '__new__'),
        'c_down': _pred('c_down', '', failure='request_failed'),
    }
    rows = await _run_label_batch(monkeypatch, preds)

    for cid, reason in (
        ('p_empty', 'no_answer'),
        ('c_empty', 'no_answer'),
        ('c_garbled', 'unparseable'),
        ('c_new_no_name', 'no_match'),
    ):
        row = rows[cid]
        assert (row['outcome'], row['empty_reason']) == ('empty', reason)
        # An empty answer names no class and no raw label: a reply excerpt is not a label.
        assert (row['class_name'], row['raw_class'], row['raw_label']) == (None, None, None)
        assert row['confidence_cat'] is None
    # A call that never completed is not an answer: nothing is written.
    assert 'c_down' not in rows


@pytest.mark.asyncio
async def test_label_batch_real_answers_are_matched_or_unmatched_opinions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preds = {
        'c_label': _pred('c_label', 'gadget', conf='high'),
        'p_unmatched': _pred('p_unmatched', 'zeppelin', conf='medium'),
    }
    rows = await _run_label_batch(monkeypatch, preds)

    labeled = rows['c_label']
    assert (labeled['class_name'], labeled['outcome']) == ('gadget', 'matched')
    assert labeled['empty_reason'] is None
    unmatched = rows['p_unmatched']
    assert (unmatched['outcome'], unmatched['raw_class']) == ('unmatched', 'zeppelin')
    assert unmatched['empty_reason'] is None


# ---------------------------------------------------------------- auto-label VLM stage


@pytest.mark.asyncio
async def test_pipeline_vlm_stage_empty_answer_is_an_empty_opinion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.vlm_record_world import VlmWorld, item
    from src.routers.curation.pipeline_public import pipeline_auto_label
    from src.services.curation import auto_label_run
    from src.services.curation.autolabel import selection, vlm_stage

    fake = QueryFakeOpenSearch({ITEMS: {'e': _item('e'), 'g': _item('g'), 'x': _item('x')}})
    world = VlmWorld({cid: item() for cid in 'egx'})
    answers = {
        'e': VlmClassPrediction(
            img_id='e', class_name='', confidence='low', raw_response=']', failure='unparseable'
        ),
        'g': VlmClassPrediction(img_id='g', class_name='sportscar', confidence='high'),
        'x': VlmClassPrediction(img_id='x', class_name='', confidence='low', raw_response='{}'),
    }

    class _Labeler:
        identity = VlmIdentity('env@None', 'test-vlm')
        model = 'fake-vlm'
        _pack = GENERIC_ITEM_PACK

        async def label_or_propose_batch(self, crops: list[Any], *_a: Any, **_k: Any) -> list[Any]:
            return [answers[c.img_id] for c in crops]

    monkeypatch.setattr(selection, 'classifier_class_sources', lambda: frozenset({'det_model'}))
    monkeypatch.setattr(vlm_stage, 'get_vlm_labeler', lambda *_a, **_k: _Labeler())
    monkeypatch.setattr(
        auto_label_run, 'resolve_run_prompt_pack', AsyncMock(return_value=(None, None))
    )
    monkeypatch.setattr(auto_label_run, 'pipeline_health_snapshot', AsyncMock(return_value={}))
    world.registry.seed_rows([{'class_id': 7, 'class_name': 'sportscar'}])
    world.install(monkeypatch)
    monkeypatch.setattr(
        'src.services.labeling.vlm_class_names.format_class_catalog', lambda *_a, **_k: ''
    )

    await pipeline_auto_label(opensearch=fake, run_vlm=True)

    for cid, reason in (('e', 'unparseable'), ('x', 'no_answer')):
        assert (world.written[cid]['outcome'], world.written[cid]['empty_reason']) == (
            'empty',
            reason,
        )
        assert world.written[cid]['raw_class'] is None
    assert (world.written['g']['outcome'], world.written['g']['class_id_hint']) == ('matched', 7)
    assert world.written['g']['empty_reason'] is None


# ---------------------------------------------------------------- selectors


def _recent_empty(now: datetime, hours_ago: float) -> dict[str, Any]:
    return {
        ATTEMPTED: (now - timedelta(hours=hours_ago)).isoformat(),
        REASON: 'no_answer',
    }


@pytest.mark.asyncio
async def test_selectors_skip_items_with_a_recent_empty_answer() -> None:
    from scripts.curation.vlm_pending import _build_pending_query
    from src.services.curation.autolabel.selection import vlm_selection_query

    now = datetime.now(UTC)
    docs = {
        'fresh_empty': {**_proposal('fresh_empty'), **_recent_empty(now, 1)},
        'stale_empty': {**_proposal('stale_empty'), **_recent_empty(now, 48)},
        'answered': {**_proposal('answered'), ATTEMPTED: now.isoformat(), REASON: None},
        'never': _proposal('never'),
    }
    for d in docs.values():
        d['pe_embedding'] = [0.0]
    fake = QueryFakeOpenSearch({ITEMS: docs})

    worker = await fake.search(
        index=ITEMS,
        body={'size': 50, 'query': _build_pending_query(0.8, vector_field='pe_embedding')},
    )
    sweep = await fake.search(
        index=ITEMS,
        body={
            'size': 50,
            'query': vlm_selection_query(
                embedding=DEFAULT_WRITE_FIELDS,
                class_id=None,
                cluster_uid=None,
                classifier_confidence_skip_vlm=0.8,
                now=now,
            ),
        },
    )
    expected = {'stale_empty', 'answered', 'never'}
    assert {h['_id'] for h in worker['hits']['hits']} == expected
    assert {h['_id'] for h in sweep['hits']['hits']} == expected


def test_all_review_tab_surfaces_empty_answers() -> None:
    from src.services.curation.review_queries import build_tab_query

    must, _must_not, _reason = build_tab_query(
        'all', vector_field='pe_embedding', include_test=False, text=None, max_rank=None
    )
    should = must[0]['bool']['should']
    assert {'exists': {'field': REASON}} in should


# ---------------------------------------------------------------- storage + wire


def test_fields_are_mapped_and_guarded() -> None:
    from src.clients.curation_opensearch.bodies_core import _items_body
    from src.clients.occ import CLASS_WRITE_FIELDS

    props = _items_body()['mappings']['properties']
    assert props[ATTEMPTED] == {'type': 'date'}
    assert props[REASON] == {'type': 'keyword'}
    assert {ATTEMPTED, REASON} <= CLASS_WRITE_FIELDS


@pytest.mark.asyncio
async def test_mapping_migration_adds_the_fields() -> None:
    from src.clients.curation_opensearch.ensure_fields import ensure_items_vlm_raw_label_fields

    client = SimpleNamespace(indices=SimpleNamespace(put_mapping=AsyncMock(return_value={})))
    await ensure_items_vlm_raw_label_fields(cast('Any', client))
    body = client.indices.put_mapping.await_args.kwargs['body']
    assert {ATTEMPTED, REASON} <= body['properties'].keys()


def test_wire_item_carries_the_attempt() -> None:
    from src.services.curation.wire import serialize_item

    item = serialize_item(
        {'crop_id': 'c', ATTEMPTED: '2026-09-24T12:00:00+00:00', REASON: 'no_match'},
        state_fields=DEFAULT_STATE_FIELDS,
    )
    assert item[ATTEMPTED] == '2026-09-24T12:00:00+00:00'
    assert item[REASON] == 'no_match'
    empty = serialize_item({'crop_id': 'd'}, state_fields=DEFAULT_STATE_FIELDS)
    assert empty[ATTEMPTED] is None
    assert empty[REASON] is None
