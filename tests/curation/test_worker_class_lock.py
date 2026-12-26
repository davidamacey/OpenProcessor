"""The lock rule of the detection worker on the record: a class a person owns is never overwritten.

On the record the worker writes no class onto an item. It appends machine rows (``item_region_results``,
``region_boxes``, ``box_texts``, ``class_opinions``) and the fold puts a person's claim above them
(15a section 7, R5). Two halves, so a break on either side fails: the rows the worker hands the record
(``RecordStandIn``), and what the fold does with those opinions next to a person's claim.
"""

from __future__ import annotations

from typing import Any

import pytest

from curation.record_stand_in import RecordStandIn
from scripts.curation.worker import bulk_writer
from src.config import RegionStatus
from src.domain import claim_builders as cb
from src.services.curation.vlm_rows import opinion_row
from tests.domain.fold_support import VIEW, Log, folded, inputs, opinion

from .test_region_writer_record import CROP, _accepted, _nothing, _task


MACHINE_TABLES = {'item_region_results', 'region_boxes', 'box_texts', 'class_opinions'}


def _record(monkeypatch: pytest.MonkeyPatch, **seed: Any) -> RecordStandIn:
    record = RecordStandIn({CROP: {'region_status': 'pending_detection', **seed}})
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_publish_region_events', _nothing)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: ('plates', 4, None))
    return record


async def _write_vlm_answer(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any], **seed: Any
) -> RecordStandIn:
    """A combined VLM call over an item: its region verdict and its class opinion in one pass."""
    record = _record(monkeypatch, **seed)
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)
    task.update_doc = {'region_status': 'detected'}
    task.opinion_row = answer
    written, _ = await bulk_writer._bulk_update_one_project([task])
    assert written == 1
    return record


HUMAN = {'class_name': 'audi', 'class_source': 'human', 'class_validated': True}


@pytest.mark.asyncio
async def test_a_vlm_class_answer_over_a_human_class_is_one_opinion_row_and_the_region_half_lands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = await _write_vlm_answer(
        monkeypatch,
        opinion_row(outcome='matched', class_name='camaro', class_id_hint=9, via='combined'),
        **HUMAN,
    )

    (write,) = record.writes
    assert set(write.rows) <= MACHINE_TABLES  # no claim, no item, no cluster table is written
    (row,) = write.table('class_opinions')
    assert (row['source'], row['class_name'], row['outcome']) == ('vlm', 'camaro', 'matched')
    assert not {'class_name', 'class_id', 'class_source', 'label_source'} & set(write.result)
    assert write.status == 'detected'  # the region half stays unconditional
    assert [b['state'] for b in write.boxes] == ['accepted']


@pytest.mark.asyncio
async def test_an_unmatched_vlm_answer_is_an_opinion_without_a_class_and_touches_no_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = await _write_vlm_answer(
        monkeypatch,
        opinion_row(outcome='unmatched', raw_class='zzz', via='combined'),
        class_name='foo',
        class_source='coco_yolo11_model',
    )

    (write,) = record.writes
    assert set(write.rows) <= MACHINE_TABLES  # a cluster placement is no class fact
    (row,) = write.table('class_opinions')
    assert (row['outcome'], row['class_name'], row['raw_class']) == ('unmatched', None, 'zzz')


def test_a_later_vlm_opinion_never_overwrites_a_class_a_person_set() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='h'))
    after_the_read = [opinion('vlm', 'bus', at=500)]

    state = folded(inputs(log.claims, opinions=after_the_read)).state

    assert (state.class_name, state.class_source) == ('truck', 'human')


def test_an_unmatched_vlm_answer_clears_a_machine_class_but_never_a_persons() -> None:
    machine = [
        opinion('classifier', 'car', outcome='model', at=1),
        opinion('vlm', None, outcome='unmatched', at=2, raw_class='zzz'),
    ]
    cleared = folded(inputs(opinions=machine)).state
    assert cleared.class_name is None
    assert cleared.class_source == 'vlm_unmatched'

    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='h'))
    kept = folded(inputs(log.claims, opinions=machine)).state
    assert (kept.class_name, kept.class_source) == ('car', 'human')


@pytest.mark.asyncio
async def test_only_tasks_with_something_to_write_reach_the_record_in_one_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds = {c: {'region_status': 'pending_detection'} for c in ('a', 'b', 'c')}
    record = RecordStandIn(seeds)
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_publish_region_events', _nothing)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: ('plates', 4, None))
    tasks = [
        _task(),
        _task(),
        _task(),
    ]
    for task, crop in zip(tasks, ('a', 'b', 'c'), strict=True):
        task.crop_id = crop
    tasks[0].update_doc = {'region_status': 'detected'}
    tasks[2].update_doc = {'region_status': 'no_region_box'}

    written, skipped = await bulk_writer._bulk_update_one_project(tasks)

    assert (written, skipped) == (2, 1)
    assert record.calls.count('apply') == 1
    assert [w.crop_id for w in record.writes] == ['a', 'c']
    assert [w.status for w in record.writes] == ['detected', 'no_region_box']


@pytest.mark.asyncio
async def test_a_batch_with_nothing_to_write_makes_no_record_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch)

    written, skipped = await bulk_writer._bulk_update_one_project([_task()])

    assert (written, skipped) == (0, 1)
    assert record.calls == []


@pytest.mark.asyncio
async def test_an_item_frozen_after_its_task_was_read_gets_no_class_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The task was read before the freeze, so the worker asked the class. The stored answer is the one the
    item was frozen with: a row written over it would take that class from a frozen test item. The region
    result still lands: the holdout guards the class only."""
    record = _record(monkeypatch)
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)
    task.update_doc = {'region_status': 'detected'}
    task.opinion_row = opinion_row(
        outcome='matched', class_name='camaro', class_id_hint=9, via='combined'
    )
    assert not task.test_holdout
    record.freeze(CROP)

    written, _ = await bulk_writer._bulk_update_one_project([task])

    assert written == 1
    (write,) = record.writes
    assert write.table('class_opinions') == []
    assert write.status == 'detected'
    assert [b['state'] for b in write.boxes] == ['accepted']
