"""An assist verify as machine verdicts on the record: what is planned from the boxes the fold holds
under the item locks, what reaches ``apply``, and what the chunk sends to the model.

The reads and the upsert are the record's own (``tests/db`` and ``tests/storage`` run the
statements); here they are recorders, so what is asserted is what a verdict becomes and which
boxes are left alone.
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.region_rejection import REJECT_REASON_VERIFIER
from src.db.repos.photo_reads import CropSource, PhotoSource
from src.db.repos.region_fp_rows import ItemBoxRow
from src.services.curation.assist import verify
from src.services.curation.region_verify import BoxVerdict, plan_verify


VERIFIER = 41
DETECTOR = 5
BOX = (0.1, 0.1, 0.4, 0.4)


def _row(
    item: int,
    box_id: str,
    state: str = 'proposed',
    *,
    bbox: tuple[float, float, float, float] = BOX,
    seq: int | None = 1,
    imported: bool = False,
    result: int | None = DETECTOR,
) -> ItemBoxRow:
    return ItemBoxRow(item, item * 100 + len(box_id), box_id, state, bbox, seq, imported, result)


def _verdict(
    box_id: str, is_region: bool, bbox: tuple[float, float, float, float] = BOX
) -> BoxVerdict:
    return BoxVerdict(box_id, bbox, is_region, 'high', 'a wheel' if is_region else 'not a wheel')


def _tables(plan: Any) -> dict[str, list[Any]]:
    return {w.table: list(w.rows) for w in plan.writes}


def test_a_verdict_becomes_a_machine_box_row_and_the_item_status_is_derived_again() -> None:
    rows = [_row(1, 'b1'), _row(1, 'b2'), _row(1, 'b3')]

    plan = plan_verify(rows, {1: [_verdict('b1', True), _verdict('b2', False)]}, VERIFIER)

    assert (plan.item_keys, plan.applied, plan.locked) == ([1], 2, 0)
    tables = _tables(plan)
    assert [(r['box_id'], r['state'], r['rejection_reason']) for r in tables['region_boxes']] == [
        ('b1', 'accepted', None),
        ('b2', 'rejected', REJECT_REASON_VERIFIER),
    ]
    assert {r['analyser_id'] for r in tables['region_boxes']} == {VERIFIER}
    (result,) = tables['item_region_results']
    # b3 was not judged and stays proposed; b1 is accepted: the item is detected and verified
    assert (result['analyser_id'], result['status'], result['verified']) == (
        DETECTOR,
        'detected',
        True,
    )
    assert result['reason'] == 'not a wheel'


def test_every_box_rejected_leaves_the_item_with_no_accepted_box() -> None:
    plan = plan_verify([_row(1, 'b1')], {1: [_verdict('b1', False)]}, VERIFIER)

    (result,) = _tables(plan)['item_region_results']
    assert result['verified'] is False
    assert result['status'] != 'detected'


@pytest.mark.parametrize(
    'row',
    [
        _row(1, 'b1', 'rejected'),
        _row(1, 'b1', 'false_positive'),
        _row(1, 'b1', imported=True),
        _row(1, 'b1', seq=None),
        _row(1, 'b1', bbox=(0.5, 0.5, 0.9, 0.9)),
    ],
    ids=[
        'rejected since',
        'false positive since',
        'an import box',
        'a person made it',
        'moved during the call',
    ],
)
def test_a_box_a_person_or_an_import_owns_or_that_changed_is_left_alone_and_counted(
    row: ItemBoxRow,
) -> None:
    plan = plan_verify([row], {1: [_verdict('b1', False)]}, VERIFIER)

    assert (plan.writes, plan.item_keys, plan.applied, plan.locked) == ([], [], 0, 1)


def test_a_verdict_for_a_box_that_is_gone_is_counted_not_written() -> None:
    plan = plan_verify([_row(1, 'b1')], {1: [_verdict('gone', True)]}, VERIFIER)

    assert (plan.writes, plan.applied, plan.locked) == ([], 0, 1)


def test_an_item_without_a_region_result_gets_the_box_rows_only() -> None:
    plan = plan_verify([_row(1, 'b1', result=None)], {1: [_verdict('b1', True)]}, VERIFIER)

    assert list(_tables(plan)) == ['region_boxes']


def test_one_owned_box_does_not_stop_the_others_of_the_item() -> None:
    rows = [_row(1, 'b1', imported=True), _row(1, 'b2')]

    plan = plan_verify(rows, {1: [_verdict('b1', True), _verdict('b2', True)]}, VERIFIER)

    assert (plan.applied, plan.locked) == (1, 1)
    assert [r['box_id'] for r in _tables(plan)['region_boxes']] == ['b2']


# ---------------------------------------------------------------------------
# the write: what reaches ``apply``
# ---------------------------------------------------------------------------

PROJECT = uuid.UUID(int=9)


class _Record:
    """The record's functions the write calls, replaced by recorders."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, rows: list[ItemBoxRow]) -> None:
        self.rows = rows
        self.locked: list[list[int]] = []
        self.applied: list[dict[str, Any]] = []
        self.analysers: list[dict[str, Any]] = []
        self.gone: set[int] = set()

        async def lock_items(_s: Any, keys: Any) -> list[int]:
            self.locked.append(sorted(keys))
            return [k for k in sorted(keys) if k not in self.gone]

        async def item_box_rows(_s: Any, keys: Any) -> list[ItemBoxRow]:
            return [r for r in self.rows if r.item_key in set(keys)]

        async def analyser(_s: Any, **kw: Any) -> int:
            self.analysers.append(kw)
            return VERIFIER

        async def context(_s: Any, _p: Any) -> str:
            return 'context'

        async def apply(_s: Any, project: Any, **kw: Any) -> None:
            self.applied.append({'project': project, **kw})

        @contextlib.asynccontextmanager
        async def tx(_session: Any, _project: Any) -> Any:
            yield

        class _Factory:
            def __call__(self) -> Any:
                @contextlib.asynccontextmanager
                async def session() -> Any:
                    yield object()

                return session()

        monkeypatch.setattr(verify, 'current_project_id', lambda: PROJECT)
        monkeypatch.setattr(verify, 'async_session_factory', lambda: _Factory())
        monkeypatch.setattr(verify, 'project_tx', tx)
        monkeypatch.setattr(verify, 'lock_items', lock_items)
        monkeypatch.setattr(verify, 'item_box_rows', item_box_rows)
        monkeypatch.setattr(verify, 'get_or_create_analyser', analyser)
        monkeypatch.setattr(verify, 'fold_context', context)
        monkeypatch.setattr(verify, 'apply', apply)


@pytest.mark.asyncio
async def test_the_write_plans_under_the_item_locks_and_applies_one_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch, [_row(1, 'b1'), _row(2, 'b1')])

    written, skipped = await verify.write_verdicts(
        {2: [_verdict('b1', True)], 1: [_verdict('b1', False)]}, model='m', pack_stamp='p@1'
    )

    assert (written, skipped) == (2, 0)
    assert record.locked == [[1, 2]]
    (applied,) = record.applied
    assert applied['project'] == PROJECT
    assert applied['item_keys'] == [1, 2]
    (analyser,) = record.analysers
    assert (analyser['kind'], analyser['name'], analyser['params']) == (
        'vlm',
        'm',
        {'action': 'assist_verify', 'prompt_pack': 'p@1'},
    )


@pytest.mark.asyncio
async def test_a_box_a_person_rejected_during_the_call_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the fold holds the box as rejected under the lock, whatever the model saw
    record = _Record(monkeypatch, [_row(1, 'b1', 'rejected')])

    written, skipped = await verify.write_verdicts(
        {1: [_verdict('b1', True)]}, model='m', pack_stamp='p@1'
    )

    assert (written, skipped) == (0, 1)
    assert record.applied == []


@pytest.mark.asyncio
async def test_an_item_that_vanished_during_the_call_is_counted_and_nothing_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch, [_row(1, 'b1')])
    record.gone = {1}

    written, skipped = await verify.write_verdicts(
        {1: [_verdict('b1', True)]}, model='m', pack_stamp='p@1'
    )

    assert (written, skipped) == (0, 1)
    assert record.applied == []


# ---------------------------------------------------------------------------
# the chunk: which boxes are sent
# ---------------------------------------------------------------------------


class _Labeler:
    def __init__(self, answers: list[bool | None]) -> None:
        self.identity = SimpleNamespace(model='m', endpoint_ref='e')
        self.answers = list(answers)
        self.sent: list[str] = []

    async def verify_region(self, crop: Any) -> Any:
        self.sent.append(crop.crop_id)
        answer = self.answers.pop(0)
        if answer is None:
            return None
        return type('V', (), {'is_region': answer, 'confidence': 'high', 'reason': 'r'})()


class _ChunkWorld:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, rows: list[ItemBoxRow]) -> None:
        self.rows = rows
        self.written: list[dict[int, list[BoxVerdict]]] = []

        async def read_crops(ids: Any) -> dict[str, CropSource]:
            photo = PhotoSource(1, 'img', 'a/b.jpg', 1, '00', None, 10, 10)
            return {c: CropSource(photo, 1, BOX, None, None) for c in ids if c == 'c1'}

        async def read_item_boxes(keys: Any) -> dict[int, list[ItemBoxRow]]:
            return {1: self.rows}

        async def vlm_crop_jpegs(requests: Any) -> dict[str, bytes]:
            return {r.key: b'jpeg' for r in requests}

        async def write_verdicts(verdicts: Any, **_kw: Any) -> tuple[int, int]:
            self.written.append({k: list(v) for k, v in verdicts.items()})
            return sum(len(v) for v in verdicts.values()), 0

        monkeypatch.setattr(verify, 'read_crops', read_crops)
        monkeypatch.setattr(verify, 'read_item_boxes', read_item_boxes)
        monkeypatch.setattr(verify, 'vlm_crop_jpegs', vlm_crop_jpegs)
        monkeypatch.setattr(verify, 'derived_photo', lambda p: object())
        monkeypatch.setattr(verify, 'write_verdicts', write_verdicts)


@pytest.mark.asyncio
async def test_the_chunk_sends_only_open_boxes_and_counts_owned_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _ChunkWorld(
        monkeypatch,
        [
            _row(1, 'b1'),
            _row(1, 'b2', 'accepted'),
            _row(1, 'bh', seq=None),
            _row(1, 'bi', imported=True),
        ],
    )
    labeler = _Labeler([True, False])

    out = await verify.verify_chunk(labeler, ['c1'], box_ids=None, pack_stamp='p@1')

    assert labeler.sent == ['c1', 'c1']
    assert (out.verify_boxes, out.verify_accepted, out.verify_rejected) == (2, 1, 1)
    assert out.verify_locked == 2
    ((verdicts,),) = [list(w.values()) for w in world.written]
    assert [v.box_id for v in verdicts] == ['b1', 'b2']


@pytest.mark.asyncio
async def test_the_chunk_judges_only_the_named_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _ChunkWorld(monkeypatch, [_row(1, 'b1'), _row(1, 'b2'), _row(1, 'b3')])
    labeler = _Labeler([True])

    out = await verify.verify_chunk(labeler, ['c1'], box_ids={'c1': ['b2']}, pack_stamp='p@1')

    assert out.verify_boxes == 1
    assert [v.box_id for w in world.written for vs in w.values() for v in vs] == ['b2']


@pytest.mark.asyncio
async def test_a_box_with_no_answer_is_left_for_a_retry_not_written_as_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _ChunkWorld(monkeypatch, [_row(1, 'b1')])

    out = await verify.verify_chunk(_Labeler([None]), ['c1'], box_ids=None, pack_stamp='p@1')

    assert (out.failed, out.verify_boxes) == (1, 0)
    assert world.written == []
