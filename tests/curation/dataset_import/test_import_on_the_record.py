"""What an import builds for the record, without a database: the class act of an item, the region
act of a parent, the per-chunk near-duplicate enqueue and the existing-item shape the merge reads.
The writes themselves are tests/db/test_import_record.py (pending the wave run)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.claim_builders import ItemView
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import ClassSet, HoldoutFrozen
from src.services.curation.dataset_import import chunk
from src.services.curation.dataset_import.holdout_record import freeze_act
from src.services.curation.dataset_import.image_plan import new_items
from src.services.curation.dataset_import.item_labels import label_act
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.curation.dataset_import.proposals import existing_items
from src.services.curation.dataset_import.record_write import Freezing, ImageRecordWrite, _builder
from src.services.curation.dataset_import.region_labels import region_write
from src.services.curation.dataset_import.scan import LabelBox, ScanEntry
from src.services.curation.item_doc import DetectedItem
from src.services.record.human import Seen
from tests._fake_args import fake_as
from tests.domain import fold_support


IMPORT = '0191d5a0-0000-7000-8000-000000000001'
CAR = MapTarget(kind='item', class_id=0, class_name='car')
BOX = (0.1, 0.1, 0.5, 0.5)
VIEW = ItemView(crop_id='c1', photo_key=1, frame=1, bbox=BOX)


def _ctx(trust: str = 'validated') -> Any:
    return SimpleNamespace(import_id=IMPORT, options=SimpleNamespace(label_trust=trust))


def _seen(boxes: tuple[Any, ...] = (), **state: Any) -> Any:
    fields = {
        'holdout': False,
        'class_validated': False,
        'class_source': None,
        'label_source': None,
        'region_validated': False,
        'region_verifier': None,
        'region_seen_seq': 0,
    }
    return SimpleNamespace(
        key=7,
        view=VIEW,
        state=SimpleNamespace(**{**fields, **state}),
        fold=SimpleNamespace(boxes=boxes),
    )


def test_a_validated_label_is_a_class_claim_of_the_import_actor() -> None:
    act = label_act(_ctx(), _seen(), CAR, op_id='op', analyser_id=3)
    [claim] = act.claims
    assert (claim.kind, claim.actor_kind) == (ClaimKind.CLASS_SET, ActorKind.IMPORT)
    assert claim.actor == f'import:{IMPORT}'
    assert isinstance(claim.payload, ClassSet)
    assert claim.payload.class_name == 'car'  # the name, never an index
    assert act.classified is not None
    assert act.classified['class_name'] == 'car'


def test_a_frozen_holdout_item_is_never_given_a_label() -> None:
    assert label_act(_ctx(), _seen(holdout=True), CAR, op_id='op', analyser_id=3).empty
    assert label_act(_ctx('suggestion'), _seen(holdout=True), CAR, op_id='op', analyser_id=3).empty


def test_a_suggestion_is_an_opinion_row_that_carries_the_import() -> None:
    act = label_act(_ctx('suggestion'), _seen(), CAR, op_id='op', analyser_id=3)
    assert not act.claims
    [write] = act.results
    [row] = write.rows
    assert (write.table, row['source'], row['class_name']) == (
        'class_opinions',
        'import_suggestion',
        'car',
    )
    assert str(row['import_id']) == IMPORT


@pytest.mark.parametrize('state', [{'class_validated': True}, {'class_source': 'human'}])
def test_a_suggestion_is_never_written_over_a_validated_or_human_class(
    state: dict[str, Any],
) -> None:
    assert label_act(_ctx('suggestion'), _seen(**state), CAR, op_id='op', analyser_id=3).empty


def _written(ctx: Any, seen: Any, boxes: list[LabelBox], **kwargs: Any) -> Any:
    return region_write(ctx, seen, boxes, op_id='op', analyser_id=3, negative=False, **kwargs)


WHEEL = LabelBox('wheel', (0.2, 0.2, 0.25, 0.25))


def test_a_validated_region_box_is_a_box_claim_of_the_import() -> None:
    written = _written(_ctx(), _seen(), [WHEEL])
    [claim] = written.act.claims
    assert (claim.kind, claim.actor_kind) == (ClaimKind.BOX_CREATED, ActorKind.IMPORT)
    assert written.boxes == [
        {'box_id': 'b1', 'bbox_norm': list(WHEEL.bbox_norm), 'state': 'accepted'}
    ]


def test_a_suggested_region_box_is_a_proposed_row_with_the_import_id() -> None:
    written = _written(_ctx('suggestion'), _seen(), [WHEEL])
    assert not written.act.claims
    [write] = written.act.results
    [row] = write.rows
    assert (write.table, row['state'], row['source']) == ('region_boxes', 'proposed', 'import')
    assert str(row['import_id']) == IMPORT  # the worker's poll reads import_id IS NULL only


@pytest.mark.parametrize(
    'state',
    [
        {'holdout': True},
        {'class_source': 'human'},
        {'region_validated': True, 'region_verifier': 'human'},
    ],
)
def test_a_parent_a_person_owns_gets_no_region_box(state: dict[str, Any]) -> None:
    written = _written(_ctx(), _seen(**state), [WHEEL])
    assert written.locked
    assert written.act.empty


def test_a_box_the_item_already_holds_is_not_written_again() -> None:
    held = SimpleNamespace(box_id='b1', bbox=WHEEL.bbox_norm, source='import')
    assert _written(_ctx(), _seen((held,)), [WHEEL]).act.empty


def test_a_human_box_locks_the_parent() -> None:
    held = SimpleNamespace(box_id='b1', bbox=(0.6, 0.6, 0.7, 0.7), source='human')
    assert _written(_ctx(), _seen((held,)), [WHEEL]).locked


def test_a_standalone_item_gets_its_own_box_as_b1() -> None:
    written = _written(_ctx(), _seen(), [], standalone=True)
    assert [b['box_id'] for b in written.boxes] == ['b1']
    assert written.boxes[0]['bbox_norm'] == list(BOX)


def test_a_reviewed_negative_is_a_verdict_claim_only_without_boxes() -> None:
    ctx = _ctx()
    negative = region_write(ctx, _seen(), [], op_id='op', analyser_id=3, negative=True)
    [claim] = negative.act.claims
    assert claim.kind is ClaimKind.REGION_STATUS_SET
    held = SimpleNamespace(box_id='b1', bbox=WHEEL.bbox_norm, source='import')
    assert region_write(ctx, _seen((held,)), [], op_id='op', analyser_id=3, negative=True).act.empty


def test_the_merge_reads_the_lock_and_the_detectors_box_of_an_existing_item() -> None:
    [existing] = existing_items(
        [
            {
                'crop_id': 'c1',
                'bbox_norm': BOX,
                'class_name': 'car',
                'locked': True,
                'detector_bbox_norm': (0.0, 0.0, 0.4, 0.4),
            }
        ]
    )
    assert existing.locked
    assert existing.detector_bbox_norm == (0.0, 0.0, 0.4, 0.4)


@pytest.mark.asyncio
async def test_the_near_duplicate_enqueue_is_one_call_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    async def enqueue(ids: list[str]) -> None:
        calls.append(ids)

    async def load(_ctx: Any, entry: Any) -> Any:
        content = SimpleNamespace(sha256=entry.rel_path)
        return SimpleNamespace(content=content), entry.rel_path

    async def one(ctx: Any, entry: Any, _photo: Any, _prior: Any) -> Any:
        ctx.added_to_existing.add(entry.rel_path)
        return SimpleNamespace(add=None)

    ctx: Any = SimpleNamespace(
        source_format='yolo',
        added_to_existing=set(),
        enqueue_pending=enqueue,
        stem_resolutions={},
    )
    monkeypatch.setattr(chunk, '_import_one', one)
    monkeypatch.setattr(chunk, 'load_photo', load)
    monkeypatch.setattr(chunk, 'ImportReport', lambda: SimpleNamespace(add=lambda _r: None))
    entries: Any = [SimpleNamespace(rel_path=n, source_stem=n) for n in ('img-b', 'img-a')]
    await chunk.import_chunk(ctx, entries, {})
    assert calls == [['img-a', 'img-b']]
    await chunk.import_chunk(ctx, [], {})
    assert len(calls) == 1  # nothing added to an existing photo: nothing enqueued


@pytest.mark.parametrize(
    ('label_locked', 'geometry_locked', 'locked'),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_an_item_with_a_locked_class_or_a_locked_box_is_locked_for_the_merge(
    label_locked: bool, geometry_locked: bool, locked: bool
) -> None:
    from src.services.curation.dataset_import.record_write import plain

    state = SimpleNamespace(
        crop_id='c1',
        bbox=BOX,
        class_id=0,
        class_name='car',
        class_source='human',
        label_source='human',
        holdout=True,
        excluded=False,
        import_ids=('i1',),
        label_locked=label_locked,
        geometry_locked=geometry_locked,
    )
    doc = plain(fake_as(Seen, SimpleNamespace(state=state, view=SimpleNamespace(machine_bbox=BOX))))
    assert doc['locked'] is locked
    assert doc['test_holdout'] is True
    assert doc['class_name'] == 'car'  # the name, never an index


def _frozen_ctx(freeze_test: bool) -> Any:
    return SimpleNamespace(import_id=IMPORT, freeze_test=freeze_test)


def _plan(crop_id: str, action: str) -> Any:
    return SimpleNamespace(crop_id=crop_id, action=action)


@pytest.mark.parametrize(
    ('freeze_test', 'split', 'held'),
    [(True, 'test', True), (True, 'val', False), (False, 'test', False)],
)
def test_only_the_test_frames_of_a_frozen_split_are_held_out(
    freeze_test: bool, split: str, held: bool
) -> None:
    plans = [_plan('made', 'created'), _plan('changed', 'updated'), _plan('same', 'noop')]
    plans.append(_plan('person', 'locked_conflict'))
    frozen = chunk._frozen_ids(
        _frozen_ctx(freeze_test),
        fake_as(ScanEntry, SimpleNamespace(split=split)),
        plans,
        ['region', 'parent', 'proposal'],
    )
    expected = {'made', 'changed', 'region', 'parent', 'proposal'}
    assert frozen == (expected if held else frozenset())  # noop and locked items stay as they are


def _machine_inputs() -> Any:
    shown = fold_support.opinion('classifier', 'car', outcome='model', confidence=0.9)
    return fold_support.inputs(detections=[], opinions=[shown])


def _freezing_seen(holdout: bool) -> Any:
    return SimpleNamespace(
        key=7,
        view=fold_support.VIEW,
        state=SimpleNamespace(holdout=holdout),
        inputs=_machine_inputs(),
    )


def test_the_import_freeze_records_the_machine_class_the_item_shows() -> None:
    act = freeze_act(
        _frozen_ctx(True),
        _freezing_seen(False),
        op_id='op',
        registry=fold_support.REGISTRY,
        settings=fold_support.SETTINGS,
    )
    [claim] = act.claims
    assert (claim.kind, claim.actor_kind, claim.actor) == (
        ClaimKind.HOLDOUT_FROZEN,
        ActorKind.IMPORT,
        f'import:{IMPORT}',
    )
    assert isinstance(claim.payload, HoldoutFrozen)
    assert claim.payload.machine_class is not None
    assert claim.payload.machine_class.class_name == 'car'  # by name, never an index


def test_an_item_already_held_out_is_not_frozen_again() -> None:
    act = freeze_act(
        _frozen_ctx(True),
        _freezing_seen(True),
        op_id='op',
        registry=fold_support.REGISTRY,
        settings=fold_support.SETTINGS,
    )
    assert act.empty


def test_the_freeze_comes_after_the_label_in_one_act() -> None:
    ctx = _frozen_ctx(True)
    ctx.options = SimpleNamespace(label_trust='validated')
    freezing = Freezing(frozenset({'c1'}), fold_support.REGISTRY, fold_support.SETTINGS)
    seen = _freezing_seen(False)
    build = _builder(ctx, 'op', 3, {'c1': CAR}, {}, ImageRecordWrite(), freezing)
    kinds = [c.kind for c in build(seen).claims]
    assert kinds == [ClaimKind.CLASS_SET, ClaimKind.HOLDOUT_FROZEN]  # the fold orders by claim id


def _detection(name: str) -> DetectedItem:
    return DetectedItem(
        bbox_pixel=(1.0, 1.0, 5.0, 5.0), score=0.9, class_name=name, box_detector='yolo'
    )


def test_the_machine_items_of_a_propose_import_are_tagged_and_the_labelled_ones_are_not() -> None:
    parent, proposal = _detection('car'), _detection('bus')
    plan: Any = SimpleNamespace(
        detect_parents=[parent],
        created_detections=[parent, proposal],
        plans=[],
        attach=SimpleNamespace(standalone=[]),
    )
    image: Any = SimpleNamespace(width=100, height=100)
    new = new_items(_ctx(), plan, image)
    assert [d.extra_fields.get('proposed_by_import') for d in new.parents] == [IMPORT]
    assert [d.extra_fields.get('proposed_by_import') for d in new.machine] == [IMPORT]
    assert not new.labeled
    assert not new.standalone
