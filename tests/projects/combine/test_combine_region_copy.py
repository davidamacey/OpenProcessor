"""Where a region-class item goes in the target: the smallest parent that holds it, an accepted box
claim or a proposed row, the already-present and standalone branches (no database)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from src.domain.claim_builders import ItemView
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import BoxCreated, ItemDrawn
from src.services.projects.combine.region_copy import (
    Parent,
    RegionContext,
    parent_of,
    parent_of_seen,
    place_regions,
)

from .source_fakes import crop, item


CTX = RegionContext(job_id='job', source_slug='src', op_id='op-1', analyser_id=9)
WHEEL = (0.20, 0.20, 0.30, 0.30)


def _parent(n: int, bbox: tuple[float, ...], *, held: Any = (), **extra: Any) -> Parent:
    view = ItemView(crop(n), 5, 1, bbox)  # type: ignore[arg-type]
    return Parent(view, list(held), extra.pop('locked', False), extra.pop('region_seq', 0), **extra)


def _place(items: Any, parents: Any) -> Any:
    return place_regions(items, parents, photo_key=5, frame=1, image_id='i' * 32, ctx=CTX)


def test_the_parent_is_the_smallest_item_that_holds_the_box() -> None:
    big, small = _parent(1, (0, 0, 1, 1)), _parent(2, (0.1, 0.1, 0.5, 0.5))
    far = _parent(3, (0.6, 0.6, 0.9, 0.9))

    def frame(p: Parent) -> Any:
        return p.bbox

    def ident(p: Parent) -> str:
        return p.crop_id

    assert parent_of(WHEEL, [big, small, far], 0.9, frame=frame, ident=ident) is small
    assert parent_of(WHEEL, [far], 0.9, frame=frame, ident=ident) is None
    half = (0.05, 0.2, 0.15, 0.3)  # half of it sticks out of the small parent
    assert parent_of(half, [small], 0.9, frame=frame, ident=ident) is None
    assert parent_of(half, [small], 0.4, frame=frame, ident=ident) is small


def test_a_validated_item_is_an_accepted_box_claim_on_the_parent() -> None:
    parent = _parent(1, (0.1, 0.1, 0.5, 0.5), region_seq=3)
    plan = _place([item(10, cls='wheel', bbox=WHEEL, validated=True)], [parent])
    [claim] = plan.claims[crop(1)]
    assert (claim.actor_kind, claim.actor, claim.op_id) == (
        ActorKind.COMBINE,
        'combine:job:src',
        'op-1',
    )
    assert claim.kind is ClaimKind.BOX_CREATED
    assert claim.subject.box_id == 'b1'
    assert isinstance(claim.payload, BoxCreated)
    assert (claim.payload.state, claim.payload.region_seq, claim.payload.bbox) == (
        'accepted',
        3,
        WHEEL,
    )
    assert not plan.rows
    assert dict(plan.counts) == {'regions_attached': 1}


def test_an_unvalidated_item_is_a_proposed_row_under_the_combine_detector() -> None:
    parent = _parent(1, (0.1, 0.1, 0.5, 0.5), region_seq=2)
    plan = _place([item(10, cls='wheel', bbox=WHEEL)], [parent])
    assert not plan.claims
    [row] = plan.rows[crop(1)]
    assert row == {
        'box_id': 'b1', 'analyser_id': 9, 'region_seq': 2, 'bbox': list(WHEEL), 'state': 'proposed',
        'score': 1.0, 'detector': 'combine', 'detector_version': 'job', 'source': row['source'],
        'import_id': None,
    }  # fmt: skip
    assert row['source'] == 'import'


def test_box_ids_never_reuse_a_held_or_reserved_id_and_the_next_box_gets_the_next_id() -> None:
    held = [('b1', (0.0, 0.0, 0.05, 0.05))]
    parent = _parent(1, (0.1, 0.1, 0.9, 0.9), held=held, reserved=('b2',))
    plan = _place([item(10, bbox=WHEEL), item(11, bbox=(0.5, 0.5, 0.6, 0.6))], [parent])
    assert [r['box_id'] for r in plan.rows[crop(1)]] == ['b3', 'b4']


def test_a_box_the_parent_already_holds_is_counted_and_not_written() -> None:
    parent = _parent(1, (0.1, 0.1, 0.5, 0.5), held=[('b1', WHEEL)])
    plan = _place([item(10, bbox=WHEEL, validated=True)], [parent])
    assert (plan.claims, plan.rows, plan.standalone) == ({}, {}, [])
    assert dict(plan.counts) == {'regions_already_present': 1}


def test_two_items_of_one_place_attach_once() -> None:
    parent = _parent(1, (0.1, 0.1, 0.5, 0.5))
    plan = _place([item(10, bbox=WHEEL), item(11, bbox=WHEEL)], [parent])
    assert dict(plan.counts) == {'regions_attached': 1, 'regions_already_present': 1}


def test_a_validated_item_with_no_parent_is_a_standalone_item_with_an_accepted_box() -> None:
    plan = _place([item(10, cls='wheel', bbox=WHEEL, validated=True)], [])
    [standalone] = plan.standalone
    assert standalone.view.crop_id == crop(10)
    assert (standalone.view.photo_key, standalone.view.bbox) == (5, WHEEL)
    drawn, box = plan.claims[crop(10)]
    assert drawn.kind is ClaimKind.ITEM_DRAWN
    assert isinstance(drawn.payload, ItemDrawn)
    assert drawn.payload.standalone_region
    assert drawn.payload.origin is not None
    assert (drawn.payload.origin.project, drawn.payload.origin.crop_id) == ('src', crop(10))
    assert isinstance(box.payload, BoxCreated)
    assert (box.subject.box_id, box.payload.state) == ('b1', 'accepted')
    assert dict(plan.counts) == {'regions_standalone': 1}


def test_an_unvalidated_standalone_item_has_a_proposed_row_for_its_box() -> None:
    plan = _place([item(10, bbox=WHEEL)], [])
    [drawn] = plan.claims[crop(10)]
    assert drawn.kind is ClaimKind.ITEM_DRAWN
    [row] = plan.rows[crop(10)]
    assert (row['box_id'], row['state'], row['bbox']) == ('b1', 'proposed', list(WHEEL))


def test_a_locked_parent_takes_no_box_so_the_item_is_standalone() -> None:
    parent = _parent(1, (0.1, 0.1, 0.5, 0.5), locked=True)
    plan = _place([item(10, bbox=WHEEL)], [parent])
    assert [s.view.crop_id for s in plan.standalone] == [crop(10)]
    assert crop(1) not in plan.rows


def _seen(**state: Any) -> Any:
    fields = {
        'holdout': False, 'class_source': None, 'label_source': None, 'region_validated': False,
        'region_verifier': None, 'region_seen_seq': 4, **state,
    }  # fmt: skip
    boxes = fields.pop('boxes', [])
    inner = SimpleNamespace(**fields)
    return SimpleNamespace(
        view=ItemView(crop(1), 5, 1, (0.1, 0.1, 0.5, 0.5)),
        state=inner,
        fold=SimpleNamespace(state=inner, boxes=boxes),
    )


def test_a_persons_item_or_a_source_validated_region_set_locks_the_parent() -> None:
    assert not parent_of_seen(_seen(), source=None).locked
    assert not parent_of_seen(_seen(), source=item(1)).locked
    assert parent_of_seen(_seen(class_source='human'), source=None).locked
    assert parent_of_seen(_seen(holdout=True), source=None).locked
    drawn = SimpleNamespace(box_id='b1', bbox=WHEEL, source='human')
    assert parent_of_seen(_seen(boxes=[drawn]), source=None).locked
    validated = item(1, region_validated=True)
    assert parent_of_seen(_seen(), source=validated).locked
    complete = item(1, region_set_complete=True)
    assert parent_of_seen(_seen(), source=complete).locked


def test_a_parent_carries_its_boxes_and_generation_from_the_fold() -> None:
    box = SimpleNamespace(box_id='b2', bbox=WHEEL, source='detector')
    parent = parent_of_seen(_seen(boxes=[box]), source=None, reserved=['b3'])
    assert parent.held == [('b2', WHEEL)]
    assert (parent.region_seq, parent.reserved) == (4, ('b3',))
