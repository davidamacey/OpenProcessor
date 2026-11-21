"""``item_state.geometry_revision`` counts only what changes the item's box (15a section 4.3, layer 6).

It is the editor's optimistic token ("someone drew, moved or undid this box") and nothing else: a
label, a holdout freeze, an exclusion or a region box edit pins the box where it is and leaves the
crop's pixels alone, so none of them may make an editor read stale.
"""

from __future__ import annotations

from src.domain import claim_builders as cb, claim_builders_region as cbr
from src.domain.claim_kinds import ClaimKind
from src.domain.region_boxes import RegionBox
from src.domain.results import ItemRow
from tests.domain.fold_support import CROP, PHOTO, VIEW, Log, folded, inputs, t


MOVED = (0.2, 0.2, 0.6, 0.6)


def _revision(log: Log, **extra: object) -> int:
    return folded(inputs(log.claims, **extra)).state.geometry_revision  # type: ignore[arg-type]


def test_a_label_does_not_raise_it_and_a_move_does() -> None:
    log = Log()
    assert _revision(log) == 0
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    assert _revision(log) == 0
    log.add(cbr.set_geometry(VIEW, MOVED, region_seq=0, op_id='m'))
    assert _revision(log) == 1


def test_a_freeze_an_exclusion_and_a_region_edit_leave_it_alone() -> None:
    log = Log()
    log.add(cb.holdout_freeze(VIEW, freeze_id='f', machine_class=None, op_id='f'))
    log.add(cb.exclude(VIEW, reason='not_an_object', op_id='x'))
    shown = [RegionBox(box_id='b1', bbox_norm=(0.2, 0.2, 0.3, 0.3), state='proposed')]
    log.add(
        cbr.patch_box(
            VIEW, shown, 'b1', state='accepted', box_seq=1, region_seq=0, op_id='r'
        ).drafts
    )
    assert _revision(log) == 0


def test_a_withdrawn_label_does_not_raise_it_and_a_withdrawn_move_does() -> None:
    log = Log()
    (label,) = log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    log.add([cb.withdraw(label.claim_id, VIEW, op_id='u1')])
    assert _revision(log) == 0
    (move,) = log.add(cbr.set_geometry(VIEW, MOVED, region_seq=0, op_id='m'))
    assert _revision(log) == 1
    log.add([cb.withdraw(move.claim_id, VIEW, op_id='u2')])
    assert _revision(log) == 2, 'an undo of a move is a change a stale editor must see'


def test_a_drawn_item_with_a_class_is_revision_one() -> None:
    log = Log()
    drafts = cbr.draw_object(VIEW, class_name='car', class_id_hint=1, request_id='r', op_id='d')
    assert [d.kind for d in drafts][:2] == [ClaimKind.ITEM_DRAWN, ClaimKind.CLASS_SET]
    log.add(drafts)
    assert _revision(log) == 1


def test_a_machine_result_write_still_counts_through_the_sequence() -> None:
    log = Log()
    item = ItemRow(crop_id=CROP, photo_key=PHOTO, created_at=t(0), geometry_seq=2)
    assert _revision(log, item=item) == 2
