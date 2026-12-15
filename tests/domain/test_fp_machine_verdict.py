"""The auto false-positive pull is a machine verdict (lane S6a, ruling 7): the fold puts every claim of
a person above it, so the pull never turns a box a person accepted into a false positive, and a box
nobody judged is a false positive."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fold_support import BOX, VIEW, Log, folded, inputs, machine_box

from src.domain import claim_builders_region as cbr
from src.domain.region_boxes import RegionBox


if TYPE_CHECKING:
    from src.domain.fold_state import ItemFold


def _state_of(fold: ItemFold, box_id: str) -> str:
    (box,) = [b for b in fold.boxes if b.box_id == box_id]
    return box.state


def _person_accepts_the_proposed_box() -> Log:
    log = Log()
    shown = [RegionBox(box_id='b1', bbox_norm=BOX, state='proposed')]
    write = cbr.batch_box_state(VIEW, shown, ['b1'], 'accepted', box_seq=1, region_seq=1, op_id='o')
    log.add(write.drafts)
    return log


def test_a_machine_false_positive_row_is_the_boxes_state_when_nobody_judged_it() -> None:
    fold = folded(inputs([], boxes=[machine_box('b1', BOX, state='false_positive')]))

    assert _state_of(fold, 'b1') == 'false_positive'


def test_a_person_s_accepted_box_stays_accepted_when_the_pull_writes_false_positive() -> None:
    log = _person_accepts_the_proposed_box()

    before = folded(inputs(log.claims, boxes=[machine_box('b1', BOX, state='proposed')]))
    after = folded(inputs(log.claims, boxes=[machine_box('b1', BOX, state='false_positive')]))

    assert _state_of(before, 'b1') == 'accepted'
    assert _state_of(after, 'b1') == 'accepted'
    assert after.state.region_status == before.state.region_status


def test_a_person_s_rejection_also_outranks_the_pull() -> None:
    log = Log()
    shown = [RegionBox(box_id='b1', bbox_norm=BOX, state='proposed')]
    log.add(
        cbr.batch_box_state(
            VIEW, shown, ['b1'], 'rejected', box_seq=1, region_seq=1, op_id='o'
        ).drafts
    )

    fold = folded(inputs(log.claims, boxes=[machine_box('b1', BOX, state='false_positive')]))

    assert _state_of(fold, 'b1') == 'rejected'
