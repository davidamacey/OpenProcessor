"""``region_label_source``: who set the item's region boxes. A person's box or verdict is
``human``; an item no one edited has none (``item_state.region_label_source IS NOT NULL`` is the
"a person labeled the region" filter of the training candidates)."""

from __future__ import annotations

from src.domain import claim_builders_region as cbr
from src.domain.region_boxes import RegionBox
from src.domain.region_edit_rules import BoxEdit
from tests.domain.fold_support import VIEW, Log, folded, inputs


def test_an_item_no_one_edited_has_no_region_label_source() -> None:
    assert folded(inputs([])).state.region_label_source is None


def test_a_box_a_person_drew_is_a_human_region_label() -> None:
    log = Log()
    log.add(
        cbr.put_regions(
            VIEW, [], [BoxEdit(bbox=(0.2, 0.2, 0.3, 0.3))], box_seq=0, region_seq=0, op_id='b'
        ).drafts
    )
    assert folded(inputs(log.claims)).state.region_label_source == 'human'


def test_a_verdict_a_person_gave_is_a_human_region_label() -> None:
    log = Log()
    shown = [RegionBox('b1', (0.1, 0.1, 0.2, 0.2), 'proposed')]
    log.add(
        cbr.set_region_status(
            VIEW, shown, 'no_region_visible', box_seq=0, region_seq=0, op_id='v'
        ).drafts
    )
    assert folded(inputs(log.claims)).state.region_label_source == 'human'
