"""The ``updated_at`` rule of the fold (15a section 2.4): it moves only with an act a person sees.

``item_state.updated_at`` sits in indexes X1 and X2, so a write that moves it is never HOT and reorders
"Recently updated". A result row (a re-detect, a VLM opinion, a region-worker pass) is machine churn
and must not move it; a claim, the record of an act, does.
"""

from __future__ import annotations

from src.domain import claim_builders as cb
from src.domain.results import RegionResult
from tests.domain.fold_support import CROP, PHOTO, VIEW, Log, detection, folded, inputs, opinion, t


def test_an_item_with_no_claim_was_last_updated_when_it_was_made() -> None:
    state = folded(inputs()).state
    assert state.updated_at == t(0) == state.created_at


def test_a_redetect_a_vlm_opinion_and_a_region_pass_do_not_move_it() -> None:
    quiet = folded(inputs()).state.updated_at
    churned = folded(
        inputs(
            detections=[detection(at=0), detection(at=500, analyser_id=2)],
            opinions=[opinion('vlm', 'car', at=600, confidence_cat='high')],
            region=RegionResult(status='detected', detected_at=t(700)),
        )
    ).state.updated_at
    assert churned == quiet == t(0)


def test_a_claim_moves_it_to_the_time_of_the_claim() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'))
    state = folded(inputs(log.claims)).state
    assert state.updated_at == log.claims[-1].at
    assert state.updated_at > state.created_at


def test_a_later_machine_write_after_a_claim_leaves_the_claims_time() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'))
    claim_time = log.claims[-1].at
    later = folded(
        inputs(log.claims, detections=[detection(at=0), detection(at=9_000, analyser_id=2)])
    ).state
    assert later.updated_at == claim_time


def test_an_undo_is_an_act_too() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'))
    log.add([cb.withdraw(log.claims[0].claim_id, VIEW, op_id='undo')])
    assert folded(inputs(log.claims)).state.updated_at == log.claims[-1].at


def test_it_is_never_earlier_than_the_items_creation() -> None:
    from src.domain.results import ItemRow

    item = ItemRow(crop_id=CROP, photo_key=PHOTO, created_at=t(1_000))
    assert folded(inputs(item=item)).state.updated_at == t(1_000)
