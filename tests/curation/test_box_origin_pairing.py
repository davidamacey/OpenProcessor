"""A detection is paired with a stored object only of the SAME detector (``INTERFACE.md`` section
8, "One pairing rule"). An object with no origin pairs with any; an object of a detector that is
not in the run's list is never deleted as stale."""

from __future__ import annotations

from typing import Any

import pytest

from curation.query_fakes import QueryFakeOpenSearch
from src.services.curation import repair_match
from src.services.curation.proposal_merge import ExistingItem, Proposal, merge_item_proposals
from src.services.curation.repair_match import plan_repair


BOX = (0.1, 0.1, 0.5, 0.5)
A = ('det-a', '1')
B = ('det-b', '1')


def _item(cid: str, origin: tuple[str, str] | None, *, locked: bool = False) -> ExistingItem:
    name, version = origin or (None, None)
    return ExistingItem(
        crop_id=cid,
        bbox_norm=BOX,
        class_name='car',
        locked=locked,
        box_detector=name,
        box_detector_version=version,
    )


def _prop(origin: tuple[str, str] | None, score: float = 0.9) -> Proposal:
    name, version = origin or (None, None)
    return Proposal(
        bbox_norm=BOX,
        class_id=0,
        class_name='car',
        score=score,
        box_detector=name,
        box_detector_version=version,
    )


def test_a_proposal_pairs_with_its_own_detectors_item_not_with_anothers_equal_box() -> None:
    plan = merge_item_proposals([_item('b', B)], [_prop(A)])
    assert plan.refreshed == []
    assert plan.created == [_prop(A)]


def test_a_proposal_pairs_with_the_item_of_its_detector_when_another_has_the_same_box() -> None:
    plan = merge_item_proposals([_item('a', A), _item('b', B)], [_prop(A)])
    assert plan.refreshed == [('a', _prop(A))]


def test_a_version_is_part_of_the_detector() -> None:
    plan = merge_item_proposals([_item('a', A)], [_prop(('det-a', '2'))])
    assert plan.refreshed == []
    assert plan.created == [_prop(('det-a', '2'))]


def test_an_item_with_no_origin_pairs_with_a_proposal_of_any_detector() -> None:
    assert merge_item_proposals([_item('x', None)], [_prop(A)]).refreshed == [('x', _prop(A))]
    assert merge_item_proposals([_item('x', None)], [_prop(B)]).refreshed == [('x', _prop(B))]


def test_a_proposal_with_no_origin_pairs_with_an_item_of_any_detector() -> None:
    assert merge_item_proposals([_item('a', A)], [_prop(None)]).refreshed == [('a', _prop(None))]


def test_a_locked_item_of_another_detector_is_not_merged_into_and_a_new_item_is_created() -> None:
    plan = merge_item_proposals([_item('b', B, locked=True)], [_prop(A)])
    assert plan.merged_into_locked == []
    assert plan.created == [_prop(A)]


def test_a_redetect_with_two_detectors_refreshes_both_items_and_deletes_neither() -> None:
    plan = merge_item_proposals(
        [_item('a', A), _item('b', B)],
        [_prop(A), _prop(B)],
        remove_stale=True,
        detectors=[A, B],
    )
    assert sorted(cid for cid, _ in plan.refreshed) == ['a', 'b']
    assert plan.removed == []
    assert plan.created == []


def test_an_item_of_a_detector_that_ran_and_found_nothing_is_stale() -> None:
    plan = merge_item_proposals(
        [_item('a', A), _item('b', B)], [_prop(A)], remove_stale=True, detectors=[A, B]
    )
    assert plan.removed == ['b']


def test_an_unlocked_item_of_a_detector_outside_the_runs_list_survives() -> None:
    plan = merge_item_proposals(
        [_item('a', A), _item('gone', B)], [_prop(A)], remove_stale=True, detectors=[A]
    )
    assert plan.removed == []


def test_an_item_without_origin_is_stale_as_before_whatever_the_list() -> None:
    plan = merge_item_proposals([_item('x', None)], [], remove_stale=True, detectors=[A])
    assert plan.removed == ['x']


def test_without_a_list_every_unmatched_unlocked_item_is_stale_as_today() -> None:
    plan = merge_item_proposals([_item('b', B)], [], remove_stale=True)
    assert plan.removed == ['b']


def test_a_locked_item_is_never_removed_whatever_its_detector() -> None:
    plan = merge_item_proposals([_item('b', B, locked=True)], [], remove_stale=True, detectors=[A])
    assert plan.removed == []


# ---------------------------------------------------------------- the repair of a failed ingest

INDEX = 'items'


def _stored(**fields: Any) -> dict[str, Any]:
    return {'image_id': 'img', 'bbox_norm': list(BOX), 'class_name': 'car', **fields}


def _crop_doc(origin: tuple[str, str] | None, cid: str) -> dict[str, Any]:
    name, version = origin or (None, None)
    doc: dict[str, Any] = {'crop_id': cid, 'bbox_norm': list(BOX), 'class_name': 'car'}
    if name:
        doc.update(box_detector=name, box_detector_version=version)
    return doc


@pytest.mark.asyncio
async def test_a_repair_creates_the_detection_of_a_detector_whose_item_is_missing() -> None:
    fake = QueryFakeOpenSearch(
        {INDEX: {'a': _stored(box_detector='det-a', box_detector_version='1')}}
    )
    plan = await plan_repair(fake, INDEX, 'img', ['a'], [_crop_doc(A, 'a'), _crop_doc(B, 'b')])
    assert [d['crop_id'] for d in plan.to_create] == ['b']


@pytest.mark.asyncio
async def test_a_repair_skips_a_detection_an_item_without_origin_stands_for() -> None:
    fake = QueryFakeOpenSearch({INDEX: {'x': _stored()}})
    plan = await plan_repair(fake, INDEX, 'img', ['x'], [_crop_doc(B, 'b')])
    assert plan.to_create == []


def test_the_repair_reads_the_origin_of_the_stored_items() -> None:
    assert {'box_detector', 'box_detector_version'} <= set(repair_match._includes())


# ---------------------------------------------------------------- the import's propose mode


def _detection(origin: tuple[str, str]) -> Any:
    from src.services.curation.item_doc import DetectedItem

    return DetectedItem(
        (10, 10, 50, 50),
        0.9,
        class_name='car',
        box_detector=origin[0],
        box_detector_version=origin[1],
    )


def test_the_propose_mode_pairs_a_detection_with_the_stored_item_of_its_detector_only() -> None:
    from src.services.curation.dataset_import.proposals import plan_proposals

    stored = [
        {
            'crop_id': 'b',
            'bbox_norm': [0.1, 0.1, 0.5, 0.5],
            'class_name': 'car',
            'box_detector': 'det-b',
            'box_detector_version': '1',
        }
    ]
    plan, created = plan_proposals(
        stored, [_detection(A)], width=100, height=100, on_negative_frame=False
    )
    assert plan.refreshed == []
    assert len(created) == 1
    plan, created = plan_proposals(
        stored, [_detection(B)], width=100, height=100, on_negative_frame=False
    )
    assert [cid for cid, _ in plan.refreshed] == ['b']
    assert created == []
