"""The detector outputs of the fold: ``detector_class_name``, ``detector_confidence``, ``vlm_confidence``,
``vlm_class_empty`` and ``detector_analyser_id`` (15a section 2.4; chapter 2 interface, section 10.9).

``detector_analyser_id`` is the analyser of the item's newest ``detector`` detection while the item's box
is a detector's; it is what the served box detector and the training-set choice read.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from src.domain import (
    claim_builders as cb,
    claim_builders_import as cbi,
    claim_builders_region as cbr,
)
from tests.domain.fold_support import BOX, PRIMARY, VIEW, Log, detection, folded, inputs, opinion


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim
    from src.domain.results import DetectionResult

MOVED = (0.20, 0.20, 0.60, 0.60)


def analyser(*detections: DetectionResult, claims: Sequence[Claim] = ()) -> int | None:
    return folded(inputs(claims, detections=detections)).state.detector_analyser_id


# ---- the new outputs --------------------------------------------------------------------------------


def test_the_detector_outputs_are_the_class_and_confidence_of_the_detection_that_gives_the_box() -> (
    None
):
    det = dataclasses.replace(detection(class_name='truck'), confidence=0.83)
    state = folded(inputs(detections=[det])).state
    assert (state.detector_class_name, state.detector_confidence) == ('truck', 0.83)


def test_the_newest_detector_row_gives_them() -> None:
    old = dataclasses.replace(detection(class_name='car', at=0), confidence=0.5)
    new = dataclasses.replace(detection(class_name='bus', at=9, analyser_id=2), confidence=0.9)
    state = folded(inputs(detections=[old, new])).state
    assert (state.detector_class_name, state.detector_confidence) == ('bus', 0.9)


def test_an_open_vocabulary_only_item_still_names_the_class_its_box_came_with() -> None:
    state = folded(inputs(detections=[detection(kind='open_vocab', class_name='sign')])).state
    assert state.detector_class_name == 'sign'


def test_the_vlm_outputs_follow_the_live_vlm_opinion() -> None:
    low = folded(inputs(opinions=[opinion('vlm', 'car', confidence_cat='low')])).state
    assert (low.vlm_confidence, low.vlm_class_empty) == ('low', False)
    empty = folded(inputs(opinions=[opinion('vlm', None, outcome='empty')])).state
    assert (empty.vlm_confidence, empty.vlm_class_empty) == (None, True)
    none = folded(inputs()).state
    assert (none.vlm_confidence, none.vlm_class_empty) == (None, False)


def test_another_sources_opinion_is_not_the_vlms() -> None:
    state = folded(inputs(opinions=[opinion('classifier', 'car', confidence_cat='low')])).state
    assert state.vlm_confidence is None


# ---- detector_analyser_id ---------------------------------------------------------------------------


def test_the_column_is_the_newest_detector_rows_analyser() -> None:
    assert analyser(detection(at=0, analyser_id=1), detection(at=5, analyser_id=2)) == 2
    assert analyser(detection(at=5, analyser_id=2), detection(at=0, analyser_id=1)) == 2


def test_a_redetect_with_a_newer_version_moves_it() -> None:
    first = detection(at=0, analyser_id=1)
    assert analyser(first) == 1
    assert analyser(first, detection(at=100, analyser_id=3)) == 3


def test_a_persons_move_makes_it_none() -> None:
    log = Log()
    log.add(cbr.set_geometry(VIEW, MOVED, region_seq=0, op_id='o'))
    assert analyser(detection(analyser_id=1), claims=log.claims) is None


def test_a_persons_drawn_object_has_no_detector() -> None:
    log = Log()
    log.add(cbr.draw_object(VIEW, class_name='car', class_id_hint=1, request_id='r', op_id='o'))
    assert analyser(claims=log.claims) is None


def test_an_imports_box_makes_it_none() -> None:
    log = Log()
    log.add(cbi.import_item(VIEW, import_id='i1', class_name='car', class_id_hint=1, op_id='o'))
    assert analyser(claims=log.claims) is None


def test_an_open_vocabulary_only_item_has_none() -> None:
    assert analyser(detection(kind='open_vocab', analyser_id=9)) is None


def test_an_open_vocabulary_row_does_not_displace_the_detector_row() -> None:
    assert (
        analyser(detection(at=0, analyser_id=1), detection(at=50, kind='open_vocab', analyser_id=9))
        == 1
    )


def test_two_detectors_equal_boxes_on_two_items_give_two_values() -> None:
    first = folded(inputs(detections=[detection(analyser_id=1)])).state
    second = folded(inputs(detections=[detection(analyser_id=2)])).state
    assert first.bbox == second.bbox == BOX
    assert (first.detector_analyser_id, second.detector_analyser_id) == (1, 2)


def test_a_label_locked_item_follows_the_newest_detector_row_not_its_pinned_box() -> None:
    """A label pins the box the person saw (an older version's), but the object now comes from the
    newest detector row, so the column is that row's analyser."""
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'))
    older = detection(at=0, analyser_id=1)
    newer = detection(at=500, analyser_id=2, bbox=MOVED)
    state = folded(inputs(log.claims, detections=[older, newer])).state
    assert state.geometry_pinned
    assert state.bbox == BOX  # the pinned box, not the newer detection's
    assert state.detector_analyser_id == 2


def test_the_column_does_not_move_on_a_label_write() -> None:
    before = folded(inputs(detections=[detection(analyser_id=4)])).state
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'))
    after = folded(inputs(log.claims, detections=[detection(analyser_id=4)])).state
    assert before.detector_analyser_id == after.detector_analyser_id == 4


def test_the_primary_detectors_name_does_not_matter_only_the_row_kind() -> None:
    assert PRIMARY  # the analyser kind decides, never the name
    assert analyser(dataclasses.replace(detection(analyser_id=5), analyser_name='other')) == 5
