"""The detect filter: what is dropped before anything is stored."""

from __future__ import annotations

from src.services.curation.ingest_policy import DetectFilter, apply_detect_filter
from src.services.curation.item_doc import DetectedItem


def _item(proposal: str, score: float = 0.9, size: float = 100.0) -> DetectedItem:
    return DetectedItem(bbox_pixel=(0, 0, size, size), score=score, proposal_name=proposal)


ITEMS = [
    _item('person', 0.9, 200),
    _item('car', 0.8, 100),
    _item('dog', 0.3, 20),
    _item('hot dog', 0.7, 50),
]


def _names(items: list[DetectedItem]) -> list[str | None]:
    return [i.proposal_name for i in items]


def test_default_filter_keeps_every_detection_unchanged() -> None:
    kept, dropped = apply_detect_filter(list(ITEMS), DetectFilter(), 1000, 1000)
    assert kept == ITEMS
    assert dropped == 0


def test_allow_list_by_name() -> None:
    kept, dropped = apply_detect_filter(
        list(ITEMS), DetectFilter(classes=['Hot_Dog', 'car']), 1000, 1000
    )
    assert _names(kept) == ['car', 'hot dog']
    assert dropped == 2


def test_deny_list_wins_over_allow_list() -> None:
    flt = DetectFilter(classes=['person', 'car'], exclude_classes=['person'])
    kept, _ = apply_detect_filter(list(ITEMS), flt, 1000, 1000)
    assert _names(kept) == ['car']


def test_confidence_area_and_cap() -> None:
    flt = DetectFilter(min_confidence=0.5, min_box_area_frac=0.003, max_per_image=2)
    kept, dropped = apply_detect_filter(list(ITEMS), flt, 1000, 1000)
    assert _names(kept) == ['person', 'car']  # dog: low conf; hot dog: 0.0025 area; cap is moot
    assert dropped == 2
    kept, _ = apply_detect_filter(list(ITEMS), DetectFilter(max_per_image=1), 1000, 1000)
    assert _names(kept) == ['person']


def test_kept_items_keep_their_original_order() -> None:
    kept, _ = apply_detect_filter(list(ITEMS), DetectFilter(max_per_image=3), 1000, 1000)
    assert _names(kept) == ['person', 'car', 'hot dog']


def _found(name: str, score: float, box: tuple[float, float, float, float]) -> DetectedItem:
    return DetectedItem(bbox_pixel=box, score=score, proposal_name=name)


BOX = (10.0, 20.0, 110.0, 220.0)


def test_one_box_answered_under_two_classes_is_one_object_with_the_best_class() -> None:
    items = [_found('truck', 0.4, BOX), _found('dog', 0.9, (0, 0, 5, 5)), _found('car', 0.6, BOX)]
    kept, dropped = apply_detect_filter(items, DetectFilter(), 1000, 1000)
    assert _names(kept) == ['dog', 'car']
    assert dropped == 0  # a second reading of a box is no detection the filter dropped


def test_boxes_equal_only_once_clamped_to_the_photo_are_one_object() -> None:
    items = [_found('bed', 0.7, (-3, -2, 1004, 1001)), _found('couch', 0.5, (-1, 0, 1000, 1009))]
    kept, _ = apply_detect_filter(items, DetectFilter(), 1000, 1000)
    assert _names(kept) == ['bed']


def test_the_class_filter_picks_among_the_readings_of_a_box_and_the_cap_counts_boxes() -> None:
    items = [_found('car', 0.9, BOX), _found('truck', 0.6, BOX), _found('dog', 0.5, (0, 0, 9, 9))]
    kept, dropped = apply_detect_filter(items, DetectFilter(exclude_classes=['car']), 1000, 1000)
    assert (_names(kept), dropped) == (['truck', 'dog'], 0)  # the box is kept, as a truck
    kept, dropped = apply_detect_filter(items, DetectFilter(max_per_image=2), 1000, 1000)
    assert (_names(kept), dropped) == (['car', 'dog'], 0)


def test_equal_boxes_of_two_detectors_stay_two_objects() -> None:
    later = _found('car', 0.5, BOX)
    later.det_source, later.box_detector = 1, 'later_a'
    kept, _ = apply_detect_filter([_found('car', 0.9, BOX), later], DetectFilter(), 1000, 1000)
    assert len(kept) == 2
