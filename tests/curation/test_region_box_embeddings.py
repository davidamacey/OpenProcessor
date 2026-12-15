"""Which boxes still need a vector: the embeddable ones with no stored entry computed from their present geometry.

``region_box_embeddings`` is a sibling nested list keyed by ``box_id``; the entry records the geometry the vector
was computed from, so a box a human moved is recognised as stale and an entry whose box is gone is ignored.
"""

from __future__ import annotations

from typing import Any

from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.services.curation.region_box_embeddings import missing_boxes


def _box(box_id: str, state: str = 'accepted', x: float = 0.1) -> RegionBox:
    return RegionBox(box_id=box_id, bbox_norm=(x, 0.1, x + 0.2, 0.4), state=state)


def _entry(box: RegionBox, *, vector: bool = True) -> dict[str, Any]:
    entry: dict[str, Any] = {'box_id': box.box_id, 'bbox_norm': list(box.bbox_norm)}
    if vector:
        entry['embedding'] = [1.0]
    return entry


def _doc(boxes: list[RegionBox], entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        **boxes_write_fields(boxes, current_src={}),
        'region_box_embeddings': entries,
    }


def test_missing_boxes_are_the_embeddable_ones_without_a_valid_vector() -> None:
    accepted = _box('b1')
    fp = _box('b2', 'false_positive', 0.4)
    rejected = _box('b3', 'rejected', 0.6)
    proposed = _box('b4', 'proposed', 0.7)
    moved = _box('b5', x=0.8)
    stale = _entry(_box('b5', x=0.1))
    doc = _doc([accepted, fp, rejected, proposed, moved], [stale])

    assert [b.box_id for b in missing_boxes(doc)] == ['b1', 'b2', 'b5']
    # An entry that carries only box_id / bbox_norm (no vector) says the same.
    light = {**doc, 'region_box_embeddings': [_entry(_box('b5', x=0.1), vector=False)]}
    assert [b.box_id for b in missing_boxes(light)] == ['b1', 'b2', 'b5']


def test_a_box_whose_entry_matches_its_geometry_is_not_missing_and_an_orphan_entry_is_ignored() -> (
    None
):
    kept, moved = _box('b1'), _box('b2', x=0.5)
    doc = _doc(
        [kept, _box('b2', x=0.6)],
        [_entry(kept), _entry(moved), _entry(_box('gone'))],
    )

    assert [b.box_id for b in missing_boxes(doc)] == ['b2']
