"""Per-box region embeddings: the pure join/merge rules and the OCC prune.

``region_box_embeddings`` is a sibling nested list keyed by ``box_id``; the
vector records the geometry it was computed from so a box a human moved is
recognised as stale, an entry whose box is gone is ignored and pruned, and
a box write never has to touch the vectors.
"""

from __future__ import annotations

from typing import Any

from src.config import get_region_fields
from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.services.curation.region_box_embeddings import (
    current_vectors,
    entry_for,
    join_box_vectors,
    merge_box_embeddings,
    missing_boxes,
)


F = get_region_fields()
INDEX = 'items'


def _box(box_id: str, state: str = 'accepted', x: float = 0.1) -> RegionBox:
    return RegionBox(box_id=box_id, bbox_norm=(x, 0.1, x + 0.2, 0.4), state=state)


def _doc(boxes: list[RegionBox], entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    doc = {'crop_id': 'c1', **boxes_write_fields(boxes, current_src={})}
    if entries is not None:
        doc[F.box_embeddings] = entries
    return doc


def test_merge_replaces_prunes_orphans_and_stale_entries_and_keeps_the_rest() -> None:
    b1, b2, b3, moved = _box('b1'), _box('b2', x=0.5), _box('b3', x=0.6), _box('b4', x=0.7)
    existing = [
        entry_for(b1, [1.0]),
        entry_for(b2, [2.0]),
        entry_for(_box('gone', x=0.9), [9.0]),
        entry_for(_box('b4', x=0.1), [4.0]),  # b4 has since moved
    ]
    new = [entry_for(b2, [22.0]), entry_for(b3, [3.0])]

    merged = merge_box_embeddings(existing, new, live=[b1, b2, b3, moved])

    assert merged == [entry_for(b1, [1.0]), entry_for(b2, [22.0]), entry_for(b3, [3.0])]


def test_merge_never_stores_a_new_entry_for_a_box_that_is_gone_or_moved() -> None:
    live = _box('b1', x=0.3)
    stale = entry_for(_box('b1', x=0.1), [1.0])
    assert merge_box_embeddings(None, [entry_for(_box('b9'), [1.0]), stale], live=[live]) == []


def test_current_vectors_skips_orphans_and_stale_entries() -> None:
    b1, b2 = _box('b1'), _box('b2', x=0.5)
    moved_b2 = _box('b2', x=0.6)
    doc = _doc(
        [b1, moved_b2],
        [
            entry_for(b1, [1.0]),
            entry_for(b2, [2.0]),  # computed from b2's OLD geometry
            entry_for(_box('gone'), [9.0]),
        ],
    )

    assert current_vectors(doc) == {'b1': [1.0]}


def test_join_pairs_each_box_with_its_vector_in_box_order() -> None:
    b1, b2 = _box('b1'), _box('b2', x=0.5)
    doc = _doc([b1, b2], [entry_for(b2, [2.0]), entry_for(b1, [1.0])])

    assert [(box.box_id, vec) for box, vec in join_box_vectors(doc)] == [
        ('b1', [1.0]),
        ('b2', [2.0]),
    ]


def test_missing_boxes_are_the_embeddable_ones_without_a_valid_vector() -> None:
    accepted = _box('b1')
    fp = _box('b2', 'false_positive', 0.4)
    rejected = _box('b3', 'rejected', 0.6)
    proposed = _box('b4', 'proposed', 0.7)
    moved = _box('b5', x=0.8)
    stale = entry_for(_box('b5', x=0.1), [5.0])
    doc = _doc([accepted, fp, rejected, proposed, moved], [stale])

    assert [b.box_id for b in missing_boxes(doc)] == ['b1', 'b2', 'b5']
    # An _source that carries only box_id / bbox_norm (no vectors) says the same.
    light = {**doc, F.box_embeddings: [{k: v for k, v in stale.items() if k != 'embedding'}]}
    assert [b.box_id for b in missing_boxes(light)] == ['b1', 'b2', 'b5']
