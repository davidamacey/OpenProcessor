"""Which region boxes still need an embedding.

An embedding is wanted for each embeddable box: ``accepted`` (the clustering pool) and
``false_positive`` (the FP matcher's input); never ``rejected`` or ``proposed``. The box vectors
themselves live in the box vector table (``src/db/repos/vectors.py``). The reprocess read hands
:func:`missing_boxes` the item as a document whose ``region_box_embeddings`` list names the boxes
that already have a vector (``[{box_id, bbox_norm, ...}]``; ``bbox_norm`` is the geometry the vector
was computed from), so a box a human moved since is recognised as stale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.reindex_reads import EMBEDDED_BOX_STATES
from src.domain.embedding_spaces import LEGACY_BOX_NESTED_PATH
from src.domain.region_boxes import RegionBox, read_boxes
from src.services.curation.region_box_edits import same_box


if TYPE_CHECKING:
    from collections.abc import Iterable


def embeddable(boxes: Iterable[RegionBox]) -> list[RegionBox]:
    """The boxes that carry a vector: accepted and false-positive ones."""
    return [b for b in boxes if b.state in EMBEDDED_BOX_STATES]


def _current_box_ids(src: dict[str, Any]) -> set[str]:
    """The ids of the boxes of ``src`` whose stored entry was computed from the box's present geometry. An
    orphan entry (no such box) and a stale one (the box moved) do not count."""
    entries = {
        e['box_id']: e
        for e in src.get(LEGACY_BOX_NESTED_PATH) or []
        if isinstance(e, dict) and e.get('box_id')
    }
    return {
        box.box_id
        for box in read_boxes(src)
        if (entry := entries.get(box.box_id)) is not None
        and same_box(entry.get('bbox_norm'), box.bbox_norm)
    }


def missing_boxes(src: dict[str, Any]) -> list[RegionBox]:
    """The embeddable boxes of ``src`` with no valid stored vector."""
    have = _current_box_ids(src)
    return [b for b in embeddable(read_boxes(src)) if b.box_id not in have]


__all__ = ['embeddable', 'missing_boxes']
