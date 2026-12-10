"""Ground truth for the accuracy gate from COCO's own ``instances_val2017.json``, restricted to the evaluated photos.

``accuracy_equal`` scores with ``scripts/curation/bakeoff/metrics.py``, whose ground truth numbers categories by the
class's position in the names list (category id = index + 1). COCO's file numbers them 1 to 90 with gaps, so this
module renumbers by NAME (class identity is the name, never an index) and keeps only the photos the stacks were run on:
a mAP over the whole 5,000-photo ground truth when only 2,000 were scored would be a different number from the pin's own
(review finding 20).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pathlib import Path


def names_from_instances(doc: dict[str, Any]) -> list[str]:
    """The class names in COCO category-id order: the order the detectors' class ids 0 to 79 follow."""
    return [c['name'] for c in sorted(doc['categories'], key=lambda c: c['id'])]


def restrict(doc: dict[str, Any], image_ids: set[int]) -> dict[str, Any]:
    """A pycocotools ground-truth dict of ``image_ids`` only, categories renumbered ``index + 1`` by name."""
    names = names_from_instances(doc)
    by_old = {
        c['id']: i + 1 for i, c in enumerate(sorted(doc['categories'], key=lambda c: c['id']))
    }
    images = [i for i in doc['images'] if i['id'] in image_ids]
    if {i['id'] for i in images} != image_ids:
        missing = sorted(image_ids - {i['id'] for i in images})[:5]
        raise ValueError(f'photos not in the ground truth: {missing}')
    annotations = [
        {**a, 'category_id': by_old[a['category_id']]}
        for a in doc['annotations']
        if a['image_id'] in image_ids
    ]
    return {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(names)],
    }


def load(instances: Path, image_ids: set[int]) -> tuple[dict[str, Any], list[str]]:
    doc = json.loads(instances.read_text())
    return restrict(doc, image_ids), names_from_instances(doc)
