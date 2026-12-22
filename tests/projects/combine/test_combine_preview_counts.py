"""The counts of a combine preview when two sources hold the same photo."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine import plan
from src.services.projects.combine.mapping import CombineMapping


A = [0.1, 0.1, 0.3, 0.3]
B = [0.6, 0.6, 0.8, 0.8]
NAMES = ('car', 'bus')
MAPPING = CombineMapping(
    target_classes=list(NAMES),
    per_source={
        s: {n: MapTarget('item', class_id=i, class_name=n) for i, n in enumerate(NAMES)}
        for s in ('one', 'two')
    },
)


def _box(bbox: list[float], name: str | None, source: str | None = 'human') -> Any:
    return plan._Box(bbox, name, source, source)


def _target(first: list[Any], second: list[Any]) -> dict[str, Any]:
    """The preview's target of two projects that hold one photo each, the same photo."""
    request = SimpleNamespace(dedup_iou=0.5, target=SimpleNamespace(slug='merged'))
    records = [SimpleNamespace(slug='one'), SimpleNamespace(slug='two')]
    pair = plan._Pair(1, 'b', 0, 'a', tuple(second), tuple(first))
    merged, conflicts, dropped, _ = plan._dedup_stats(
        cast('Any', request), cast('Any', records), MAPPING, [pair]
    )
    stats = [
        plan.SourceStats(
            project=slug,
            images=1,
            items=len(boxes),
            classes={n: k for n in NAMES if (k := sum(b.class_name == n for b in boxes))},
        )
        for slug, boxes in (('one', first), ('two', second))
    ]
    analysis = SimpleNamespace(
        request=request,
        mapping=MAPPING,
        stats=stats,
        duplicates={(1, 'b'): (0, 'a')},
        holdout_images=0,
        merged_items=merged,
        dropped=dropped,
        conflicts=conflicts,
    )
    return plan._target_wire(cast('Any', analysis), slug_available=True)


@pytest.mark.parametrize(
    ('first', 'second', 'cars', 'buses', 'unclassed'),
    [
        # The preview said "-1 unclassed" and two cars.
        ([_box(A, 'car')], [_box(A, 'car')], 1, 0, 0),
        ([_box(A, None)], [_box(A, None)], 0, 0, 1),
        ([_box(A, 'car')], [_box(A, None, None)], 1, 0, 0),
        # The later source's human label wins over no label.
        ([_box(A, None, None)], [_box(A, 'car')], 1, 0, 0),
        # A disagreement: the first source's class stays.
        ([_box(A, 'car')], [_box(A, 'bus')], 1, 0, 0),
        ([_box(A, 'car')], [_box(B, 'bus')], 1, 1, 0),
    ],
)
def test_a_box_two_projects_hold_is_counted_once_under_the_label_that_is_kept(
    first: list[Any], second: list[Any], cars: int, buses: int, unclassed: int
) -> None:
    target = _target(first, second)
    assert {c['name']: c['count'] for c in target['classes']} == {'car': cars, 'bus': buses}
    assert target['unclassed_items'] == unclassed
    assert target['projected_items'] == cars + buses + unclassed
