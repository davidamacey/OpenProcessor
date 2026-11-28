"""``GET /stats/classes``: per-class total/validated breakdown from the summaries, joined to the registry names.

``trainable`` = validated minus frozen test-holdout minus human-excluded crops, so every page
agrees on the number (see :mod:`src.services.curation.class_counts`). ``trainable_gap`` is the
shortfall against :func:`dataset_thresholds`'s per-class minimum, floored at 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.queries.item_filter import item_filter_sql
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.display_names import class_display_name
from src.services.curation.class_counts import read_class_counts
from src.services.curation.dataset_thresholds import (
    MIN_TEST_CROPS_PER_CLASS,
    adequacy,
    aug_target,
    dataset_thresholds,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter
    from src.schemas.curation.views import SortOption
    from src.services.classes.registry import ClassRegistry


# sort field -> label; the field is a key of the served class row. Missing never happens: every
# row carries every field, and ties end on ``class_id`` ascending so the order is total.
CLASS_SORT_LABELS: dict[str, str] = {
    'class_name': 'Class',
    'class_id': 'ID',
    'count': 'Total (labelled)',
    'validated_count': 'Validated',
    'trainable': 'Trainable',
    'aug_target': 'Aug target',
    'trainable_gap': 'Gap',
    'test_count': 'Test (held out)',
}
DEFAULT_CLASS_SORT = 'class_id:asc'
# A bare field sorts names and ids ascending and every count largest first.
#: What a class's adequacy tier says to a person.
ADEQUACY_LABELS = {'block': 'Too few', 'warn': 'Borderline', 'ok': 'Enough'}

ASCENDING_BY_DEFAULT = frozenset({'class_name', 'class_id'})
CLASS_SORT_OPTIONS: list[SortOption] = [
    {'id': f'{field}:{direction}', 'label': f'{label} ({direction})'}
    for field, label in CLASS_SORT_LABELS.items()
    for direction in ('asc', 'desc')
]


def parse_class_sort(sort: str | None) -> tuple[str, bool]:
    """``'<field>[:asc|desc]'`` -> ``(field, descending)``; a bare field takes its default direction.

    Raises ``ValueError`` (the router maps it to 400) for an unknown field or direction."""
    field, _, direction = (sort or DEFAULT_CLASS_SORT).strip().partition(':')
    field = field.strip()
    direction = (direction.strip() or ('asc' if field in ASCENDING_BY_DEFAULT else 'desc')).lower()
    if field not in CLASS_SORT_LABELS:
        msg = f'unknown sort field {field!r}; choose from {sorted(CLASS_SORT_LABELS)}'
        raise ValueError(msg)
    if direction not in ('asc', 'desc'):
        msg = f"unknown sort direction {direction!r}; use 'asc' or 'desc'"
        raise ValueError(msg)
    return field, direction == 'desc'


def sort_class_rows(rows: list[dict[str, Any]], field: str, *, descending: bool) -> None:
    """Order ``rows`` in place by ``field`` (names compare case-insensitively), ties by class id."""
    rows.sort(key=lambda r: r['class_id'])
    rows.sort(
        key=lambda r: r[field].casefold() if field == 'class_name' else r[field],
        reverse=descending,
    )


class ClassRegistryUnavailableError(Exception):
    """The class registry could not be read."""


async def class_stats(
    session: AsyncSession,
    item_filter: ItemFilter,
    registry: Callable[[], ClassRegistry],
    sort: str | None = None,
) -> dict[str, Any]:
    """The per-class ``classes`` list and the ``thresholds`` behind it. Raises ``ValueError`` for
    an unknown ``sort`` or a filter that cannot be built, :class:`FilterNotMovedError` for a filter
    of a family not moved, and :class:`ClassRegistryUnavailableError` when the registry fails."""
    sort_field, descending = parse_class_sort(sort)
    project_id = current_project_id()
    where = None
    if not item_filter.is_empty():
        async with project_tx(session, project_id):
            where = item_filter_sql(
                item_filter, await resolve_scope(session, project_id, item_filter)
            )
    counts = await read_class_counts(session, project_id, where=where)

    threshold_values = dataset_thresholds()
    hard_min = int(threshold_values.get('block_below', 0))

    classes: list[dict[str, Any]] = []
    try:
        reg = await registry().snapshot()
        for c in reg.classes:
            if getattr(c, 'deprecated', False):
                continue
            n_valid = counts.validated.get(c.class_id, 0)
            n_trainable = counts.trainable(c.class_id)
            target = aug_target(n_valid)
            test = counts.holdout.get(c.class_id, 0)
            classes.append(
                {
                    'class_id': c.class_id,
                    'class_name': c.class_name,
                    'display_name': class_display_name(c.class_name),
                    'count': counts.count.get(c.class_id, 0),
                    'validated_count': n_valid,
                    'trainable': n_trainable,
                    'trainable_gap': max(0, hard_min - n_trainable),
                    'adequacy': adequacy(n_valid),
                    'adequacy_label': ADEQUACY_LABELS[adequacy(n_valid)],
                    'aug_target': target,
                    'aug_gap': target - n_valid,
                    'test_count': test,
                    'test_deficient': 0 < test < MIN_TEST_CROPS_PER_CLASS,
                }
            )
    except Exception as exc:
        raise ClassRegistryUnavailableError from exc

    sort_class_rows(classes, sort_field, descending=descending)
    return {
        'classes': classes,
        'thresholds': threshold_values,
        'sort_applied': f'{sort_field}:{"desc" if descending else "asc"}',
        'sort_options': CLASS_SORT_OPTIONS,
    }
