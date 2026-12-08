"""The classes x cohorts matrix behind ``GET /training_cohorts/summary``.

One grouped count per cohort over the items it matches (``cohort_counts``): the counts for every
class come back together, so the number of statements is the number of cohorts, never classes x
cohorts. This module shapes the answers into rows.

The "detector proposals not decided" cohort is the review queue ``to_label`` (the item has no class
yet, nobody has decided it). It is counted by the detector's own class name, because the item has
no class to count it under: a name that matches an active registry class lands in that class's row,
any other name gets a row of its own (``kind: detector``), so a label the registry lacks is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.display_names import class_display_name
from src.services.curation.training_cohorts import CohortSpec
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from src.domain.list_totals import Total
    from src.services.classes.registry import RegistryClassEntry


@dataclass(frozen=True)
class CohortCount:
    """A cohort's size and its items per group (a class id, or a detector name).

    ``groups_unknown``: the grouped count ran over its budget, so ``groups`` is empty and says
    nothing about any group."""

    total: Total
    groups: dict[Any, int]
    groups_unknown: bool = False


UNDECIDED_ID = 'detector_proposals'
UNDECIDED = CohortSpec(
    'Detector proposals not decided',
    'The detector named a class for the box and nobody has given the item a class yet',
    '/crops',
    {'review_tab': 'to_label'},
)


def active_classes(classes: Iterable[RegistryClassEntry]) -> list[RegistryClassEntry]:
    """The classes a row is served for: active, and not merged into another."""
    return [c for c in classes if not c.deprecated and getattr(c, 'merged_into', None) is None]


def build_summary(
    cohorts: Sequence[dict[str, Any]],
    results: Mapping[str, CohortCount],
    undecided: CohortCount,
    classes: Iterable[RegistryClassEntry],
) -> dict[str, Any]:
    """The summary body.

    ``cohorts`` are the catalog entries (``cohort_catalog``), ``results`` each one's count by
    ``class_id`` (keyed by cohort id), ``undecided`` the undecided cohort's count by
    ``detector_class_name``."""
    rows: dict[str, dict[str, Any]] = {}
    by_name: dict[str, str] = {}
    cohort_ids = [c['id'] for c in cohorts]
    listed_undecided = bool(
        undecided.total.n or undecided.total.unknown or undecided.groups_unknown
    )
    if listed_undecided:
        cohort_ids.append(UNDECIDED_ID)
    unknown_ids = [c['id'] for c in cohorts if results[c['id']].groups_unknown]
    if undecided.groups_unknown:
        unknown_ids.append(UNDECIDED_ID)

    def new_row(class_id: int | None, name: str, kind: str) -> dict[str, Any]:
        return {
            'class_id': class_id,
            'class_name': name,
            'display_name': class_display_name(name),
            'kind': kind,
            'counts': dict.fromkeys(cohort_ids, 0),
            'counts_unknown': list(unknown_ids),
        }

    for c in active_classes(classes):
        rows[f'c{c.class_id}'] = new_row(c.class_id, c.class_name, 'class')
        by_name[normalize_class_name(c.class_name)] = f'c{c.class_id}'
    for cohort in cohorts:
        for class_id, count in results[cohort['id']].groups.items():
            row = rows.get(f'c{class_id}')
            if row is not None:
                row['counts'][cohort['id']] = count
    for name, count in undecided.groups.items():
        slug = normalize_class_name(str(name))
        if not slug:
            continue
        key = by_name.get(slug)
        if key is None:
            key = f'd{slug}'
            rows.setdefault(key, new_row(None, slug, 'detector'))
        rows[key]['counts'][UNDECIDED_ID] = count
    served = [{**c, **results[c['id']].total.as_wire()} for c in cohorts]
    if listed_undecided:
        served.append(
            {
                'id': UNDECIDED_ID,
                'label': UNDECIDED.label,
                'description': UNDECIDED.description,
                'cutoffs': {},
                'endpoint': UNDECIDED.endpoint,
                'params': dict(UNDECIDED.params),
                'row_kind': UNDECIDED.row_kind,
                **undecided.total.as_wire(),
            }
        )
    ordered = sorted(
        rows.values(), key=lambda r: (r['kind'] != 'class', r['class_id'] or 0, r['class_name'])
    )
    return {'cohorts': served, 'rows': ordered}


__all__ = ['UNDECIDED', 'UNDECIDED_ID', 'CohortCount', 'build_summary']
