"""The items a bulk label operation selects, as SQL over ``item_state s`` (lane S9e-ii).

Two operations select items before they write: *adopt detector classes* (the items the detector named
and nobody classed) and *accept machine labels* (the items whose machine class clears a bar). Each
predicate is the rule its builder applies to the folded item, written on the state's columns:

* :func:`adoptable_where` is the refusals of
  :func:`~src.services.curation.label_ops.adopt_merge.adoption_builder` (a class, a validated class,
  an exclusion or the holdout);
* :func:`accept_bar` and :func:`accept_where` are
  :func:`~src.domain.claim_builders.accept_machine_eligible` (the bar, then the protections).

The builders re-check every item when they write (an item a person labelled after the ids were read is
left alone), so a predicate that selected too much is harmless and one that selected an item the lock
rule protects (a person's or an import's validated class, a held-out item) is a defect:
``tests/domain/test_label_op_where_sql_python.py`` holds each predicate equal to its builder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.queries.item_filter import FilterSql


if TYPE_CHECKING:
    from collections.abc import Collection

EXCLUDED = '(s.excluded OR s.review_dismissed_at IS NOT NULL)'
HOLDOUT = 's.holdout'
AUDIT_SAMPLE = 's.audit_sample'
VALIDATED = 's.class_validated'
PROTECTIONS = (
    ('excluded', EXCLUDED),
    ('holdout', HOLDOUT),
    ('audit_sample', AUDIT_SAMPLE),
    ('locked', VALIDATED),
)
"""The protections of an accept in the order they are reported: an item held back by more than one
counts under the first, so no item is counted twice."""

_NOT_PROTECTED = (
    'NOT s.excluded AND s.review_dismissed_at IS NULL AND NOT s.holdout '
    'AND NOT s.audit_sample AND NOT s.class_validated'
)
"""The same four protections as one conjunction (the form a partial index on them can serve)."""


def adoptable_where(names: Collection[str] | None = None) -> FilterSql:
    """Items the detector named that have no class and that no one has locked; with ``names``, only
    those whose detector label is one of them (exact, as the detector stored it)."""
    parts = [
        's.detector_class_name IS NOT NULL',
        's.class_id IS NULL',
        'NOT s.class_validated',
        'NOT s.excluded',
        'NOT s.holdout',
    ]
    params: dict[str, object] = {}
    if names is not None:
        parts.append('s.detector_class_name = ANY(:lop_names)')
        params['lop_names'] = sorted(names)
    return FilterSql(' AND '.join(parts), params)


def accept_bar(min_confidence: float, sources: Collection[str]) -> FilterSql:
    """Items carrying a class that one of ``sources`` (``class_source`` values) set with a score of
    at least ``min_confidence``. ``class_confidence`` is the score of the deciding opinion; a VLM
    category is stored as its number (:data:`~src.services.curation.class_sources.VLM_CATEGORY_SCORE`).
    No protection is applied: those are counted apart."""
    return FilterSql(
        's.class_id IS NOT NULL AND s.class_source = ANY(:lop_sources) '
        'AND s.class_confidence >= :lop_min',
        {'lop_sources': sorted(sources), 'lop_min': min_confidence},
    )


def accept_where(min_confidence: float, sources: Collection[str]) -> FilterSql:
    """The items an accept may write: the bar, and none of the four protections."""
    bar = accept_bar(min_confidence, sources)
    return FilterSql(f'{bar.where} AND {_NOT_PROTECTED}', bar.params)


def all_of(*parts: FilterSql) -> FilterSql:
    """The conjunction of ``parts`` (a part that constrains nothing is left out)."""
    params: dict[str, object] = {}
    for part in parts:
        params |= part.params
    return FilterSql(' AND '.join(f'({p.where})' for p in parts if p.where), params)


def in_classes(class_ids: Collection[int]) -> FilterSql:
    """Items of one of the classes ``class_ids``."""
    return FilterSql('s.class_id = ANY(:lop_class_ids)', {'lop_class_ids': sorted(class_ids)})


__all__ = [
    'AUDIT_SAMPLE',
    'EXCLUDED',
    'HOLDOUT',
    'PROTECTIONS',
    'VALIDATED',
    'accept_bar',
    'accept_where',
    'adoptable_where',
    'all_of',
    'in_classes',
]
