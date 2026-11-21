"""The filter fields of the training set: ``detectors``, ``in_training_set`` and ``excluded_reason``.

An object is in the training set when an export would write it: validated, not set aside, not
dismissed (:func:`exportable_clause`) and its box not from a detector the person switched off
(:func:`detector_in_clause`). The detector is stored once on the folded state
(``item_state.detector_analyser_id``), so none of this joins ``detections``.

The analyser ids a served detector id means are resolved once per request by
:func:`src.db.repos.item_reads.resolve_scope` (``FilterScope.detector_family`` and
``FilterScope.excluded_detector_ids``); a form only binds them. The excluded ids are never
defaulted here: an ``in_training_set`` filter without them raises, because "every detector in"
would show objects the person switched off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'detectors', 'in_training_set', 'excluded_reason'})

STATE: Final = 's'
"""The alias of ``item_state`` in :func:`exportable_clause` and in the filter's clauses."""


def exportable_clause(state: str = STATE) -> str:
    """The three conditions of an exportable item over the ``item_state`` alias ``state``."""
    return (
        f'{state}.class_validated AND NOT {state}.excluded AND {state}.review_dismissed_at IS NULL'
    )


def detector_in_clause(state: str, ids_sql: str) -> str:
    """The object's box is not from a detector in ``ids_sql`` (a bound integer array of the
    switched-off analyser ids). An object with no detector (a person's box, an import's) is always
    in, and an empty array keeps every row, so the statement has one shape whatever the choice."""
    column = f'{state}.detector_analyser_id'
    return f'({column} IS NULL OR {column} <> ALL({ids_sql}))'


def _excluded_ids(scope: FilterScope, b: Binder) -> str:
    if scope.excluded_detector_ids is None:
        msg = 'an in_training_set filter needs the switched-off detectors (resolve_scope sets them)'
        raise ValueError(msg)
    return b.bind(list(scope.excluded_detector_ids), cast='integer[]')


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The conjuncts of the three fields, in a fixed order."""
    out: list[str] = []
    if f.detectors:
        family = b.bind(list(scope.detector_family), cast='integer[]')
        out.append(f's.detector_analyser_id = ANY({family})')
    if f.in_training_set is not None:
        in_set = detector_in_clause(STATE, _excluded_ids(scope, b))
        if f.in_training_set:
            out.append(f'({exportable_clause(STATE)} AND {in_set})')
        else:
            # an excluded object has class_validated = false, so exclusion is tested on its own
            out.append(
                f's.class_id IS NOT NULL AND (s.excluded OR (s.class_validated AND NOT {in_set}))'
            )
    if f.excluded_reason:
        reasons = b.bind(list(f.excluded_reason), cast='text[]')
        out.append(f'(s.excluded AND s.excluded_reason = ANY({reasons}))')
    return out
