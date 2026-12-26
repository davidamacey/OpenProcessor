"""The review tabs as SQL over ``item_state s`` (15b P1, S2b).

Each tab's predicate is built from :data:`src.domain.review_tabs.TABS`, the one table that also gives
the Python reading. A tab that reads only state columns is the domain's own SQL reading, so the two
cannot differ (``tests/domain/test_review_tabs_sql_python.py``). The tabs that also read the class
registry or the deployment's class-source names are written here, and the cluster-fit tabs read the
membership score of the serving partition (:mod:`~src.db.queries.item_filter.cluster`); the tabs that
read the probe's result table read ``probe_predictions`` by its primary key, one scalar subquery per
column (the probe's row of an item, never a join that would change the page's index order).

A tab that opens with the review default (not validated, not excluded, not dismissed) leads with
:data:`~src.db.queries.item_filter.core.PENDING_REVIEW` as a literal: a partial index is used only
when the planner can prove its predicate from the statement text, and a parameter or an
``IS NOT DISTINCT FROM`` never implies it
(https://www.postgresql.org/docs/18/indexes-partial.html).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import cluster
from src.db.queries.item_filter.core import PENDING_REVIEW
from src.domain import review_tabs
from src.domain.ingest_class_sources import (
    classifier_class_sources,
    unlabeled_proposal_class_sources,
)
from src.domain.review_tabs import All, Cond, Expr, Not


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS = frozenset({'review_tab'})

REGION_STATUS_FILTERS = (
    'all',
    RegionStatus.DETECTED.value,
    RegionStatus.VERIFY_REJECTED.value,
    'has_rejected_box',
)
"""The ``region_status`` values of the regions queue (``all`` is the tab's own predicate)."""

_OPEN_CONDS = (
    Cond('class_validated', 'eq', False),
    Cond('review_dismissed_at', 'is_null'),
    Cond('excluded', 'eq', False),
)


def _name_key(label: str) -> str:
    """``label`` keyed in SQL as :func:`src.utils.class_names.normalize_class_name` keys it, the form
    of the registry's ``name_key``. Python lowercases two characters outside ASCII into it (U+0130,
    U+212A) and every other one ends a separator, so only ASCII is lowercased here (the C
    collation). The result takes the column's collation again, or no index would serve it."""
    spelled = f"replace(replace({label}, chr(304), 'i '), chr(8490), 'k')"
    lowered = f'lower({spelled} COLLATE "C")'
    return f"btrim(regexp_replace({lowered}, '[^a-z0-9]+', '_', 'g'), '_') COLLATE \"default\""


# a model spells a label its own way (``Monitor/TV``); it is compared as a key
_DETECTOR_SLUG = _name_key('s.detector_class_name')
_REGISTRY_KEY = (
    '(SELECT c.name_key FROM project_classes c WHERE c.project_id = s.project_id '
    'AND c.class_id = s.class_id)'
)


_SOURCE_NAMES = {
    'classifier_sources': classifier_class_sources,
    'proposal_sources': unlabeled_proposal_class_sources,
}


def _sources(values: frozenset[str], b: Binder) -> str:
    return b.bind(sorted(values), cast='text[]')


_PROBE_OF_ITEM = '(SELECT pp.{} FROM probe_predictions pp WHERE pp.item_key = s.item_key)'
_PROBE_ENTROPY = _PROBE_OF_ITEM.format('entropy')
_PROBE_CLASS = _PROBE_OF_ITEM.format('class_name')
_PROBE_COLUMNS = {'probe_pred_entropy': _PROBE_ENTROPY, 'probe_class': _PROBE_CLASS}
_PROBE_SLUG = _name_key(_PROBE_CLASS)
_PROBE_HINT = _PROBE_OF_ITEM.format('class_id_hint')


def _names_another_class(label: str) -> str:
    """``label`` (a model's own word, in key form) names another class than the item's: it is not
    the key of the item's class, and not a name a rename took from that class that no active class
    holds now."""
    former = (
        'EXISTS (SELECT 1 FROM project_class_former_names f WHERE f.project_id = s.project_id '  # nosec B608  fixed fragments
        f'AND f.class_id = s.class_id AND f.name_key = {label})'
    )
    held = (
        'EXISTS (SELECT 1 FROM project_classes a WHERE a.project_id = s.project_id '  # nosec B608  fixed fragments
        f'AND a.name_key = {label} AND NOT a.deprecated)'
    )
    return f'{label} <> {_REGISTRY_KEY} AND NOT ({former} AND NOT {held})'


_DETECTOR_DISAGREES = f'coalesce({_names_another_class(_DETECTOR_SLUG)}, false)'
PROBE_DISAGREES = (
    f'coalesce(CASE WHEN {_PROBE_HINT} IS NULL THEN {_names_another_class(_PROBE_SLUG)} '
    f'ELSE {_PROBE_HINT} <> s.class_id END, false)'
)
"""Whether the probe's class is another than the item's (``item_state`` as ``s``): by the class id
where the probe row carries one (a rename keeps the id), else by name. The one rule: the
Disagreements tab filters on it, and the item's badge and mistakenness score read it."""
_PROBE_DISMISSAL_LAPSED = (
    f'(s.probe_dismissed_class IS NULL OR s.probe_dismissed_class IS DISTINCT FROM {_PROBE_CLASS})'
)


def _result_leaf(cond: Cond) -> str:
    """One condition on the item's probe row (``probe_predictions``), never NULL."""
    if cond.op == 'not_null' and cond.column in _PROBE_COLUMNS:
        return f'{_PROBE_COLUMNS[cond.column]} IS NOT NULL'
    if cond.op == 'ne_column' and cond.column == 'probe_class':
        return PROBE_DISAGREES
    if cond.op == 'not_equal_or_null' and cond.column == 'probe_dismissed_class':
        return _PROBE_DISMISSAL_LAPSED
    raise ValueError(f'no SQL reading of the result condition {cond}')


def _leaf(cond: Cond, b: Binder) -> str:
    if cond.reads == 'result' or cond.column == 'probe_class':
        return _result_leaf(cond)
    if cond.reads == 'membership':
        return cluster.member_score_at_most(float(cond.value), b)
    if cond.reads == 'registry':
        return _DETECTOR_DISAGREES
    if cond.reads in _SOURCE_NAMES:
        return f'coalesce(s.class_source = ANY({_sources(_SOURCE_NAMES[cond.reads](), b)}), false)'
    return review_tabs.leaf_sql(cond, 's')


def _expr(expr: Expr, b: Binder) -> str:
    if isinstance(expr, Cond):
        return _leaf(expr, b)
    if isinstance(expr, Not):
        return f'NOT ({_expr(expr.part, b)})'
    joiner = ' AND ' if isinstance(expr, All) else ' OR '
    return '(' + joiner.join(_expr(p, b) for p in expr.parts) + ')'


def _opens_with_the_default(expr: Expr) -> bool:
    return isinstance(expr, All) and all(c in expr.parts for c in _OPEN_CONDS)


def check_tab(tab: str) -> None:
    """Refuse a name that is not a review tab, before any query or engine call.

    Raises:
        ValueError: ``tab`` is not a review tab.
    """
    if tab not in review_tabs.TABS:
        msg = f'unknown review tab: {tab}. Must be one of: {", ".join(sorted(review_tabs.TABS))}'
        raise ValueError(msg)


def tab_sql(tab: str, b: Binder) -> str:
    """The predicate of ``tab`` over ``s``; never NULL. Raises as :func:`check_tab`."""
    check_tab(tab)
    expr = review_tabs.TABS[tab]
    body = _expr(expr, b)
    return f'{PENDING_REVIEW} AND {body}' if _opens_with_the_default(expr) else body


def region_status_sql(region_status: str) -> str:
    """The regions queue under one ``region_status`` value, over ``s``: unvalidated, not excluded,
    and the value's own rows (``all`` is the tab's predicate, so it is not built here)."""
    rejected = RegionStatus.VERIFY_REJECTED.value
    terminal = (RegionStatus.NO_REGION_VISIBLE.value, RegionStatus.FALSE_POSITIVE.value)
    own = {
        'detected': (
            's.region_count >= 1 AND s.region_status IS DISTINCT FROM '
            f"'{rejected}' AND s.region_status NOT IN ('{terminal[0]}', '{terminal[1]}')"
        ),
        'verify_rejected': f"s.region_status = '{rejected}' AND s.region_rejected_count >= 1",
        'has_rejected_box': 's.region_rejected_count >= 1',
    }
    if region_status not in own:
        msg = f'unknown region_status filter: {region_status!r}. Must be one of: {", ".join(sorted(REGION_STATUS_FILTERS))}'
        raise ValueError(msg)
    return f'NOT s.excluded AND NOT s.region_validated AND {own[region_status]}'


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The conjuncts of ``review_tab``."""
    del scope
    if f.review_tab is None:
        return []
    out = [tab_sql(f.review_tab, b)]
    rank = review_tabs.DEFAULT_MAX_RANK.get(f.review_tab)
    if f.max_rank is None and rank is not None:
        out.append(f's.rank <= {b.bind(rank)}')
    return out


__all__ = [
    'FIELDS',
    'REGION_STATUS_FILTERS',
    'check_tab',
    'clauses',
    'region_status_sql',
    'tab_sql',
]
