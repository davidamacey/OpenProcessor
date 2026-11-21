"""The review tabs as SQL over ``item_state s`` (15b P1, S2b).

Each tab's predicate is built from :data:`src.domain.review_tabs.TABS`, the one table that also gives
the Python reading. A tab that reads only state columns is the domain's own SQL reading, so the two
cannot differ (``tests/domain/test_review_tabs_sql_python.py``). The tabs that also read the class
registry or the deployment's class-source names are written here, and the cluster-fit tabs read the
membership score of the serving partition (:mod:`~src.db.queries.item_filter.cluster`); the tabs that
read the probe's result table (lane S8b) raise :class:`FilterNotMovedError` with the family named.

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
# the detector's own label and the registry's ``name_key`` differ in spelling (slug, spaced, hyphenated)
_DETECTOR_SLUG = "regexp_replace(lower(s.detector_class_name), '[ -]', '_', 'g')"
_REGISTRY_KEY = (
    '(SELECT c.name_key FROM project_classes c WHERE c.project_id = s.project_id '
    'AND c.class_id = s.class_id)'
)


def tab_family_not_moved(tab: str) -> str | None:
    """The family a tab reads that has not moved (``None`` when the tab can be answered)."""
    reads = review_tabs.reads_of(tab)
    if 'result' in reads:
        return 'probe'
    return None


_SOURCE_NAMES = {
    'classifier_sources': classifier_class_sources,
    'proposal_sources': unlabeled_proposal_class_sources,
}


def _sources(values: frozenset[str], b: Binder) -> str:
    return b.bind(sorted(values), cast='text[]')


def _leaf(cond: Cond, b: Binder) -> str:
    if cond.reads == 'membership':
        return cluster.member_score_at_most(float(cond.value), b)
    if cond.reads == 'registry':
        return f'coalesce({_DETECTOR_SLUG} <> {_REGISTRY_KEY}, false)'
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
    """Refuse a tab the record cannot answer, before any query or engine call.

    Raises:
        ValueError: ``tab`` is not a review tab.
        FilterNotMovedError: the tab reads the probe's result table.
    """
    if tab not in review_tabs.TABS:
        msg = f'unknown review tab: {tab}. Must be one of: {", ".join(sorted(review_tabs.TABS))}'
        raise ValueError(msg)
    family = tab_family_not_moved(tab)
    if family is not None:
        from src.db.queries.item_filter.registry import FilterNotMovedError

        raise FilterNotMovedError(family, ('review_tab',))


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
    'tab_family_not_moved',
    'tab_sql',
]
