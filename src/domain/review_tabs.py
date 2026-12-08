"""What each review tab matches, as one declarative table (15b section 6.2, coordinator answer 4).

A tab is a boolean expression over the columns of an item's state row. The expression is data, so the
same table gives the Python reading (:func:`matches`) and the SQL reading (:func:`sql_predicate`);
a property test asserts both select the same rows. A tab is **counted** (a key of ``sum_review``,
and later of ``sum_cluster_review``) when every column it reads is a column of ``item_state`` or the
membership score; a tab that reads a result table (the probe), the class registry (a class name) or
the deployment's class-source names (``classifier_sources`` and ``proposal_sources``) is not counted: its totals are read on demand.

The shared default (:data:`_OPEN`) is today's must-not list: not validated, not dismissed from review,
not excluded. The frozen test holdout is not part of a tab: ``sum_review`` carries ``holdout`` in its
key, so a reader chooses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.config.region_state import RegionStatus
from src.domain.fold_class import VLM_NEW_CLASS_PENDING, VLM_RECLASSIFIED, VLM_UNMATCHED
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE, VLM_CLASS_SOURCE


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

Reads = Literal[
    'item', 'membership', 'result', 'registry', 'classifier_sources', 'proposal_sources'
]
Op = Literal[
    'eq', 'ne', 'in', 'is_null', 'not_null', 'contains', 'gte', 'lte', 'lt', 'ne_column',
    'not_equal_or_null',
]  # fmt: skip

OUTLIER_SCORE_MAX = 0.65
"""A served ``cluster_score`` at or below this makes an item an outlier of its cluster."""
LOW_CONFIDENCE_MAX = 0.75
"""A classifier's confidence below this is "unsure" (the ingest floor)."""
VLM_CLASS_SOURCES = (VLM_CLASS_SOURCE, VLM_UNMATCHED, VLM_NEW_CLASS_PENDING, VLM_RECLASSIFIED)


@dataclass(frozen=True)
class Cond:
    """One condition on one column; ``reads`` says where the column lives."""

    column: str
    op: Op
    value: Any = None
    reads: Reads = 'item'


@dataclass(frozen=True)
class All:
    parts: tuple[Expr, ...]


@dataclass(frozen=True)
class AnyOf:
    parts: tuple[Expr, ...]


@dataclass(frozen=True)
class Not:
    part: Expr


Expr = Cond | All | AnyOf | Not


def _eq(column: str, value: Any) -> Cond:
    return Cond(column, 'eq', value)


_OPEN = (
    _eq('class_validated', False),
    Cond('review_dismissed_at', 'is_null'),
    _eq('excluded', False),
)
_ENTROPY = Cond('probe_pred_entropy', 'not_null', reads='result')
_DETECTOR_DISAGREES = (
    Cond('detector_class_name', 'not_null'),
    Cond('class_id', 'not_null'),
    Cond('detector_class_name', 'ne_column', 'class_name', reads='registry'),
)
_MODEL_DISAGREES = (
    _eq('class_validated', True),
    _eq('excluded', False),
    Cond('probe_class', 'not_null', reads='result'),
    Cond('probe_class', 'ne_column', 'class_name', reads='registry'),
    Cond('probe_dismissed_class', 'not_equal_or_null', 'probe_class', reads='result'),
)
_UNLABELED_PROPOSAL = Cond('class_source', 'in', None, reads='proposal_sources')
_INSIDE_VLM = Cond('class_source', 'in', VLM_CLASS_SOURCES)
_HAS_ACCEPTED_BOX = Cond('region_count', 'gte', 1)
_REJECTED_CANDIDATE = All(
    (
        _eq('region_status', RegionStatus.VERIFY_REJECTED.value),
        Cond('region_rejected_count', 'gte', 1),
    )
)

TABS: dict[str, Expr] = {
    'to_label': All((*_OPEN, Cond('class_id', 'is_null'))),
    'check_machine': All(
        (*_OPEN, Cond('class_id', 'not_null'), Not(Cond('class_source', 'contains', 'human')))
    ),
    'mismatches': All((*_OPEN, _eq('class_source', VLM_UNMATCHED))),
    'vlm_low_conf': All((*_OPEN, Cond('vlm_confidence', 'in', ('medium', 'low')), _INSIDE_VLM)),
    'detector_disagreements': All((*_OPEN, _INSIDE_VLM, *_DETECTOR_DISAGREES)),
    'outliers': All((*_OPEN, Cond('cluster_score', 'lte', OUTLIER_SCORE_MAX, reads='membership'))),
    'uncertainty': All((*_OPEN, _ENTROPY)),
    'model_disagreements': All(_MODEL_DISAGREES),
    'primary_low_conf': All(
        (
            *_OPEN,
            AnyOf(
                (
                    All(
                        (
                            Cond('class_source', 'in', None, reads='classifier_sources'),
                            Cond('class_confidence', 'lt', LOW_CONFIDENCE_MAX),
                        )
                    ),
                    _UNLABELED_PROPOSAL,
                )
            ),
        )
    ),
    'classifier_blind_spots': All((*_OPEN, _UNLABELED_PROPOSAL)),
    'new_class_proposals': All(
        (
            *_OPEN,
            AnyOf((_eq('needs_new_class', True), _eq('class_source', VLM_NEW_CLASS_PENDING))),
            _eq('vlm_class_empty', False),
            Cond('class_id', 'is_null'),
        )
    ),
    'imported': All(
        (
            _eq('class_source', LABEL_IMPORT_CLASS_SOURCE),
            _eq('class_validated', True),
            Cond('review_dismissed_at', 'is_null'),
            _eq('excluded', False),
        )
    ),
    'audit': All((*_OPEN, _eq('audit_sample', True))),
    'regions': All(
        (
            _eq('excluded', False),
            _eq('region_validated', False),
            AnyOf((_HAS_ACCEPTED_BOX, _REJECTED_CANDIDATE)),
            Not(
                Cond(
                    'region_status',
                    'in',
                    (RegionStatus.NO_REGION_VISIBLE.value, RegionStatus.FALSE_POSITIVE.value),
                )
            ),
        )
    ),
    'all': All(
        (
            *_OPEN,
            AnyOf(
                (
                    _eq('class_source', VLM_UNMATCHED),
                    _eq('class_source', VLM_NEW_CLASS_PENDING),
                    _eq('combine_conflict', True),
                    _eq('vlm_class_empty', True),
                    Cond('vlm_confidence', 'in', ('medium', 'low')),
                    Cond('cluster_score', 'lte', OUTLIER_SCORE_MAX, reads='membership'),
                    _ENTROPY,
                    Cond('class_id', 'is_null'),
                )
            ),
        )
    ),
    'disagreements': AnyOf(
        (
            All((*_OPEN, _eq('class_source', VLM_UNMATCHED))),
            All((*_OPEN, _INSIDE_VLM, *_DETECTOR_DISAGREES)),
            All(_MODEL_DISAGREES),
        )
    ),
}


PRIMARY_SUBJECT_MAX_RANK = 2
DEFAULT_MAX_RANK: dict[str, int] = {
    'primary_low_conf': PRIMARY_SUBJECT_MAX_RANK,
    'classifier_blind_spots': PRIMARY_SUBJECT_MAX_RANK,
}
"""The subject-size limit a tab applies when the request names none: the two "primary subject" tabs
are rank-limited by definition, on a queue and on any list that filters by them."""


def _leaves(expr: Expr) -> list[Cond]:
    if isinstance(expr, Cond):
        return [expr]
    if isinstance(expr, Not):
        return _leaves(expr.part)
    return [leaf for part in expr.parts for leaf in _leaves(part)]


def reads_of(tab: str) -> frozenset[Reads]:
    """Where the columns of ``tab`` live."""
    return frozenset(leaf.reads for leaf in _leaves(TABS[tab]))


def counted(tab: str) -> bool:
    """True when every column the tab reads is an ``item_state`` column or the membership score."""
    return reads_of(tab) <= {'item', 'membership'}


def item_tallied(tab: str) -> bool:
    """True when ``sum_review`` can count the tab from one state row alone (no membership)."""
    return reads_of(tab) == {'item'}


TALLIED_TABS: tuple[str, ...] = tuple(sorted(t for t in TABS if item_tallied(t)))
"""The tabs ``sum_review`` counts from an item's state row."""
COUNTED_TABS: tuple[str, ...] = tuple(sorted(t for t in TABS if counted(t)))
"""The tabs ``sum_cluster_review`` counts: item columns and the membership score."""


_PYTHON: dict[str, Callable[[Any, Any], bool]] = {
    'eq': lambda value, expected: bool(value == expected),
    'ne': lambda value, expected: bool(value != expected),
    'in': lambda value, expected: value is not None and bool(value in expected),
    'is_null': lambda value, _expected: value is None,
    'not_null': lambda value, _expected: value is not None,
    'contains': lambda value, expected: value is not None and bool(expected in value),
    'gte': lambda value, expected: value is not None and bool(value >= expected),
    'lte': lambda value, expected: value is not None and bool(value <= expected),
    'lt': lambda value, expected: value is not None and bool(value < expected),
}


def _test(test: Cond, row: Mapping[str, Any]) -> bool:
    value = row.get(test.column)
    if test.op == 'ne_column':
        other = row.get(test.value)
        return value is not None and other is not None and bool(value != other)
    if test.op == 'not_equal_or_null':
        return value is None or bool(value != row.get(test.value))
    return _PYTHON[test.op](value, test.value)


def _eval(expr: Expr, row: Mapping[str, Any]) -> bool:
    if isinstance(expr, Cond):
        return _test(expr, row)
    if isinstance(expr, Not):
        return not _eval(expr.part, row)
    if isinstance(expr, All):
        return all(_eval(p, row) for p in expr.parts)
    return any(_eval(p, row) for p in expr.parts)


class TabNotCountedError(ValueError):
    """A tab that reads a result table, the registry or the deployment cannot be read from a state row."""


def matches(tab: str, row: Mapping[str, Any]) -> bool:
    """Whether the state row ``row`` (``item_state`` column names) is in the counted tab."""
    if not item_tallied(tab):
        raise TabNotCountedError(f'review tab {tab!r} is not counted from one state row')
    return _eval(TABS[tab], row)


def cluster_matches(tab: str, row: Mapping[str, Any], score: float | None) -> bool:
    """Whether a member with the state row ``row`` and the membership score ``score`` is in the counted
    tab: the Python reading of ``sql_predicate(tab, member=...)``."""
    if not counted(tab):
        raise TabNotCountedError(f'review tab {tab!r} is not counted in a cluster')
    return _eval(TABS[tab], {**row, MEMBER_SCORE_COLUMN: score})


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int | float):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


# a NULL column never matches (``coalesce``), so the predicate is never NULL and ``NOT`` is safe
_SQL: dict[str, str] = {
    'eq': '{c} IS NOT DISTINCT FROM {v}',
    'ne': '{c} IS DISTINCT FROM {v}',
    'in': 'coalesce({c} IN ({v}), false)',
    'is_null': '{c} IS NULL',
    'not_null': '{c} IS NOT NULL',
    'contains': 'coalesce(strpos({c}, {v}) > 0, false)',
    'gte': 'coalesce({c} >= {v}, false)',
    'lte': 'coalesce({c} <= {v}, false)',
    'lt': 'coalesce({c} < {v}, false)',
}


MEMBER_SCORE_COLUMN = 'cluster_score'
"""The column name the tabs use for a membership's score (``cluster_memberships.score``)."""


def leaf_sql(test: Cond, alias: str, member: str | None = None) -> str:
    """One condition on an ``alias`` state column as SQL, never NULL; the form every tab's SQL shares.
    A condition that reads the membership score reads ``member.score`` (``member`` is then required)."""
    if test.reads == 'membership':
        if member is None or test.column != MEMBER_SCORE_COLUMN:
            raise TabNotCountedError(f'{test.column} needs the membership alias')
        column = f'{member}.score'
    else:
        column = f'{alias}.{test.column}'
    if test.op == 'ne_column':
        return f'coalesce({column} <> {alias}.{test.value}, false)'
    if test.op in ('is_null', 'not_null'):
        value = ''
    elif test.op == 'in':
        value = ', '.join(_literal(v) for v in test.value)
    else:
        value = _literal(test.value)
    return _SQL[test.op].format(c=column, v=value)


def _sql(expr: Expr, alias: str, member: str | None) -> str:
    if isinstance(expr, Cond):
        return leaf_sql(expr, alias, member)
    if isinstance(expr, Not):
        return f'NOT ({_sql(expr.part, alias, member)})'
    joiner = ' AND ' if isinstance(expr, All) else ' OR '
    return '(' + joiner.join(_sql(p, alias, member) for p in expr.parts) + ')'


def sql_predicate(tab: str, alias: str = 's', *, member: str | None = None) -> str:
    """The same expression as a SQL boolean over ``alias``, never NULL. Constants only; no input.
    With ``member`` (the alias of a ``cluster_memberships`` row) a tab that reads the membership
    score is allowed too: the form ``sum_cluster_review`` counts."""
    allowed = counted(tab) if member else item_tallied(tab)
    if not allowed:
        raise TabNotCountedError(f'review tab {tab!r} is not counted from one state row')
    return _sql(TABS[tab], alias, member)
