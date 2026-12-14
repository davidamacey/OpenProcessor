"""Totals of an item filter (15b section 5): exact from a summary table when the filter is made of
summary keys, else a capped count inside a time budget.

``exact_total_sql`` returns ``None`` for a filter that reads more than a key, so the caller counts
with :func:`count_items`. The caller passes the browse's visibility (hold-out and set-aside items)
to both the same way, so a total is the length of the list it heads.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import psycopg.errors
from sqlalchemy import column, func, literal_column, select, table, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import ClauseElement, Executable

from src.db.queries.item_filter import FilterScope, FilterSql, set_fields
from src.db.queries.item_filter.scope import Binder
from src.domain.list_totals import COUNT_BUDGET_MS, Total


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping

    from sqlalchemy import Result, Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

# Fields a summary answers (``sum_items``: class family, class source, label source, validated,
# excluded, holdout). A field that tests more than one summary key is not one (15b section 5).
_SUMMARY_FIELDS = frozenset(
    {
        'class_names',
        'exclude_class_names',
        'class_id',
        'class_source',
        'label_source',
        'label_validated',
    }
)
_SUMMARY_REVIEW = {'validated': 'class_validated', 'excluded': 'excluded'}


def exact_total_sql(
    f: ItemFilter,
    scope: FilterScope,
    *,
    project_id: uuid.UUID,
    holdout: bool | None,
    excluded: bool | None,
) -> tuple[Select[Any], dict[str, Any]] | None:
    """The statement that sums ``sum_items_now`` for ``f`` (P3) with its values, or ``None`` when
    ``f`` is not made of summary keys. ``holdout`` and ``excluded`` are the value each flag must
    have (``None``: either), so the total follows the visibility of the list it heads."""
    if not set_fields(f) <= _SUMMARY_FIELDS | {'review_status'}:
        return None
    if scope.proposal_names or any(s not in _SUMMARY_REVIEW for s in f.review_status):
        return None
    b = Binder()
    parts = ['project_id = ' + b.bind(project_id, cast='uuid')]
    if f.class_names:
        parts.append(f'class_id = ANY({b.bind(list(scope.class_family), cast="integer[]")})')
    if f.exclude_class_names:
        banned = b.bind(list(scope.exclude_family), cast='integer[]')
        parts.append(f'NOT (class_id = ANY({banned}))')
    if f.class_id is not None:
        parts.append(f'class_id = ANY({b.bind(list(scope.class_id_family), cast="integer[]")})')
    for name, value in (('class_source', f.class_source), ('label_source', f.label_source)):
        if value:
            parts.append(f'{name} = {b.bind(value)}')
    if f.label_validated is not None:
        parts.append('class_validated' if f.label_validated else 'NOT class_validated')
    if f.review_status:
        parts.append('(' + ' OR '.join(_SUMMARY_REVIEW[s] for s in f.review_status) + ')')
    for column_name, wanted in (('holdout', holdout), ('excluded', excluded)):
        if wanted is not None:
            parts.append(column_name if wanted else f'NOT {column_name}')
    statement: Select[Any] = (
        select(func.coalesce(func.sum(column('n')), 0))
        .select_from(table('sum_items_now'))
        .where(text(' AND '.join(parts)))
    )
    return statement, b.params


async def exact_total(
    session: AsyncSession,
    f: ItemFilter,
    scope: FilterScope,
    *,
    project_id: uuid.UUID,
    holdout: bool | None,
    excluded: bool | None,
) -> Total | None:
    """The exact total from the summary, or ``None`` when the filter is not summary keys."""
    built = exact_total_sql(f, scope, project_id=project_id, holdout=holdout, excluded=excluded)
    if built is None:
        return None
    statement, params = built
    return Total.exact(int((await session.execute(statement, params)).scalar_one()))


def _canceled(exc: DBAPIError) -> bool:
    return isinstance(exc.orig, psycopg.errors.QueryCanceled)


async def _in_budget(
    session: AsyncSession,
    statement: Executable,
    params: Mapping[str, Any],
    budget_ms: int,
    read: Callable[[Result[Any]], Any],
) -> tuple[bool, Any]:
    """``(True, read(result))`` inside ``budget_ms``, ``(False, None)`` when it ran over. A
    savepoint keeps the caller's transaction usable after the cancel."""
    try:
        async with session.begin_nested():
            await session.execute(text('SET LOCAL statement_timeout = ' + str(int(budget_ms))))
            value = read(await session.execute(statement, params))
    except DBAPIError as exc:
        if not _canceled(exc):
            raise
        return False, None
    await session.execute(text('SET LOCAL statement_timeout TO DEFAULT'))
    return True, value


async def rows_in_budget(
    session: AsyncSession, statement: Executable, params: Mapping[str, Any], budget_ms: int
) -> list[Any] | None:
    """The rows of ``statement`` read inside ``budget_ms``, or ``None`` when it ran over."""
    done, rows = await _in_budget(session, statement, params, budget_ms, lambda r: list(r.all()))
    return rows if done else None


async def scalar_in_budget(
    session: AsyncSession, statement: Executable, params: Mapping[str, Any], budget_ms: int
) -> Any | None:
    """The one value of ``statement`` read inside ``budget_ms``, or ``None`` when it ran over."""
    _done, value = await _in_budget(session, statement, params, budget_ms, lambda r: r.scalar_one())
    return value


def _matched(where: FilterSql, joins: str, order: str | None = None) -> Select[Any]:
    """``SELECT 1 FROM item_state s <joins> WHERE project AND <filter> [ORDER BY order]``: the rows
    a filter matches, in ``order`` when the caller needs the count to walk an index."""
    conditions = ['s.project_id = :flt_project', *([where.where] if where.where else [])]
    matched: Select[Any] = (
        select(literal_column('1'))
        .select_from(text('item_state s ' + joins))
        .where(text(' AND '.join(conditions)))
    )
    return matched if order is None else matched.order_by(text(order))


async def count_items(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    cap: int,
    budget_ms: int | None = None,
    joins: str = '',
    order: str | None = None,
) -> Total:
    """P4: how many items match ``where`` (over ``item_state s``, plus ``joins``), counted up to
    ``cap + 1`` inside ``budget_ms`` (``None``: ``COUNT_BUDGET_MS``, read when the count runs). A count
    over budget answers ``Total.not_counted()`` and leaves the page's transaction usable (a savepoint), so the page still serves its rows.

    ``order`` is an ``ORDER BY`` (without the keyword) that an index serves: the count then reads
    that index from where the filter starts and stops at ``cap + 1`` entries, where the planner's
    estimate of a range condition on correlated columns would otherwise pick a scan of the table."""
    matched = _matched(where, joins, order).limit(cap + 1).subquery('t')
    statement: Select[Any] = select(func.count()).select_from(matched)
    n = await scalar_in_budget(
        session,
        statement,
        {**where.params, 'flt_project': project_id},
        COUNT_BUDGET_MS if budget_ms is None else budget_ms,
    )
    return Total.not_counted() if n is None else Total.of_count(int(n), cap)


class Explain(Executable, ClauseElement):
    """``EXPLAIN (FORMAT JSON) <statement>``: the planner's plan, nothing executed."""

    inherit_cache = False

    def __init__(self, statement: Executable) -> None:
        self.statement = statement


@compiles(Explain)
def _compile_explain(element: Explain, compiler: Any, **kw: Any) -> str:
    return 'EXPLAIN (FORMAT JSON) ' + str(compiler.process(element.statement, **kw))


async def estimate_matches(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    joins: str = '',
    params: Mapping[str, Any] | None = None,
    budget_ms: int = COUNT_BUDGET_MS,
) -> int | None:
    """The planner's row estimate of the items ``where`` matches (``EXPLAIN`` without ``ANALYZE``:
    planning only, 15b section 7 step 3), or ``None`` when planning ran over ``budget_ms``."""
    plan = await scalar_in_budget(
        session,
        Explain(_matched(where, joins)),
        {**where.params, **(params or {}), 'flt_project': project_id},
        budget_ms,
    )
    if plan is None:
        return None
    parsed = json.loads(plan) if isinstance(plan, str) else plan
    return int(parsed[0]['Plan']['Plan Rows'])
