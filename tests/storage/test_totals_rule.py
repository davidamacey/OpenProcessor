"""The capped-count rule of 15b section 5: a filter of summary keys is summed exactly from
``sum_items_now``; any other filter is counted, capped, inside a budget. Offline: the statements are
read as text; the differential against ``GROUP BY`` is ``tests/db/test_totals_differential.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError

from src.db.queries.item_filter import FilterScope, FilterSql
from src.db.queries.totals import count_items, exact_total_sql
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import TOTAL_CAP, Total


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID(int=1)
SCOPE = FilterScope(class_family=(3, 9), exclude_family=(4,), class_id_family=(5,))
SUMMARY_FILTERS: list[dict[str, Any]] = [
    {},
    {'class_names': ['car']},
    {'exclude_class_names': ['bus']},
    {'class_id': 5},
    {'class_source': 'human'},
    {'label_source': 'human'},
    {'label_validated': False},
    {'review_status': ['validated']},
    {'review_status': ['excluded']},
    {'class_names': ['car'], 'class_source': 'detector', 'label_validated': True},
]
NOT_SUMMARY_FILTERS: list[dict[str, Any]] = [
    {'review_status': ['pending']},
    {'review_status': ['dismissed']},
    {'origin': ['detector']},
    {'conf_min': 0.5},
    {'min_area': 0.1},
    {'max_rank': 1},
    {'needs_new_class': True},
    {'review_dismissed': True},
    {'import_id': str(uuid.uuid4())},
    {'detector_class_names': ['car']},
    {'min_blur_ratio': 0.4},
]


def _sql(**fields: Any):
    built = exact_total_sql(
        ItemFilter(**fields), SCOPE, project_id=PROJECT, holdout=False, excluded=False
    )
    if built is None:
        return None
    statement, params = built
    return ' '.join(str(statement.compile(dialect=postgresql.dialect())).split()), params


@pytest.mark.parametrize('fields', SUMMARY_FILTERS)
def test_a_filter_of_summary_keys_is_summed_exactly(fields: dict[str, Any]) -> None:
    built = _sql(**fields)
    assert built is not None
    sql, _params = built
    assert 'FROM sum_items_now' in sql
    assert 'sum(n)' in sql


@pytest.mark.parametrize('fields', NOT_SUMMARY_FILTERS)
def test_a_filter_that_reads_more_than_a_key_is_counted(fields: dict[str, Any]) -> None:
    assert _sql(**fields) is None


def test_a_name_the_registry_lacks_is_a_proposal_and_not_a_key() -> None:
    built = exact_total_sql(
        ItemFilter(class_names=['ghost']),
        FilterScope(proposal_names=('ghost',)),
        project_id=PROJECT,
        holdout=False,
        excluded=False,
    )
    assert built is None


def test_the_total_follows_the_visibility_of_the_list() -> None:
    sql, _ = _sql() or ('', {})
    assert 'NOT holdout' in sql
    assert 'NOT excluded' in sql
    shown = exact_total_sql(ItemFilter(), SCOPE, project_id=PROJECT, holdout=None, excluded=None)
    assert shown is not None
    text_shown = str(shown[0].compile(dialect=postgresql.dialect()))
    assert 'holdout' not in text_shown
    hidden = exact_total_sql(ItemFilter(), SCOPE, project_id=PROJECT, holdout=True, excluded=None)
    assert hidden is not None
    assert 'AND holdout' in str(hidden[0].compile(dialect=postgresql.dialect()))


def test_the_exact_statement_binds_its_values() -> None:
    built = _sql(class_source="x'; DROP TABLE items; --")
    assert built is not None
    sql, params = built
    assert 'DROP' not in sql
    assert "x'; DROP TABLE items; --" in params.values()


def test_total_states() -> None:
    assert Total.of_count(TOTAL_CAP + 1, TOTAL_CAP) == Total(TOTAL_CAP, capped=True)
    assert Total.of_count(7, TOTAL_CAP) == Total(7)
    assert Total.not_counted().as_wire() == {
        'total': 0,
        'total_capped': False,
        'total_unknown': True,
    }


class _Nested:
    def __init__(self, session: _Session) -> None:
        self._session = session

    async def __aenter__(self) -> None:
        self._session.events.append('savepoint')

    async def __aexit__(self, kind: Any, exc: Any, tb: Any) -> bool:
        self._session.events.append('rollback to savepoint' if exc else 'release')
        return False


class _Result:
    def __init__(self, value: int) -> None:
        self._value = value

    def scalar_one(self) -> int:
        return self._value


class _Session:
    def __init__(self, *, cancel: bool = False, count: int = 3) -> None:
        self.events: list[str] = []
        self._cancel = cancel
        self._count = count

    def begin_nested(self) -> _Nested:
        return _Nested(self)

    async def execute(self, statement: Any, params: Any = None) -> _Result:
        rendered = ' '.join(str(statement).split())
        self.events.append(rendered[:60])
        if self._cancel and rendered.startswith('SELECT count'):
            import psycopg.errors

            raise OperationalError('stmt', {}, psycopg.errors.QueryCanceled())
        return _Result(self._count)


def _count(session: _Session) -> Total:
    where = FilterSql('s.holdout = FALSE', {})
    return asyncio.run(
        asyncio.wait_for(
            count_items(cast('AsyncSession', session), PROJECT, where, cap=TOTAL_CAP), 10
        )
    )


def test_a_count_inside_its_budget_is_capped_and_resets_the_timeout() -> None:
    session = _Session(count=TOTAL_CAP + 1)
    assert _count(session) == Total(TOTAL_CAP, capped=True)
    assert session.events[0] == 'savepoint'
    assert session.events[1].startswith('SET LOCAL statement_timeout = 50')
    assert session.events[-1].startswith('SET LOCAL statement_timeout TO DEFAULT')


def test_a_count_over_its_budget_is_unknown_and_rolls_back_to_the_savepoint() -> None:
    session = _Session(cancel=True)
    assert _count(session) == Total.not_counted()
    assert 'rollback to savepoint' in session.events
    assert not any(e.startswith('SET LOCAL statement_timeout TO DEFAULT') for e in session.events)
