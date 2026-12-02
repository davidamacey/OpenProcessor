"""The phone feed's decisions with no database: the view rule's statement, the ack parser and the
decision each mark becomes on the wire.

The same rules on a real PostgreSQL are in ``tests/phone/test_sync_feed.py`` and
``tests/phone/test_sync_view_rules.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_visibility import ARCHIVED, SHOWN, VISIBILITY_SQL, ActiveRule
from src.services.phone import view


PROJECT = uuid.UUID(int=3)
PERSON = ActiveRule(1, 'person', 'hide', {'entity_key': 7}, person_key=7)
LESS = ActiveRule(2, 'class', 'show_less', {'class_name': 'car'})


class _Result:
    def __init__(self, keys: list[int]) -> None:
        self._keys = keys

    def scalars(self) -> list[int]:
        return self._keys


class _Session:
    """Answers every statement with ``keys`` and keeps what it was asked."""

    def __init__(self, keys: list[int]) -> None:
        self.keys = keys
        self.asked: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> _Result:
        self.asked.append((str(statement), params))
        return _Result(self.keys)


def _scope(*rules: ActiveRule) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store', exclusion_rules=rules)


# --- the view rule (INTERFACE section 6) -------------------------------------------------------------


def test_with_no_rule_the_view_is_the_visibility_test_alone() -> None:
    where, params = view.phone_where(_scope())
    assert where == [f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})']
    assert params == {}


def test_a_hide_rule_adds_the_view_clauses_and_a_show_less_rule_adds_none() -> None:
    where, params = view.phone_where(_scope(PERSON, LESS))
    assert where[0] == f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})'
    assert len(where) == 2
    assert where[1].startswith('NOT (')
    assert 'analysis_ledger' in where[1]  # a person rule fails closed on unprocessed photos
    assert params
    assert all(name.startswith(view.PHONE_VIEW_PREFIX) for name in params)
    assert view.phone_where(_scope(LESS))[0] == where[:1]


def test_the_keys_are_read_in_one_statement_by_the_primary_key() -> None:
    session = _Session([5, 3])
    kept = asyncio.run(view.phone_view_keys(session, _scope(PERSON), [3, 5, 9, 3]))  # type: ignore[arg-type]
    assert kept == {3, 5}
    ((sql, params),) = session.asked
    assert 's.photo_key = ANY(CAST(:keys AS bigint[]))' in sql
    assert f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})' in sql
    assert params['keys'] == [3, 5, 9]


def test_no_keys_reads_nothing() -> None:
    session = _Session([1])
    assert asyncio.run(view.phone_view_keys(session, _scope(), [])) == set()  # type: ignore[arg-type]
    assert session.asked == []
