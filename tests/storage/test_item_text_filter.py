"""The ``item_text`` filter family: the words of an item's crop OCR lines (15b section 8, "Words").

Offline: the statement shape, the word rules and the resolve step over a recording session. What only
a server answers (words found, case folding, two projects, the plan on X25) is in
``tests/db/test_item_text_words.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter import FAMILIES, PENDING, FilterScope, item_filter_sql
from src.db.repos import item_reads
from src.db.repos.text_search import FUZZY_CANDIDATES_MAX, TextIsolationFaultError, word_item_keys
from src.domain.item_filter import ItemFilter
from src.domain.item_text import item_text_words


_PROJECT = uuid.UUID(int=1)


class _Session:
    """Answers each ``execute`` with the next row and records the statement and its values."""

    def __init__(self, *rows: dict[str, Any]) -> None:
        self.sql: list[str] = []
        self.params: list[dict[str, Any]] = []
        self._rows = list(rows)

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.sql.append(' '.join(str(statement.compile(dialect=postgresql.dialect())).split()))
        self.params.append(dict(params or {}))
        row = SimpleNamespace(**self._rows.pop(0))
        return SimpleNamespace(one=lambda: row)


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 10))


def _scope(words: tuple[str, ...], keys: tuple[int, ...] | None) -> FilterScope:
    return FilterScope(item_words=words, item_words_keys=keys)


def test_item_text_is_a_family_of_the_record_not_a_pending_field() -> None:
    assert 'item_text' in FAMILIES['item_text'].fields
    assert all('item_text' not in fields for fields in PENDING.values())


def test_a_resolved_word_list_names_its_keys() -> None:
    sql = item_filter_sql(ItemFilter(item_text='smith mot'), _scope(('SMITH', 'MOT'), (7, 3)))
    assert sql.where == 's.item_key = ANY(CAST(:flt0 AS bigint[]))'
    assert sql.params == {'flt0': [7, 3]}


def test_a_word_list_that_named_no_item_matches_no_item() -> None:
    sql = item_filter_sql(ItemFilter(item_text='smith'), _scope(('SMITH',), ()))
    assert sql.where == 's.item_key = ANY(CAST(:flt0 AS bigint[]))'
    assert sql.params == {'flt0': []}


def test_without_keys_the_per_item_test_reads_the_words_by_primary_key() -> None:
    sql = item_filter_sql(ItemFilter(item_text='smith'), _scope(('SMITH',), None))
    assert sql.where == 'txt.line_text_has(s.item_key, CAST(:flt0 AS text[]))'
    assert sql.params == {'flt0': ['SMITH']}


def test_the_words_are_bound_never_written_into_the_text() -> None:
    sql = item_filter_sql(ItemFilter(item_text="x'; DROP TABLE items; --"), _scope(("X'",), None))
    assert 'DROP' not in sql.where
    assert "X'" in str(sql.params.values())


def test_an_item_text_with_no_resolved_words_is_refused() -> None:
    with pytest.raises(ValueError, match='resolve_scope'):
        item_filter_sql(ItemFilter(item_text='abc'), FilterScope())


def test_a_filter_without_item_text_adds_no_clause() -> None:
    assert item_filter_sql(ItemFilter(), _scope(('ABC',), (1,))).where == ''


def test_the_words_are_upper_case_letters_and_digits_in_order_without_repeats() -> None:
    assert item_text_words('Smith-motors, smith 42!') == ('SMITH', 'MOTORS', '42')


@pytest.mark.parametrize('q', ['', '!!! ??', ' _ '])
def test_a_text_with_no_letter_or_digit_is_refused(q: str) -> None:
    with pytest.raises(ValueError, match='item_text must contain a letter or digit'):
        item_text_words(q)


def test_more_than_sixteen_distinct_words_or_a_word_over_sixty_four_characters_is_refused() -> None:
    assert len(item_text_words(' '.join(f'w{n}' for n in range(16)))) == 16
    with pytest.raises(ValueError, match='16 words'):
        item_text_words(' '.join(f'w{n}' for n in range(17)))
    with pytest.raises(ValueError, match='64 characters'):
        item_text_words('a' * 65)


def test_a_probe_of_a_short_longest_word_asks_nothing() -> None:
    session = _Session()
    assert _run(word_item_keys(cast('Any', session), ('AB', 'C'))) is None
    assert session.sql == []


def test_a_probe_returns_the_visible_keys_newest_first() -> None:
    session = _Session({'n': 2, 'visible': 2, 'keys': [9, 4]})
    assert _run(word_item_keys(cast('Any', session), ('SMITH',))) == (9, 4)
    assert 'txt.word_items(' in session.sql[0]
    assert session.params[0] == {'words': ['SMITH'], 'cap': FUZZY_CANDIDATES_MAX}


def test_a_probe_that_reached_the_cap_returns_no_keys() -> None:
    row = {'n': FUZZY_CANDIDATES_MAX, 'visible': FUZZY_CANDIDATES_MAX, 'keys': []}
    assert _run(word_item_keys(cast('Any', _Session(row)), ('SMITH',))) is None


def test_a_key_of_another_project_is_an_isolation_fault() -> None:
    session = _Session({'n': 2, 'visible': 1, 'keys': [9]})
    with pytest.raises(TextIsolationFaultError):
        _run(word_item_keys(cast('Any', session), ('SMITH',)))


def test_resolve_scope_reads_the_words_only_for_a_filter_that_sets_item_text() -> None:
    plain = _Session()
    assert _run(
        item_reads.resolve_scope(cast('Any', plain), _PROJECT, ItemFilter())
    ) == FilterScope(project_id=_PROJECT)
    assert plain.sql == []
    session = _Session({'n': 1, 'visible': 1, 'keys': [5]})
    scope = _run(
        item_reads.resolve_scope(cast('Any', session), _PROJECT, ItemFilter(item_text='smi mot'))
    )
    assert scope.item_words == ('SMI', 'MOT')
    assert scope.item_words_keys == (5,)


def test_resolve_scope_refuses_a_text_with_no_word_before_it_reads() -> None:
    session = _Session()
    with pytest.raises(ValueError, match='letter or digit'):
        _run(item_reads.resolve_scope(cast('Any', session), _PROJECT, ItemFilter(item_text='?!')))
    assert session.sql == []


def test_a_short_word_resolves_to_the_per_item_test() -> None:
    session = _Session()
    scope = _run(
        item_reads.resolve_scope(cast('Any', session), _PROJECT, ItemFilter(item_text='ab'))
    )
    assert scope.item_words == ('AB',)
    assert scope.item_words_keys is None
    assert session.sql == []


def test_a_word_probe_that_named_the_cap_leaves_the_total_to_the_budgeted_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-item test reads every item, so the capped count over it is whole; when that count
    runs over its budget the total is served unknown, never as a number."""
    from src.db.queries import totals
    from src.db.queries.item_filter import FilterSql

    async def over_budget(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(totals, 'scalar_in_budget', over_budget)
    where = item_filter_sql(ItemFilter(item_text='plate'), _scope(('PLATE',), None))
    assert 'line_text_has' in where.where  # the broad probe's predicate, not a list of keys

    found = _run(
        totals.count_items(cast('Any', object()), _PROJECT, FilterSql(where.where, {}), cap=10_000)
    )

    assert (found.unknown, found.n) == (True, 0)
