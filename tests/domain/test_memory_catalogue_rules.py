"""The catalogue rules, pure: the order of the kinds and the twin test at, under and over the limit."""

from __future__ import annotations

from src.domain.memory_catalogue import CATALOGUE_ORDER, earlier_kinds, is_twin


def test_the_order_is_calendar_birthday_holiday_trip_event() -> None:
    assert CATALOGUE_ORDER == ('calendar', 'birthday', 'holiday', 'trip', 'event')
    assert earlier_kinds('calendar') == ()
    assert earlier_kinds('trip') == ('calendar', 'birthday', 'holiday')
    assert earlier_kinds('event') == ('calendar', 'birthday', 'holiday', 'trip')
    assert earlier_kinds('period') == ()


def test_a_twin_shares_more_than_the_limit_of_the_smaller_set() -> None:
    stored = frozenset(range(10))
    at = frozenset(range(5, 15))  # 5 of 10: exactly the limit
    over = frozenset(range(4, 14))  # 6 of 10
    under = frozenset(range(6, 16))  # 4 of 10
    assert not is_twin(at, [stored], 0.5)
    assert is_twin(over, [stored], 0.5)
    assert not is_twin(under, [stored], 0.5)
    inside = frozenset(range(3))  # a small pool wholly inside a large memory
    assert is_twin(inside, [frozenset(range(100))], 0.5)
    assert is_twin(over, [frozenset({99}), stored], 0.5)
    assert not is_twin(over, [], 0.5)
