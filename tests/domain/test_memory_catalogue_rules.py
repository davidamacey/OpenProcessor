"""The catalogue rules, pure: the order of the kinds and the twin test at, under and over the limit."""

from __future__ import annotations

from src.domain.memory_catalogue import (
    CATALOGUE_ORDER,
    RE_CUT_KINDS,
    Supersession,
    earlier_kinds,
    is_twin,
    supersession,
)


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


def test_only_the_kinds_whose_subject_is_an_event_key_are_reconciled() -> None:
    assert RE_CUT_KINDS == ('trip', 'event')


def _orphans(**sets: range) -> dict[int, frozenset[int]]:
    return {int(k[1:]): frozenset(v) for k, v in sets.items()}


def test_a_new_subject_takes_over_the_orphan_that_shares_more_than_the_limit() -> None:
    orphans = _orphans(k7=range(10))
    over = {'event:9': frozenset(range(4, 14))}  # 6 of 10 of the smaller set
    assert supersession(over, {'event:9'}, orphans, 0.5) == Supersession(
        {'event:9': 7}, frozenset()
    )
    at = {'event:9': frozenset(range(5, 15))}  # exactly the limit is not over it
    assert supersession(at, {'event:9'}, orphans, 0.5) == Supersession({}, frozenset())
    under = {'event:9': frozenset(range(6, 16))}
    assert supersession(under, {'event:9'}, orphans, 0.5) == Supersession({}, frozenset())


def test_the_best_overlap_wins_and_an_orphan_is_taken_once() -> None:
    orphans = _orphans(k1=range(10), k2=range(100, 110))
    pools = {
        'a': frozenset(range(10)) | frozenset(range(100, 104)),  # all of k1, 4 of 10 of k2
        'b': frozenset(range(100, 110)),
    }
    found = supersession(pools, {'a', 'b'}, orphans, 0.3)
    assert found.rekeyed == {'a': 1, 'b': 2}
    assert found.retired == frozenset()


def test_an_orphan_no_new_subject_can_take_is_retired_and_one_under_a_stored_subject_too() -> None:
    orphans = _orphans(k1=range(10), k2=range(10))  # two stored memories of one event: a merge
    pools = {'a': frozenset(range(10)), 'kept': frozenset(range(10))}
    found = supersession(pools, {'a'}, orphans, 0.5)  # 'kept' already has its stored memory
    assert found.rekeyed == {'a': 1}
    assert found.retired == {2}
    only_stored = supersession({'kept': frozenset(range(10))}, set(), orphans, 0.5)
    assert only_stored == Supersession({}, frozenset({1, 2}))


def test_an_orphan_that_overlaps_no_candidate_is_left_to_the_age_cut() -> None:
    far = supersession({'a': frozenset({1, 2})}, {'a'}, _orphans(k1=range(50, 60)), 0.5)
    assert far == Supersession({}, frozenset())
    assert supersession({}, set(), _orphans(k1=range(3)), 0.5) == Supersession({}, frozenset())
