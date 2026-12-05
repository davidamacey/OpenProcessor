"""The catalogue rules, pure: the order of the kinds and the twin test at, under and over the limit."""

from __future__ import annotations

from src.domain.memory_catalogue import (
    AGGREGATE_KINDS,
    CATALOGUE_ORDER,
    PRIMARY_KINDS,
    RE_CUT_KINDS,
    Supersession,
    earlier_kinds,
    is_twin,
    rules_are_older,
    supersession,
    yields_to,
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


def _supersede(
    pools: dict[str, frozenset[int]],
    fresh: set[str],
    orphans: dict[int, frozenset[int]],
    max_overlap: float,
    *,
    own: dict[str, int] | None = None,
    surfaced: frozenset[int] = frozenset(),
) -> Supersession:
    return supersession(pools, fresh, orphans, max_overlap, own=own or {}, surfaced=surfaced)


def _orphans(**sets: range) -> dict[int, frozenset[int]]:
    return {int(k[1:]): frozenset(v) for k, v in sets.items()}


def test_a_new_subject_takes_over_the_orphan_that_shares_more_than_the_limit() -> None:
    orphans = _orphans(k7=range(10))
    over = {'event:9': frozenset(range(4, 14))}  # 6 of 10 of the smaller set
    assert _supersede(over, {'event:9'}, orphans, 0.5) == Supersession({'event:9': 7}, frozenset())
    at = {'event:9': frozenset(range(5, 15))}  # exactly the limit is not over it
    assert _supersede(at, {'event:9'}, orphans, 0.5) == Supersession({}, frozenset())
    under = {'event:9': frozenset(range(6, 16))}
    assert _supersede(under, {'event:9'}, orphans, 0.5) == Supersession({}, frozenset())


def test_the_best_overlap_wins_and_an_orphan_is_taken_once() -> None:
    orphans = _orphans(k1=range(10), k2=range(100, 110))
    pools = {
        'a': frozenset(range(10)) | frozenset(range(100, 104)),  # all of k1, 4 of 10 of k2
        'b': frozenset(range(100, 110)),
    }
    found = _supersede(pools, {'a', 'b'}, orphans, 0.3)
    assert found.rekeyed == {'a': 1, 'b': 2}
    assert found.retired == frozenset()


def test_an_orphan_no_new_subject_can_take_is_retired_and_one_under_a_stored_subject_too() -> None:
    orphans = _orphans(k1=range(10), k2=range(10))  # two stored memories of one event: a merge
    pools = {'a': frozenset(range(10)), 'kept': frozenset(range(10))}
    found = _supersede(pools, {'a'}, orphans, 0.5)  # 'kept' already has its stored memory
    assert found.rekeyed == {'a': 1}
    assert found.retired == {2}
    only_stored = _supersede({'kept': frozenset(range(10))}, set(), orphans, 0.5)
    assert only_stored == Supersession({}, frozenset({1, 2}))


def test_an_orphan_that_overlaps_no_candidate_is_left_to_the_age_cut() -> None:
    far = _supersede({'a': frozenset({1, 2})}, {'a'}, _orphans(k1=range(50, 60)), 0.5)
    assert far == Supersession({}, frozenset())
    assert _supersede({}, set(), _orphans(k1=range(3)), 0.5) == Supersession({}, frozenset())


TWINS = frozenset(range(10))


def test_twins_of_a_stored_subject_keep_the_surfaced_one_and_retire_the_other() -> None:
    # key 1 is the older orphan, key 5 the memory the candidate 'kept' has stored: the same photos
    orphans = _orphans(k1=range(10))
    pools = {'kept': TWINS}
    seen_old = _supersede(pools, set(), orphans, 0.5, own={'kept': 5}, surfaced=frozenset({1}))
    assert seen_old == Supersession(
        {'kept': 1}, frozenset({5})
    )  # the shown orphan takes the subject
    seen_new = _supersede(pools, set(), orphans, 0.5, own={'kept': 5}, surfaced=frozenset({5}))
    assert seen_new == Supersession({}, frozenset({1}))  # the shown stored memory stays


def test_twins_neither_or_both_shown_keep_the_older_one() -> None:
    orphans = _orphans(k1=range(10))
    pools = {'kept': TWINS}
    for shown in (frozenset(), frozenset({1, 5})):
        older_orphan = _supersede(pools, set(), orphans, 0.5, own={'kept': 5}, surfaced=shown)
        assert older_orphan == Supersession({'kept': 1}, frozenset({5}))
    older_stored = _supersede(pools, set(), _orphans(k9=range(10)), 0.5, own={'kept': 5})
    assert older_stored == Supersession({}, frozenset({9}))


def test_a_memory_a_person_touched_wins_and_its_twin_is_retired_even_if_shown() -> None:
    # a touched stored memory is not in ``own``: the orphan is retired although it was shown
    found = _supersede({'kept': TWINS}, set(), _orphans(k1=range(10)), 0.5, surfaced=frozenset({1}))
    assert found == Supersession({}, frozenset({1}))


def test_a_shown_twin_of_a_taken_over_pair_is_the_one_a_new_subject_takes() -> None:
    orphans = _orphans(k1=range(10), k2=range(10))  # two stored memories of one event, k2 was shown
    found = _supersede({'a': TWINS}, {'a'}, orphans, 0.5, surfaced=frozenset({2}))
    assert found == Supersession({'a': 2}, frozenset({1}))


def test_a_shown_orphan_is_kept_when_the_own_memory_is_only_one_of_two_contenders() -> None:
    # k1 older and k2 shown both twin 'kept''s stored 7: the shown one survives, the others go
    orphans = _orphans(k1=range(10), k2=range(10))
    found = _supersede(
        {'kept': TWINS}, set(), orphans, 0.5, own={'kept': 7}, surfaced=frozenset({2})
    )
    assert found == Supersession({'kept': 2}, frozenset({1, 7}))


def test_an_aggregate_yields_to_every_primary_kind_and_to_the_aggregates_before_it() -> None:
    assert yields_to('person') == {*PRIMARY_KINDS, 'trip'}
    assert yields_to('period') == {*PRIMARY_KINDS, *AGGREGATE_KINDS[:-1]}
    assert 'person' not in yields_to('trip')
    assert yields_to('trip') == set(PRIMARY_KINDS)


def test_a_primary_kind_yields_to_nothing_and_no_kind_yields_to_itself() -> None:
    for kind in PRIMARY_KINDS:
        assert yields_to(kind) == frozenset()
    for kind in AGGREGATE_KINDS:
        assert kind not in yields_to(kind)
    assert not set(PRIMARY_KINDS) & set(AGGREGATE_KINDS)
    assert set(CATALOGUE_ORDER) <= {*PRIMARY_KINDS, *AGGREGATE_KINDS}


def test_a_memory_made_under_an_older_version_of_the_rules_is_older() -> None:
    assert rules_are_older('memories/4', 'memories/5')
    assert rules_are_older('memories/5', 'memories/12')  # numbers, not text
    assert not rules_are_older('memories/5', 'memories/5')
    assert not rules_are_older('memories/6', 'memories/5')
    assert rules_are_older('', 'memories/5')  # a version nobody can read is not trusted
    assert rules_are_older('memories/x', 'memories/5')
