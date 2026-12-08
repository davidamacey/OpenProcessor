"""Presence and co-presence of the memories knowledge graph (``src/domain/graph_people.py``).

The formula of the plan's section 7.5: a shared event counts ``2^(-age / half_life)`` times ``1 / log2(1 + people)``
times ``1 + together_bonus`` when the pair is in one photo, and a person under a show-less rule counts less.
"""

from __future__ import annotations

import datetime as dt
import math

import pytest

from src.domain import graph_people as people
from src.domain.graph_model import SYMMETRIC, Relation
from src.domain.library_visibility import SHOW_LESS_WEIGHT


TODAY = dt.date(2026, 12, 4)
HALF_LIFE = 730
BONUS = 0.5


def _start(days_ago: int) -> dt.datetime:
    return dt.datetime.combine(TODAY - dt.timedelta(days=days_ago), dt.time(10, 0))


def _row(
    event: int, photo: int | None, persons: tuple[int, ...], *, days_ago: int = 0, shown: int = 4
):
    start = _start(days_ago)
    return people.PresenceRow(
        event,
        start,
        start + dt.timedelta(hours=2),
        shown if photo is not None else None,
        photo,
        persons,
    )


def _event(
    event: int,
    persons: tuple[int, ...],
    *,
    days_ago: int = 0,
    together: tuple[tuple[int, int], ...] = (),
) -> people.EventPresence:
    start = _start(days_ago)
    return people.EventPresence(
        event,
        start,
        start + dt.timedelta(hours=2),
        n_shown=4,
        photos=dict.fromkeys(persons, 2),
        together=dict.fromkeys(together, 1),
    )


def _co(show_less: frozenset[int] = frozenset()) -> people.CoPresence:
    return people.CoPresence(
        today=TODAY, half_life_days=HALF_LIFE, together_bonus=BONUS, show_less=show_less
    )


def _weight(rows: list[Relation], src: int, dst: int) -> float:
    return next(r.weight for r in rows if (r.src_key, r.dst_key) == (src, dst))


def test_a_person_in_enough_photos_is_present_with_the_share_of_the_shown_photos() -> None:
    rows = [_row(1, 10, (7,)), _row(1, 11, (7, 8)), _row(1, 12, (8,))]
    [event] = people.events_presence(rows, min_photos=2, excluded=frozenset())
    wanted = people.present_relations(event)
    by_person = {r.src_key: r for r in wanted}
    assert set(by_person) == {7, 8}
    seven = by_person[7]
    assert (seven.relation, seven.dst_key, seven.weight, seven.n_photos) == (
        'present_at',
        1,
        0.5,
        2,
    )
    assert seven.support == (1,)
    assert (seven.first_at, seven.last_at) == (_start(0), _start(0) + dt.timedelta(hours=2))


def test_a_person_below_the_photo_floor_is_not_present() -> None:
    rows = [_row(1, 10, (7,)), _row(1, 11, (7, 8))]
    [event] = people.events_presence(rows, min_photos=2, excluded=frozenset())
    assert [r.src_key for r in people.present_relations(event)] == [7]


def test_an_event_with_no_face_photo_is_present_with_nobody() -> None:
    rows = [_row(1, None, ()), _row(2, 20, (7,))]
    events = people.events_presence(rows, min_photos=1, excluded=frozenset())
    assert [e.event_key for e in events] == [1, 2]
    assert people.present_relations(events[0]) == []


def test_the_decay_halves_at_the_half_life() -> None:
    now, old = _co(), _co()
    now.add(_event(1, (1, 2), days_ago=0))
    old.add(_event(2, (1, 2), days_ago=HALF_LIFE))
    assert _weight(old.relations(), 1, 2) == pytest.approx(_weight(now.relations(), 1, 2) / 2)


def test_a_thirty_person_event_weighs_less_than_a_three_person_one() -> None:
    small, large = _co(), _co()
    small.add(_event(1, (1, 2, 3)))
    large.add(_event(1, tuple(range(1, 31))))
    assert _weight(large.relations(), 1, 2) < _weight(small.relations(), 1, 2)
    assert _weight(small.relations(), 1, 2) == pytest.approx(1 / math.log2(4))


def test_a_pair_in_one_photo_gets_the_together_bonus() -> None:
    apart, together = _co(), _co()
    apart.add(_event(1, (1, 2)))
    together.add(_event(1, (1, 2), together=((1, 2),)))
    assert _weight(together.relations(), 1, 2) == pytest.approx(
        _weight(apart.relations(), 1, 2) * (1 + BONUS)
    )


def test_the_bonus_is_counted_once_per_event_not_once_per_photo() -> None:
    one = _event(1, (1, 2))
    many = people.EventPresence(1, one.start_local, one.end_local, 4, dict(one.photos), {(1, 2): 3})
    a, b = _co(), _co()
    a.add(_event(1, (1, 2), together=((1, 2),)))
    b.add(many)
    assert _weight(a.relations(), 1, 2) == pytest.approx(_weight(b.relations(), 1, 2))


def test_symmetric_rows_come_in_pairs_with_the_same_values() -> None:
    co = _co()
    co.add(_event(1, (1, 2, 3)))
    rows = co.relations()
    assert 'with' in SYMMETRIC
    assert {r.relation for r in rows} == {'with'}
    assert len(rows) == 6
    for r in rows:
        mirror = next(m for m in rows if (m.src_key, m.dst_key) == (r.dst_key, r.src_key))
        assert (mirror.weight, mirror.n_events, mirror.n_days, mirror.n_photos) == (
            r.weight,
            r.n_events,
            r.n_days,
            r.n_photos,
        )
        assert mirror.support == r.support


def test_shared_events_add_up_with_their_counts_and_dates() -> None:
    co = _co()
    co.add(_event(1, (1, 2), days_ago=10, together=((1, 2),)))
    co.add(_event(2, (1, 2), days_ago=3))
    co.add(_event(3, (1, 2), days_ago=3))
    [row, _mirror] = sorted(co.relations(), key=lambda r: (r.src_key, r.dst_key))
    assert (row.n_events, row.n_days, row.n_photos) == (3, 2, 1)
    assert row.support == (1, 2, 3)
    assert row.first_at == _start(10)
    assert row.last_at == _start(3) + dt.timedelta(hours=2)


def test_a_person_under_show_less_is_down_weighted() -> None:
    plain, less, both = _co(), _co(frozenset({2})), _co(frozenset({1, 2}))
    for co in (plain, less, both):
        co.add(_event(1, (1, 2)))
    assert _weight(less.relations(), 1, 2) == pytest.approx(
        _weight(plain.relations(), 1, 2) * SHOW_LESS_WEIGHT
    )
    assert _weight(less.relations(), 2, 1) == _weight(less.relations(), 1, 2)
    assert _weight(both.relations(), 1, 2) == pytest.approx(
        _weight(plain.relations(), 1, 2) * SHOW_LESS_WEIGHT**2
    )


def test_a_lone_person_makes_no_pair() -> None:
    co = _co()
    co.add(_event(1, (1,)))
    assert co.relations() == []


def test_an_event_in_the_future_does_not_weigh_more_than_today() -> None:
    now, future = _co(), _co()
    now.add(_event(1, (1, 2), days_ago=0))
    future.add(_event(1, (1, 2), days_ago=-5))
    assert _weight(future.relations(), 1, 2) == _weight(now.relations(), 1, 2)


@pytest.mark.parametrize(
    ('named', 'days', 'important'),
    [(True, 0, True), (False, 3, True), (False, 2, False), (True, 5, True)],
)
def test_a_person_is_important_when_named_or_present_on_enough_days(
    named: bool, days: int, important: bool
) -> None:
    assert people.is_important(named=named, n_days=days, min_days=3) is important
