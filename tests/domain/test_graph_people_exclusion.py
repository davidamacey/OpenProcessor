"""An excluded person is no presence node: no ``present_at``, no ``with`` (knowledge graph plan, section 11)."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from src.domain import graph_people as people


TODAY = dt.date(2026, 12, 4)
START = dt.datetime.fromisoformat('2026-12-01T10:00')


def _rows() -> list[people.PresenceRow]:
    end = START + dt.timedelta(hours=1)
    return [
        people.PresenceRow(1, START, end, 2, 10, (1, 2, 3)),
        people.PresenceRow(1, START, end, 2, 11, (1, 2, 3)),
    ]


def test_an_excluded_person_has_no_present_at_row() -> None:
    [event] = people.events_presence(_rows(), min_photos=1, excluded=frozenset({2}))
    assert sorted(r.src_key for r in people.present_relations(event)) == [1, 3]


def test_an_excluded_person_is_in_no_pair_and_does_not_count_as_a_guest() -> None:
    [event] = people.events_presence(_rows(), min_photos=1, excluded=frozenset({2}))
    co = people.CoPresence(
        today=TODAY, half_life_days=730, together_bonus=0.5, show_less=frozenset()
    )
    co.add(event)
    keys = {(r.src_key, r.dst_key) for r in co.relations()}
    assert keys == {(1, 3), (3, 1)}
    [row] = [r for r in co.relations() if r.src_key == 1]
    # two people present: the weight is that of a two-person event, so 2 does not dilute it (the event is three days old)
    assert row.weight == pytest.approx(1.5 / math.log2(3) * 2 ** (-3 / 730))


def test_excluding_everyone_leaves_an_empty_event() -> None:
    [event] = people.events_presence(_rows(), min_photos=1, excluded=frozenset({1, 2, 3}))
    assert people.present_relations(event) == []
    co = people.CoPresence(
        today=TODAY, half_life_days=730, together_bonus=0.5, show_less=frozenset()
    )
    co.add(event)
    assert co.relations() == []
