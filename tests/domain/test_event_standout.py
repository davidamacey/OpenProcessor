"""Which events stand out, from made-up libraries (pure, no database)."""

from __future__ import annotations

import datetime as dt

from src.domain.event_standout import EventFacts, standouts, usual_day
from src.schemas.curation.memories_profile import MemoriesProfileBody, StandoutBar


BAR = MemoriesProfileBody().standout
DAY0 = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)


def _event(key: int, day: int, photos: int = 20, **more: object) -> EventFacts:
    start = DAY0 + dt.timedelta(days=day)
    return EventFacts(key, 'event', start, start + dt.timedelta(hours=2), photos, **more)  # type: ignore[arg-type]


def _routine(n: int = 30) -> list[EventFacts]:
    return [_event(100 + d, d) for d in range(n)]


def test_a_routine_day_is_not_notable() -> None:
    found = standouts(_routine(), BAR)
    assert not any(s.notable for s in found.values())


def test_an_outing_away_from_home_is_notable() -> None:
    events = [*_routine(), _event(1, 40, away_from_home=True)]
    assert standouts(events, BAR)[1].notable


def test_a_trip_and_the_events_inside_it_are_notable() -> None:
    trip = EventFacts(2, 'trip', DAY0, DAY0 + dt.timedelta(days=4), 90)
    inside = _event(3, 1, in_trip=True)
    found = standouts([*_routine(), trip, inside], BAR)
    assert found[2].notable
    assert found[3].notable


def test_a_day_with_far_more_photos_than_the_usual_day_is_notable() -> None:
    events = [*_routine(), _event(1, 40, photos=20 * 4 + 20)]
    assert standouts(events, BAR)[1].notable


def test_a_slightly_busy_day_is_not_notable() -> None:
    events = [*_routine(), _event(1, 40, photos=30)]
    assert not standouts(events, BAR)[1].notable


def test_a_rare_place_with_named_people_is_notable_where_either_alone_is_not() -> None:
    base = _routine()
    rare = [*base, _event(1, 40, place_label='Somewhere')]
    people = [*base, _event(1, 40, named_people=2)]
    both = [*base, _event(1, 40, place_label='Somewhere', named_people=2)]
    assert not standouts(rare, BAR)[1].notable
    assert not standouts(people, BAR)[1].notable
    assert standouts(both, BAR)[1].notable


def test_a_place_shared_by_many_events_is_not_rare() -> None:
    home = [_event(200 + d, d, place_label='Home town') for d in range(30)]
    found = standouts([*home, _event(1, 40, named_people=2, place_label='Home town')], BAR)
    assert found[1].terms['place'] == 0.0
    assert not found[1].notable


def test_a_stay_over_several_days_scores_on_its_span() -> None:
    long = EventFacts(1, 'event', DAY0, DAY0 + dt.timedelta(days=3), 20)
    found = standouts([*_routine(), long], BAR)
    assert found[1].terms['span'] == 1.0


def test_the_usual_day_is_the_median_of_the_days_with_photos() -> None:
    events = [_event(1, 0, 10), _event(2, 0, 10), _event(3, 1, 30), _event(4, 2, 40)]
    assert usual_day(events) == 30.0
    assert usual_day([]) == 0.0


def test_every_number_of_the_bar_changes_the_answer() -> None:
    events = [*_routine(), _event(1, 40, photos=100)]
    assert standouts(events, BAR)[1].notable
    strict = StandoutBar(threshold=5.0)
    assert not standouts(events, strict)[1].notable
    flat = StandoutBar(weight_volume=0.0)
    assert not standouts(events, flat)[1].notable
