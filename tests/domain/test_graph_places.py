"""The places of the memories knowledge graph without a database (``src/domain/graph_places.py``):
the location ladder, the frequent places, residences and work places, and the human setting
(``knowledge_graph_plan.md`` sections 7.1 and 7.2). Every position is synthetic."""

from __future__ import annotations

import datetime as dt

from src.domain import graph_places as gp
from src.domain.graph_places import (
    Cell,
    EventPlaces,
    HomeSetting,
    Neighbour,
    Neighbours,
    PlaceCount,
    PlaceIds,
    PlaceRules,
)


RULES = PlaceRules(
    frequent_min_days=3,
    frequent_min_span_days=14,
    home_min_days=4,
    home_min_span_days=30,
    interpolate_hours=36,
    interpolate_km=100,
)
HOUSE = (10.000, 20.000)
HOUSE_2 = (10.500, 20.500)  # about 77 km from HOUSE
OFFICE = (10.100, 20.100)  # about 15 km from HOUSE
TOWN = PlaceIds('XX', '01', 111)
TOWN_2 = PlaceIds('XX', '02', 222)
START = dt.datetime.fromisoformat('2020-01-01T12:00')


def _day(n: int) -> dt.date:
    return dt.date(2020, 1, 1) + dt.timedelta(days=n)


def _cells(
    where: tuple[float, float],
    days: list[int],
    *,
    night: int = 0,
    photos: int = 2,
    place: PlaceIds | None = TOWN,
) -> list[Cell]:
    return [Cell(_day(d), where[0], where[1], photos, night, place) for d in days]


def _plan(cells: list[Cell], setting: HomeSetting | None = None) -> list[gp.PlaceFact]:
    positions = gp.unique_positions(cells)
    # each far-apart position is its own cluster; the stage uses DBSCAN, whose labels have the same shape
    labels = {p: i for i, p in enumerate(positions)}
    return gp.plan_places(gp.clusters_of(cells, labels), RULES, setting)


# --- the ladder -------------------------------------------------------------------------------------------------


def _event(*, located: int = 0, places: tuple[PlaceCount, ...] = ()) -> EventPlaces:
    return EventPlaces(
        7,
        START,
        START + dt.timedelta(hours=2),
        HOUSE if located else None,
        located,
        places,
    )


def _near(before_h: float | None, after_h: float | None, *, apart: float = 0.2) -> Neighbours:
    end = START + dt.timedelta(hours=2)
    before = (
        None
        if before_h is None
        else Neighbour(START - dt.timedelta(hours=before_h), (10.0, 20.0), TOWN)
    )
    after = (
        None
        if after_h is None
        else Neighbour(end + dt.timedelta(hours=after_h), (10.0 + apart, 20.0), TOWN_2)
    )
    return Neighbours(before, after)


def test_an_event_with_located_photos_is_located_at_its_majority_place() -> None:
    event = _event(located=5, places=(PlaceCount(TOWN, 3), PlaceCount(TOWN_2, 2)))
    fact = gp.locate(event, None, RULES)
    assert fact is not None
    assert (fact.basis, fact.ids, fact.photos) == ('located', TOWN, 3)
    assert fact.weight == 0.6
    assert fact.centre == HOUSE


def test_located_photos_without_a_place_still_give_a_located_fact_with_no_place() -> None:
    fact = gp.locate(_event(located=2, places=(PlaceCount(None, 2),)), None, RULES)
    assert fact is not None
    assert (fact.basis, fact.ids) == ('located', None)


def test_an_estimate_never_beats_a_located_photo() -> None:
    event = _event(located=1, places=(PlaceCount(TOWN, 1),))
    fact = gp.locate(event, _near(1, 1), RULES)
    assert fact is not None
    assert fact.basis == 'located'


def test_an_event_is_estimated_from_located_photos_on_both_sides() -> None:
    fact = gp.locate(_event(), _near(10, 20), RULES)
    assert fact is not None
    assert (fact.basis, fact.photos, fact.weight) == ('estimated', 0, gp.ESTIMATED_WEIGHT)
    assert fact.centre == (10.0, 20.0), 'the nearer neighbour when they are not both close'
    assert fact.ids == TOWN


def test_the_estimate_is_the_midpoint_when_both_neighbours_are_within_six_hours() -> None:
    fact = gp.locate(_event(), _near(5, 6, apart=0.2), RULES)
    assert fact is not None
    assert fact.centre == (10.1, 20.0)


def test_the_estimate_takes_the_later_neighbour_when_it_is_nearer() -> None:
    fact = gp.locate(_event(), _near(30, 12), RULES)
    assert fact is not None
    assert fact.ids == TOWN_2


def test_an_estimate_needs_both_neighbours_within_36_hours() -> None:
    assert gp.locate(_event(), _near(36, 36), RULES) is not None
    assert gp.locate(_event(), _near(36.5, 1), RULES) is None
    assert gp.locate(_event(), _near(1, 36.5), RULES) is None
    assert gp.locate(_event(), _near(None, 1), RULES) is None
    assert gp.locate(_event(), _near(1, None), RULES) is None
    assert gp.locate(_event(), None, RULES) is None


def test_an_estimate_needs_the_neighbours_less_than_100_km_apart() -> None:
    assert gp.locate(_event(), _near(1, 1, apart=0.8), RULES) is not None  # about 89 km
    assert gp.locate(_event(), _near(1, 1, apart=0.95), RULES) is None  # about 105 km


# --- frequent places, residences, work -------------------------------------------------------------------------


def test_a_residence_needs_a_share_of_nights_and_a_span() -> None:
    nights = _cells(HOUSE, [0, 10, 20, 35], night=1)
    assert [f.kind for f in _plan(nights)] == ['home']
    assert [f.kind for f in _plan(_cells(HOUSE, [0, 10, 20, 35], night=0))] != ['home'], (
        'no night photo, no residence'
    )
    short = _cells(HOUSE, [0, 5, 10, 20], night=1)  # span 20 < 30
    assert [f.kind for f in _plan(short)] == ['frequent']
    few = _cells(HOUSE, [0, 20, 40], night=1)  # 3 days < 4
    assert [f.kind for f in _plan(few)] == ['frequent']


def test_a_place_needs_three_days_over_two_weeks_to_be_frequent() -> None:
    assert _plan(_cells(HOUSE, [0, 20])) == []
    assert _plan(_cells(HOUSE, [0, 5, 10])) == []
    assert len(_plan(_cells(HOUSE, [0, 8, 14]))) == 1


def test_the_place_with_the_most_nights_is_the_home_and_a_daytime_place_is_not() -> None:
    cells = _cells(OFFICE, list(range(0, 90, 3)), night=0) + _cells(
        HOUSE, [0, 10, 20, 40, 60], night=1
    )
    kinds = {f.centre: f.kind for f in _plan(cells)}
    assert kinds[HOUSE] == 'home'
    assert kinds[OFFICE] in ('work', 'frequent')


def test_a_single_residence_is_open_at_both_ends() -> None:
    (home,) = _plan(_cells(HOUSE, [0, 10, 20, 35], night=1))
    assert (home.active_from, home.active_to) == (None, None)
    assert (home.first_seen, home.last_seen, home.visit_days) == (_day(0), _day(35), 4)
    assert home.source == 'inferred'
    assert home.within == 'locality:111'
    assert home.country == 'XX'
    assert gp.home_model([home], None, None).at(dt.date(1990, 1, 1)) == HOUSE
    assert gp.home_model([home], None, None).at(dt.date(2040, 1, 1)) == HOUSE


def test_a_work_place_is_active_60_days_either_side_of_its_visits() -> None:
    weekdays = [d for d in range(120) if _day(d).weekday() < 5][::4]
    (work,) = _plan(_cells(OFFICE, weekdays))
    assert work.kind == 'work'
    assert work.active_from == _day(weekdays[0]) - dt.timedelta(60)
    assert work.active_to == _day(weekdays[-1]) + dt.timedelta(60)


def test_work_is_a_frequent_place_visited_on_weekdays_in_daytime() -> None:
    weekdays = [d for d in range(120) if _day(d).weekday() < 5][::4]
    weekend = [d for d in range(120) if _day(d).weekday() >= 5][::4]
    assert _plan(_cells(OFFICE, weekdays))[0].kind == 'work'
    assert _plan(_cells(OFFICE, weekend))[0].kind == 'frequent'
    nights = _cells(OFFICE, weekdays, night=2, photos=2)  # every photo at night
    assert _plan(nights)[0].kind != 'work'


def test_a_move_of_house_gives_two_ranged_homes() -> None:
    cells = _cells(HOUSE, [0, 30, 60, 90, 120], night=1) + _cells(
        HOUSE_2, [400, 430, 460, 490, 520], night=1, place=TOWN_2
    )
    homes = sorted((f for f in _plan(cells) if f.kind == 'home'), key=lambda f: f.centre)
    assert [h.centre for h in homes] == [HOUSE, HOUSE_2]
    first, second = homes
    assert first.active_from is None, 'the first home is open at its start'
    assert second.active_to is None, 'the last home is open at its end'
    assert second.active_from == _day(400) - dt.timedelta(60)
    assert first.active_to == second.active_from - dt.timedelta(days=1), 'the second takes over'
    model = gp.home_model(homes, None, None)
    assert model.at(_day(100)) == HOUSE
    assert model.at(_day(450)) == HOUSE_2


def test_a_gap_between_two_homes_belongs_to_the_earlier_one() -> None:
    cells = _cells(HOUSE, [0, 30, 60, 90, 120], night=1) + _cells(
        HOUSE_2, [800, 830, 860, 890, 920], night=1, place=TOWN_2
    )
    first, second = sorted((f for f in _plan(cells) if f.kind == 'home'), key=lambda f: f.centre)
    model = gp.home_model([first, second], None, None)
    assert model.at(_day(500)) == HOUSE, 'no day between the moves is without a home'
    assert model.at(_day(740)) == HOUSE_2
    assert model.at(_day(5000)) == HOUSE_2


def test_a_second_place_under_the_first_homes_range_is_not_a_second_home() -> None:
    cells = _cells(HOUSE, [0, 30, 60, 90, 120, 150, 180], night=1) + _cells(
        HOUSE_2, [10, 70, 130, 190], night=1
    )
    assert [f.centre for f in _plan(cells) if f.kind == 'home'] == [HOUSE]


def test_clusters_merge_within_one_and_a_half_kilometres() -> None:
    near = (HOUSE[0] + 0.01, HOUSE[1])  # about 1.1 km
    far = (HOUSE[0] + 0.03, HOUSE[1])  # about 3.3 km
    cells = _cells(HOUSE, [0, 10, 20], night=1) + _cells(near, [5, 15, 25], night=1)
    cells += _cells(far, [1, 2, 3])
    labels = {p: i for i, p in enumerate(gp.unique_positions(cells))}
    centres = [c.centre for c in gp.clusters_of(cells, labels)]
    assert len(centres) == 2
    assert any(abs(c[0] - HOUSE[0]) < 0.01 for c in centres)


# --- the human setting ------------------------------------------------------------------------------------------


def test_the_setting_wins_the_home_is_the_inferred_residence_inside_the_set_place() -> None:
    cells = _cells(HOUSE, [0, 10, 20, 35], night=1) + _cells(
        HOUSE_2, [0, 10, 20, 35, 50], night=3, place=TOWN_2
    )
    setting = HomeSetting('locality:111', (9.0, 19.0), 'XX')
    facts = {f.centre: f for f in _plan(cells, setting)}
    assert facts[HOUSE].kind == 'home'
    assert facts[HOUSE].source == 'inferred'
    assert facts[HOUSE_2].kind == 'frequent', (
        'an inferred residence outside the set place is never home'
    )
    assert len(facts) == 2


def test_with_no_residence_inside_the_set_place_the_home_is_the_place_with_no_range() -> None:
    cells = _cells(HOUSE_2, [0, 10, 20, 35], night=1, place=TOWN_2)
    setting = HomeSetting('locality:111', (9.0, 19.0), 'XX')
    facts = {f.centre: f for f in _plan(cells, setting)}
    home = facts[(9.0, 19.0)]
    assert (home.kind, home.source) == ('home', 'setting')
    assert (home.active_from, home.active_to, home.radius_m) == (None, None, None)
    assert home.within == 'locality:111'
    assert facts[HOUSE_2].kind == 'frequent'


def test_a_setting_with_no_centre_makes_no_home_entity() -> None:
    assert _plan([], HomeSetting('country:XX', None, 'XX')) == []


def test_the_setting_alone_is_a_home_even_with_no_photo_at_all() -> None:
    facts = _plan([], HomeSetting('country:XX', (9.0, 19.0), 'XX'))
    assert [(f.kind, f.source) for f in facts] == [('home', 'setting')]


def test_the_country_of_home_is_the_settings_else_the_latest_homes() -> None:
    (home,) = _plan(_cells(HOUSE, [0, 10, 20, 35], night=1))
    assert gp.home_country([home], None) == 'XX'
    assert gp.home_country([home], HomeSetting('country:YY', None, 'YY')) == 'YY'
    assert gp.home_country([], None) is None


# --- carry-over, containment, the tally -------------------------------------------------------------------------


def test_a_place_keeps_its_entity_when_its_centre_stays_within_1500_metres() -> None:
    stored = [(1, HOUSE), (2, OFFICE)]
    moved = (HOUSE[0] + 0.005, HOUSE[1])  # about 550 m
    assert gp.carry_over(stored, [moved, (11.0, 21.0)]) == {0: 1}


def test_carry_over_is_one_to_one_and_closest_first() -> None:
    stored = [(1, HOUSE)]
    a = (HOUSE[0] + 0.008, HOUSE[1])
    b = (HOUSE[0] + 0.002, HOUSE[1])
    assert gp.carry_over(stored, [a, b]) == {1: 1}


def test_an_event_is_at_the_frequent_place_whose_circle_holds_its_centre() -> None:
    places = [(1, HOUSE, 200.0), (2, OFFICE, None)]
    assert gp.contained_by((HOUSE[0] + 0.004, HOUSE[1]), places) == 1  # 440 m, the floor is 600 m
    assert gp.contained_by((OFFICE[0] + 0.004, OFFICE[1]), places) == 2
    assert gp.contained_by((HOUSE[0] + 0.02, HOUSE[1]), places) is None


def test_the_tally_keeps_first_and_last_day_visit_days_and_the_hierarchy() -> None:
    tally = gp.PlaceTally()
    for n, ids in enumerate([TOWN, TOWN, TOWN_2]):
        start = START + dt.timedelta(days=n * 3)
        tally.add(
            gp.LocationFact(
                n, 'located', (10.0, 20.0 + n), ids, 1.0, 1, start, start + dt.timedelta(hours=1)
            )
        )
    tally.add(gp.LocationFact(9, 'located', (10.0, 20.0), None, 0.0, 0, START, START))
    facts = {f.key: f for f in tally.facts()}
    assert set(facts) == {
        'locality:111',
        'locality:222',
        'admin1:XX.01',
        'admin1:XX.02',
        'country:XX',
    }
    town = facts['locality:111']
    assert (town.kind, town.first_seen, town.last_seen, town.visit_days) == (
        'locality',
        _day(0),
        _day(3),
        2,
    )
    assert facts['country:XX'].visit_days == 3
    assert tally.within == {
        ('locality:111', 'admin1:XX.01'),
        ('admin1:XX.01', 'country:XX'),
        ('locality:222', 'admin1:XX.02'),
        ('admin1:XX.02', 'country:XX'),
    }


def test_the_tally_rounds_centres_under_the_coarse_policy() -> None:
    tally = gp.PlaceTally()
    tally.add(gp.LocationFact(1, 'located', (10.123456, 20.654321), TOWN, 1.0, 1, START, START))
    assert tally.facts(decimals=2)[0].centre == (10.12, 20.65)
    assert tally.facts()[0].centre == (10.123456, 20.654321)


def test_a_place_with_a_country_only_is_one_level() -> None:
    assert PlaceIds('XX').place_keys() == ('country:XX',)
    assert PlaceIds('XX', '01').place_keys() == ('admin1:XX.01', 'country:XX')
    assert PlaceIds().key() is None
    assert gp.within_pairs(PlaceIds('XX', None, 5)) == (('locality:5', 'country:XX'),)
