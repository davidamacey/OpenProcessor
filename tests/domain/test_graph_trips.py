"""The place a trip is titled with (``knowledge_graph_plan.md`` 7.4): more than half of its located and estimated
events, else two places that together hold more than half, else none."""

from __future__ import annotations

from src.domain.graph_trips import TripPlace, title_place


def _town(geonames_id: int, name: str, parent: str, events: int) -> TripPlace:
    return TripPlace(f'locality:{geonames_id}', name, parent, events)


def test_the_place_holding_more_than_half_of_the_events_names_the_trip() -> None:
    places = [_town(1, 'Aveiro', 'admin1:PT.02', 3), _town(2, 'Porto', 'admin1:PT.17', 2)]
    assert title_place(places) == 'Aveiro, Portugal'


def test_exactly_half_is_not_more_than_half_so_two_places_name_it() -> None:
    places = [_town(1, 'Aveiro', 'admin1:PT.02', 2), _town(2, 'Porto', 'admin1:PT.17', 2)]
    assert title_place(places) == 'Aveiro and Porto, Portugal'


def test_two_places_in_two_countries_each_keep_their_country() -> None:
    places = [_town(1, 'Aveiro', 'admin1:PT.02', 2), _town(2, 'Vigo', 'admin1:ES.58', 2)]
    assert title_place(places) == 'Aveiro, Portugal and Vigo, Spain'


def test_three_places_with_no_two_holding_more_than_half_give_no_place() -> None:
    places = [
        _town(1, 'Aveiro', 'admin1:PT.02', 2),
        _town(2, 'Porto', 'admin1:PT.17', 2),
        _town(3, 'Braga', 'admin1:PT.04', 2),
        _town(4, 'Faro', 'admin1:PT.08', 2),
    ]
    assert title_place(places) is None


def test_a_region_is_named_with_its_country_and_a_country_alone() -> None:
    assert title_place([TripPlace('admin1:PT.02', 'Aveiro District', 'country:PT', 4)]) == (
        'Aveiro District, Portugal'
    )
    assert title_place([TripPlace('country:PT', 'Portugal', None, 4)]) == 'Portugal'


def test_a_town_whose_parent_is_unknown_is_named_by_its_own_name() -> None:
    assert title_place([TripPlace('locality:9', 'Aveiro', None, 1)]) == 'Aveiro'


def test_a_town_with_no_name_and_no_country_gives_no_place() -> None:
    assert title_place([TripPlace('locality:9', None, None, 1)]) is None


def test_no_event_at_a_place_gives_no_place() -> None:
    assert title_place([]) is None


def test_a_tie_is_broken_by_the_place_key_so_the_title_is_stable() -> None:
    a = _town(1, 'Aveiro', 'admin1:PT.02', 1)
    b = _town(2, 'Porto', 'admin1:PT.17', 1)
    assert title_place([a, b]) == title_place([b, a]) == 'Aveiro and Porto, Portugal'
