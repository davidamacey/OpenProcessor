"""Which events stand out, from made-up libraries (pure, no database)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.event_standout import (
    TERMS,
    EventFacts,
    Standout,
    cap_per_month,
    event_runs,
    listed_keys,
    standouts,
    usual_day,
)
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
    events = [*_routine(), _event(1, 40, photos=20 * 8 + 20)]
    assert standouts(events, BAR)[1].notable


def test_a_slightly_busy_day_is_not_notable() -> None:
    events = [*_routine(), _event(1, 40, photos=30)]
    assert not standouts(events, BAR)[1].notable


def test_a_rare_place_with_named_people_is_notable_where_either_alone_is_not() -> None:
    base = _routine()
    rare = [*base, _event(1, 40, place_label='Somewhere')]
    people = [*base, _event(1, 40, people=10)]
    both = [*base, _event(1, 40, place_label='Somewhere', people=10)]
    assert not standouts(rare, BAR)[1].notable
    assert not standouts(people, BAR)[1].notable
    assert standouts(both, BAR)[1].notable


def test_a_place_shared_by_many_events_is_not_rare() -> None:
    home = [_event(200 + d, d, place_label='Home town') for d in range(30)]
    found = standouts([*home, _event(1, 40, people=10, place_label='Home town')], BAR)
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
    events = [*_routine(), _event(1, 40, photos=200)]
    assert standouts(events, BAR)[1].notable
    strict = StandoutBar(threshold=5.0)
    assert not standouts(events, strict)[1].notable
    flat = StandoutBar(weight_volume=0.0)
    assert not standouts(events, flat)[1].notable


def _run_world(*specs: tuple[int, int, int]) -> tuple[list[EventFacts], dict[int, Standout]]:
    """Routine days plus the given ``(key, day, photos)`` events."""
    events = [*_routine(), *(_event(key, day, photos) for key, day, photos in specs)]
    return events, standouts(events, BAR)


def test_notable_days_in_a_row_are_one_run_and_a_lone_one_stays_alone() -> None:
    events, found = _run_world((1, 40, 400), (2, 41, 80), (3, 42, 400), (4, 60, 400))
    assert event_runs(events, found, BAR) == [(1, 2, 3), (4,)]


def test_a_member_day_without_a_notable_day_is_no_memory() -> None:
    events, found = _run_world((1, 40, 80), (2, 41, 80))
    assert event_runs(events, found, BAR) == []


def test_a_day_below_the_member_bar_ends_the_run() -> None:
    events, found = _run_world((1, 40, 400), (2, 41, 30), (3, 42, 400))
    assert event_runs(events, found, BAR) == [(1,), (3,)]


def test_a_small_event_between_two_notable_days_does_not_split_them() -> None:
    # key 9 is a few photos of the evening of day 40; day 41 is notable too
    events, found = _run_world((1, 40, 400), (9, 40, 3), (3, 41, 400))
    assert event_runs(events, found, BAR) == [(1, 3)]


def test_a_gap_of_a_day_ends_the_run() -> None:
    events, found = _run_world((1, 40, 400), (2, 42, 400))
    assert event_runs(events, found, BAR) == [(1,), (2,)]


def test_with_the_member_share_at_zero_no_day_is_joined() -> None:
    off = StandoutBar(run_member_share=0.0)
    events = [*_routine(), _event(1, 40, 400), _event(2, 41, 400)]
    assert event_runs(events, standouts(events, off), off) == [(1,), (2,)]


def test_a_long_chain_of_notable_days_is_cut_into_memories_of_at_most_run_max_days() -> None:
    """Eight notable days in a row are three memories (three, three and two days), not one memory of 30 photos
    from a week; no two pieces share a day."""
    events, found = _run_world(*((k, 39 + k, 400) for k in range(1, 9)))
    assert BAR.run_max_days == 3
    assert event_runs(events, found, BAR) == [(1, 2, 3), (4, 5, 6), (7, 8)]


def test_a_chain_one_day_past_the_limit_is_cut_into_two_even_pieces() -> None:
    events, found = _run_world(*((k, 39 + k, 400) for k in range(1, 5)))
    assert event_runs(events, found, BAR) == [(1, 2), (3, 4)]


def test_the_events_of_one_day_stay_in_one_piece() -> None:
    # key 9 is a second notable event on day 41, the second day of a four-day chain
    events, found = _run_world((1, 40, 400), (2, 41, 400), (9, 41, 400), (3, 42, 400), (4, 43, 400))
    assert event_runs(events, found, BAR) == [(1, 2, 9), (3, 4)]


def test_a_piece_without_a_notable_day_is_no_memory() -> None:
    # days 40 and 41 are member days only; 42 and 43 are notable
    events, found = _run_world((1, 40, 80), (2, 41, 80), (3, 42, 400), (4, 43, 400))
    assert event_runs(events, found, BAR) == [(3, 4)]


def test_with_run_max_days_at_zero_a_chain_is_never_cut() -> None:
    whole = StandoutBar(run_max_days=0)
    events = [*_routine(), *(_event(k, 39 + k, 400) for k in range(1, 9))]
    assert event_runs(events, standouts(events, whole), whole) == [tuple(range(1, 9))]


def test_a_trip_is_not_an_event_run() -> None:
    trip = EventFacts(9, 'trip', DAY0, DAY0 + dt.timedelta(days=4), 90)
    events = [*_routine(), trip]
    assert event_runs(events, standouts(events, BAR), BAR) == []


def test_a_month_keeps_the_most_notable_runs_up_to_the_cap() -> None:
    start = {k: DAY0 + dt.timedelta(days=k) for k in (1, 2, 3, 40)}
    score = {1: 0.9, 2: 1.5, 3: 1.2, 40: 0.85}
    runs = [(1,), (2,), (3,), (40,)]
    assert cap_per_month(runs, start, score, 2) == [(2,), (3,), (40,)]
    assert cap_per_month(runs, start, score, 0) == runs


def test_a_run_counts_in_the_month_it_starts_and_scores_by_its_best_day() -> None:
    start = {1: DAY0, 2: DAY0 + dt.timedelta(days=1), 3: DAY0 + dt.timedelta(days=4)}
    score = {1: 0.5, 2: 2.0, 3: 1.0}
    assert cap_per_month([(1, 2), (3,)], start, score, 1) == [(1, 2)]


def test_one_term_alone_carries_a_one_photo_event_in_a_trip_over_the_bar() -> None:
    inside = _event(1, 1, photos=1, in_trip=True)
    found = standouts([*_routine(), inside], BAR)
    assert found[1].notable
    assert {n: t for n, t in found[1].terms.items() if t} == {'away': 1.0}


def test_the_list_drops_a_notable_event_with_fewer_photos_than_the_moments_floor() -> None:
    events = [
        *_routine(),
        _event(1, 40, 1, away_from_home=True),
        _event(2, 41, 8, away_from_home=True),
    ]
    found = standouts(events, BAR)
    assert found[1].notable
    assert listed_keys(events, found, 8) == [2]
    assert listed_keys(events, found, 1) == [1, 2]


def test_the_floor_reads_the_photos_of_a_trip_too() -> None:
    trip = EventFacts(9, 'trip', DAY0, DAY0 + dt.timedelta(days=1), 5)
    found = standouts([*_routine(), trip], BAR)
    assert listed_keys([trip], found, 8) == []


def test_the_terms_are_the_five_signals_then_the_four_the_graph_adds() -> None:
    assert TERMS == (
        'away',
        'span',
        'volume',
        'place',
        'people',
        'first',
        'reunion',
        'group',
        'occasion',
    )


def test_a_first_visit_alone_does_not_stand_out_but_with_a_group_it_does() -> None:
    base = _routine()
    first = [*base, _event(1, 40, first_place=1.0)]
    both = [*base, _event(1, 40, first_place=1.0, group_present=1.0, reunion=1.0)]
    assert not standouts(first, BAR)[1].notable  # 0.5 against the bar of 0.8
    assert standouts(both, BAR)[1].notable  # 0.5 + 0.3 + 0.5


def test_each_graph_term_is_its_fact_clamped_and_weighted() -> None:
    event = _event(1, 40, first_place=0.6, reunion=1.0, group_present=0.5, occasion=0.5)
    found = standouts([*_routine(), event], BAR)[1]
    assert found.terms['first'] == 0.6
    assert found.terms['reunion'] == 1.0
    assert found.terms['group'] == 0.5
    assert found.terms['occasion'] == 0.5
    expected = 0.5 * 0.6 + 0.5 * 1.0 + 0.3 * 0.5 + 0.3 * 0.5
    assert found.score == pytest.approx(expected)


def test_a_fact_above_one_is_clamped() -> None:
    found = standouts([*_routine(), _event(1, 40, reunion=3.0)], BAR)[1]
    assert found.terms['reunion'] == 1.0


def test_the_people_weight_is_lower_so_a_crowd_alone_stands_further_below_the_bar() -> None:
    crowd = standouts([*_routine(), _event(1, 40, people=10)], BAR)[1]
    assert crowd.terms['people'] == 1.0
    assert crowd.score == pytest.approx(0.3)


def test_the_volume_term_counts_no_screenshot_document_or_receipt() -> None:
    """A day of 180 photos of which 160 are utility photos (screenshots, documents, receipts: kept out of every
    memory anyway) is a usual day of 20 photos a memory could show, not a day of eight times the usual."""
    busy = _event(1, 40, photos=180)
    paperwork = _event(2, 41, photos=180, utility_photos=160)
    found = standouts([*_routine(), busy, paperwork], BAR)
    assert found[1].notable
    assert found[2].terms['volume'] == 0.0
    assert not found[2].notable


def test_a_documentation_day_at_home_is_not_notable() -> None:
    """A single day at home whose photos are a ``utility_day_share`` or more utility photos is paperwork, a
    receipt run or screenshots, whatever else lifts its score (a reunion on a holiday here): no memory, no list
    entry."""
    people = {'people': 12, 'named_people': 2, 'reunion': 1.0, 'occasion': 1.0}
    share = BAR.utility_day_share
    documented = _event(1, 40, photos=40, utility_photos=round(40 * share), **people)
    lighter = _event(2, 42, photos=40, utility_photos=round(40 * share) - 2, **people)
    found = standouts([*_routine(), documented, lighter], BAR)
    assert found[1].score >= BAR.threshold
    assert not found[1].notable
    assert found[2].notable


def test_utility_photos_do_not_unmake_an_outing_or_a_stay() -> None:
    """Away from home or over several days the photos of a ticket or a map belong to the outing: the share rule
    is for a single day at home only."""
    away = _event(1, 40, photos=40, utility_photos=30, away_from_home=True)
    stay = EventFacts(
        2,
        'event',
        DAY0 + dt.timedelta(days=50),
        DAY0 + dt.timedelta(days=52),
        200,
        utility_photos=60,
    )
    found = standouts([*_routine(), away, stay], BAR)
    assert found[1].notable
    assert found[2].notable


def test_a_documentation_day_moves_no_usual_day() -> None:
    """The usual day is read from the photos a memory could show, so a library's paperwork days do not raise
    it."""
    plain = _routine()
    with_paperwork = [
        *plain,
        *(_event(200 + d, 40 + d, photos=400, utility_photos=380) for d in range(60)),
    ]
    assert usual_day(with_paperwork) == usual_day(plain)
