"""Events and trips from made-up time series with known boundaries (pure, no database)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.domain.graph_model import HomeModel, Residence
from src.domain.library_events import (
    PLACE_JUMP_KM,
    SAME_DAY_MERGE_GAP,
    TRIP_MAX_DAYS,
    Shot,
    carve_pinned,
    carve_segmentation,
    haversine_km,
    jaccard,
    match_kept,
    segment,
    shots_of,
)


LISBON = (38.72, -9.14)
AT_LISBON = HomeModel((Residence(LISBON, None, None),), None, None)
SINTRA = (38.80, -9.38)
PARIS = (48.85, 2.35)
ROME = (41.90, 12.50)


def _naive(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A wall-clock time with no zone, as the database column holds it."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC).replace(tzinfo=None)


def _shots(
    start: datetime,
    count: int,
    step: timedelta,
    *,
    first_key: int = 1,
    at: tuple[float, float] | None = None,
    offset: timedelta = timedelta(0),
) -> list[Shot]:
    return [
        Shot(
            first_key + n,
            start + n * step,
            start + n * step + offset,
            None if at is None else at[0],
            None if at is None else at[1],
        )
        for n in range(count)
    ]


def _keys(result) -> list[tuple[int, ...]]:
    return [e.photo_keys for e in result.events]


T0 = _naive(2026, 6, 13, 10, 0)


def test_a_long_quiet_gap_between_two_bursts_is_a_boundary() -> None:
    burst1 = _shots(T0, 20, timedelta(minutes=1))
    burst2 = _shots(T0 + timedelta(hours=6), 20, timedelta(minutes=1), first_key=100)
    result = segment(burst1 + burst2)
    assert _keys(result) == [tuple(s.photo_key for s in burst1), tuple(s.photo_key for s in burst2)]


def test_a_gap_that_is_ordinary_for_a_slow_shooter_is_not_a_boundary() -> None:
    slow = _shots(T0, 30, timedelta(minutes=45))
    assert len(segment(slow).events) == 1


def test_a_gap_of_twelve_hours_always_splits_even_in_a_sparse_library() -> None:
    sparse = _shots(T0, 6, timedelta(hours=13))
    assert len(segment(sparse).events) == 6


def test_the_photos_may_come_in_any_order() -> None:
    burst1 = _shots(T0, 10, timedelta(minutes=1))
    burst2 = _shots(T0 + timedelta(hours=5), 10, timedelta(minutes=1), first_key=100)
    mixed = list(reversed(burst1 + burst2))
    assert [len(k) for k in _keys(segment(mixed))] == [10, 10]


SLOW = timedelta(minutes=10)


def _slow_pair(
    first: tuple[float, float], second: tuple[float, float], gap: timedelta
) -> list[Shot]:
    """Two runs shot at an ordinary slow pace (no time boundary between them), one at each place."""
    here = _shots(T0, 10, SLOW, at=first)
    there = _shots(T0 + 9 * SLOW + gap, 10, SLOW, first_key=100, at=second)
    return here + there


def test_a_jump_in_place_splits_when_the_gap_is_above_half_an_hour() -> None:
    shots = _slow_pair(LISBON, PARIS, timedelta(minutes=50))
    assert len(segment(shots, policy='drop').events) == 1  # time alone finds nothing
    assert len(segment(shots).events) == 2


def test_a_jump_in_place_inside_half_an_hour_does_not_split() -> None:
    assert len(segment(_slow_pair(LISBON, PARIS, timedelta(minutes=20))).events) == 1


def test_a_short_move_is_not_a_place_jump() -> None:
    assert 20 < haversine_km(LISBON, SINTRA) < 50
    assert len(segment(_slow_pair(LISBON, SINTRA, timedelta(minutes=50))).events) == 1


def test_an_event_of_two_photos_joins_the_nearer_neighbour_within_two_hours() -> None:
    big1 = _shots(T0, 10, timedelta(minutes=1))
    pair = _shots(T0 + timedelta(hours=1, minutes=30), 2, timedelta(minutes=1), first_key=50)
    big2 = _shots(T0 + timedelta(hours=14), 10, timedelta(minutes=1), first_key=100)
    result = segment(big1 + pair + big2)
    assert [len(k) for k in _keys(result)] == [12, 10]
    assert {50, 51} <= set(_keys(result)[0])


def test_a_small_event_far_from_both_neighbours_stays_alone() -> None:
    big1 = _shots(T0, 10, timedelta(minutes=1))
    pair = _shots(T0 + timedelta(hours=6), 2, timedelta(minutes=1), first_key=50)
    big2 = _shots(T0 + timedelta(hours=13), 10, timedelta(minutes=1), first_key=100)
    assert [len(k) for k in _keys(segment(big1 + pair + big2))] == [10, 2, 10]


def test_a_small_event_does_not_join_across_a_place_boundary() -> None:
    big = _shots(T0, 10, timedelta(minutes=1), at=LISBON)
    pair = _shots(T0 + timedelta(hours=1), 2, timedelta(minutes=1), first_key=50, at=PARIS)
    assert [len(k) for k in _keys(segment(big + pair))] == [10, 2]


def test_a_daylight_saving_step_in_the_local_clock_does_not_split_an_event() -> None:
    # 01:50 local jumps to 03:10 local while 20 minutes of UTC pass: one afternoon of shooting
    utc = _naive(2026, 3, 29, 0, 40)
    shots = [
        Shot(n + 1, utc + timedelta(minutes=4 * n), local)
        for n, local in enumerate(
            [_naive(2026, 3, 29, 1, 40) + timedelta(minutes=4 * n) for n in range(3)]
            + [_naive(2026, 3, 29, 3, 0) + timedelta(minutes=4 * n) for n in range(7)]
        )
    ]
    assert len(segment(shots).events) == 1


def test_a_change_of_time_zone_in_flight_does_not_split_an_event() -> None:
    # the local clock moves 8 hours as the instant moves by minutes
    base = _naive(2026, 6, 13, 9, 0)
    first = _shots(base, 10, timedelta(minutes=1))
    after = _shots(
        base + timedelta(minutes=10),
        10,
        timedelta(minutes=1),
        first_key=100,
        offset=timedelta(hours=8),
    )
    result = segment(first + after)
    assert len(result.events) == 1
    assert result.events[0].end_local - result.events[0].start_local > timedelta(hours=7)


def test_an_event_names_its_local_start_and_end_and_its_centre() -> None:
    shots = _shots(T0, 5, timedelta(minutes=2), at=LISBON)
    [event] = segment(shots).events
    assert (event.start_local, event.end_local) == (T0, T0 + timedelta(minutes=8))
    assert event.centre == LISBON


def _trip_series() -> list[Shot]:
    home = _shots(T0, 10, timedelta(minutes=1), at=LISBON)
    day1 = _shots(T0 + timedelta(days=2), 10, timedelta(minutes=1), first_key=100, at=PARIS)
    day2 = _shots(T0 + timedelta(days=3), 10, timedelta(minutes=1), first_key=200, at=PARIS)
    back = _shots(T0 + timedelta(days=6), 10, timedelta(minutes=1), first_key=300, at=LISBON)
    return home + day1 + day2 + back


def test_events_far_from_home_over_two_days_make_a_trip() -> None:
    result = segment(_trip_series(), home=AT_LISBON)
    assert [e.away_from_home for e in result.events] == [False, True, True, False]
    [trip] = result.trips
    assert (trip.first, trip.last) == (1, 2)
    assert set(trip.photo_keys) == {*range(100, 110), *range(200, 210)}
    assert trip.start_local.date() == (T0 + timedelta(days=2)).date()


def test_one_day_away_is_an_event_not_a_trip() -> None:
    shots = _shots(T0, 10, timedelta(minutes=1), at=LISBON) + _shots(
        T0 + timedelta(days=1), 10, timedelta(minutes=1), first_key=100, at=PARIS
    )
    result = segment(shots, home=AT_LISBON)
    assert result.events[1].away_from_home is True
    assert result.trips == ()


def test_a_photo_at_home_between_two_away_days_ends_the_trip() -> None:
    away1 = _shots(T0, 10, timedelta(minutes=1), at=PARIS)
    home = _shots(T0 + timedelta(days=1), 10, timedelta(minutes=1), first_key=100, at=LISBON)
    away2 = _shots(T0 + timedelta(days=2), 10, timedelta(minutes=1), first_key=200, at=ROME)
    assert segment(away1 + home + away2, home=AT_LISBON).trips == ()


def test_there_is_no_trip_while_the_home_place_is_unknown() -> None:
    assert segment(_trip_series()).trips == ()


def test_the_policy_drop_has_no_place_boundary_no_centre_and_no_trip() -> None:
    result = segment(_trip_series(), policy='drop', home=AT_LISBON)
    assert result.trips == ()
    assert all(e.centre is None and not e.away_from_home for e in result.events)
    # the time boundaries are still found: the four runs are days apart
    assert len(result.events) == 4


def test_the_policy_store_coarse_rounds_the_centre_like_the_positions() -> None:
    shots = _shots(T0, 3, timedelta(minutes=1), at=(38.723456, -9.141234))
    [event] = segment(shots, policy='store_coarse').events
    assert event.centre == (38.72, -9.14)


def test_two_photos_with_no_position_never_make_a_trip() -> None:
    shots = _shots(T0, 10, timedelta(minutes=1)) + _shots(
        T0 + timedelta(days=2), 10, timedelta(minutes=1), first_key=100
    )
    assert segment(shots, home=AT_LISBON).trips == ()


def test_no_photos_make_no_event() -> None:
    assert segment([]).events == ()


def test_an_overlap_of_at_least_half_keeps_the_identity() -> None:
    old = {7: {1, 2, 3, 4}, 8: {10, 11}}
    new = [{1, 2, 3, 4, 5}, {10}, {99}]
    assert match_kept(old, new) == {7: 0, 8: 1}
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert match_kept({1: {1, 2, 3, 4}}, [{4, 5, 6, 7}]) == {}


def test_two_old_events_do_not_keep_one_new_group() -> None:
    assert match_kept({1: {1, 2, 3}, 2: {1, 2, 3, 4}}, [{1, 2, 3, 4}]) == {2: 0}


def test_a_pinned_event_keeps_its_identity_when_late_photos_dwarf_its_overlap() -> None:
    old = {7: set(range(1, 21))}
    new = [set(range(1, 42))]
    assert jaccard(old[7], new[0]) < 0.5
    assert match_kept(old, new) == {}
    assert match_kept(old, new, pinned=frozenset({7})) == {7: 0}


def test_of_two_pinned_events_merged_into_one_group_the_one_with_more_photos_in_it_wins() -> None:
    old = {1: {1, 2, 3}, 2: {4, 5, 6, 7, 8}}
    kept = match_kept(old, [{1, 2, 3, 4, 5, 6, 7, 8, 9}], pinned=frozenset({1, 2}))
    assert kept == {
        1: 0
    }  # both hold all their photos in it: the tie goes to the lower key; 2 is not in the result
    old = {1: {1, 2, 3, 4}, 2: {5, 6, 7, 8}}
    assert match_kept(old, [{1, 2, 3, 4, 5, 6}], pinned=frozenset({1, 2})) == {1: 0}
    assert match_kept(old, [{1, 2, 5, 6, 7, 8}], pinned=frozenset({1, 2})) == {2: 0}


def test_a_pinned_event_wins_a_group_from_an_unpinned_one_with_the_higher_overlap() -> None:
    old = {1: {1, 2, 3, 4}, 2: {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}
    new = [{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21}]
    assert match_kept(old, new) == {2: 0}
    assert match_kept(old, new, pinned=frozenset({1})) == {1: 0}


def test_without_a_pinned_key_the_result_is_the_old_rule() -> None:
    old = {7: {1, 2, 3, 4}, 8: {10, 11}, 9: {1, 2, 3}}
    new = [{1, 2, 3, 4, 5}, {10}, {99}]
    assert match_kept(old, new, pinned=frozenset()) == match_kept(old, new)
    assert match_kept(old, new, pinned=frozenset({55})) == match_kept(old, new)


def test_a_pinned_event_whose_best_group_went_to_another_takes_its_next_best_group() -> None:
    old = {1: {1, 2, 3, 4}, 2: {5, 6, 7, 8}}
    new = [{1, 2, 5, 6, 7, 8, 9}, {3, 4, 10}]
    assert match_kept(old, new) == {
        2: 0
    }  # by overlap, 1 would leave its second group to a fresh entity
    assert match_kept(old, new, pinned=frozenset({1, 2})) == {2: 0, 1: 1}


def test_carving_gives_a_pinned_event_its_own_photos_back_from_the_group_that_took_them() -> None:
    old = {1: {1, 2, 3}, 2: {4, 5, 6, 7, 8}, 3: {50, 51}}
    groups = [{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}]
    kept = match_kept(old, groups, pinned=frozenset({1, 2, 3}))
    assert kept == {1: 0}
    reduced, carved = carve_pinned(old, groups, kept, frozenset({1, 2, 3}))
    assert carved == {
        2: {4, 5, 6, 7, 8}
    }  # 3 has no photo in a group: it keeps its edges, nothing carved
    assert reduced == [{1, 2, 3, 9, 10}]
    assert not set().union(*carved.values()) & reduced[0]


def test_carving_changes_nothing_when_every_pinned_entity_has_its_group() -> None:
    old = {1: {1, 2}, 2: {3, 4}}
    groups = [{1, 2, 5}, {3, 4}]
    kept = match_kept(old, groups, pinned=frozenset({1, 2}))
    assert carve_pinned(old, groups, kept, frozenset({1, 2})) == (groups, {})


def _late_merge(
    start: datetime, at: tuple[float, float] | None
) -> tuple[list[Shot], set[int], set[int]]:
    """Two bursts of 20 photos with 10 late photos between them, no gap of 30 minutes anywhere."""
    one = _shots(start, 20, timedelta(minutes=1), at=at)
    late = _shots(start + timedelta(minutes=44), 10, timedelta(minutes=25), first_key=200, at=at)
    two = _shots(start + timedelta(minutes=290), 20, timedelta(minutes=1), first_key=100, at=at)
    return one + late + two, {s.photo_key for s in one}, {s.photo_key for s in two}


def test_two_pinned_events_merged_by_late_photos_both_keep_their_own_photos() -> None:
    shots, one, two = _late_merge(T0, None)
    merged = segment(shots)
    assert len(merged.events) == 1
    seg, carved = carve_segmentation(
        merged,
        shots,
        {1: one, 2: two},
        {},
        frozenset({1, 2}),
        policy='store',
        home=None,
        interpolation=None,
    )
    assert carved == frozenset({2})
    held = [set(e.photo_keys) for e in seg.events]
    assert held == [one | {s.photo_key for s in shots if 200 <= s.photo_key < 300}, two]
    assert sum(len(h) for h in held) == len(shots)  # no photo in two events
    assert seg.events[1].start_local == T0 + timedelta(minutes=290)
    assert seg.events[0].end_local == T0 + timedelta(minutes=44 + 9 * 25)


def test_two_pinned_trips_merged_by_late_photos_both_keep_their_own_photos() -> None:
    start = _naive(2026, 6, 13, 20, 0)
    shots, one, two = _late_merge(start, PARIS)
    merged = segment(shots, home=AT_LISBON)
    assert (len(merged.events), len(merged.trips)) == (1, 1)
    seg, carved = carve_segmentation(
        merged,
        shots,
        {1: one, 2: two},
        {7: one, 8: two},
        frozenset({7, 8}),
        policy='store',
        home=AT_LISBON,
        interpolation=None,
    )
    assert carved == frozenset({8})
    assert [set(t.photo_keys) for t in seg.trips] == [set(merged.trips[0].photo_keys) - two, two]
    assert seg.trips[1].first > seg.trips[1].last  # a carved trip holds no event of the run
    assert seg.trips[1].start_local == start + timedelta(minutes=290)


def test_a_photo_with_no_utc_time_takes_the_offset_of_the_photo_before_it() -> None:
    zone = timedelta(hours=2)
    rows = [
        (1, T0 - zone, T0, None, None),
        (2, None, T0 + timedelta(minutes=5), None, None),
        (3, T0 + timedelta(hours=1) - zone, T0 + timedelta(hours=1), None, None),
    ]
    shots = shots_of(rows)
    assert shots[1].at == T0 + timedelta(minutes=5) - zone
    assert shots_of([(9, None, T0, None, None)])[0].at == T0


def test_a_first_photo_with_no_utc_time_takes_the_offset_of_the_next_one() -> None:
    zone = timedelta(hours=-5)
    rows = [
        (1, None, T0, None, None),
        (2, T0 + timedelta(minutes=1) - zone, T0 + timedelta(minutes=1), None, None),
    ]
    assert shots_of(rows)[0].at == T0 - zone


def _away_days(first_day: int, count: int, *, first_key: int, step: int = 1) -> list[Shot]:
    shots: list[Shot] = []
    for n in range(count):
        shots += _shots(
            T0 + timedelta(days=first_day + n * step),
            10,
            timedelta(minutes=1),
            first_key=first_key + n * 10,
            at=PARIS,
        )
    return shots


def test_a_quiet_gap_of_more_than_the_limit_ends_a_trip() -> None:
    # three days in Paris, then 40 days of nothing, then three more: two trips, never one of 43 days
    shots = _away_days(0, 3, first_key=1) + _away_days(43, 3, first_key=500)
    result = segment(shots, home=AT_LISBON)
    assert len(result.trips) == 2
    for trip in result.trips:
        assert (trip.end_local.date() - trip.start_local.date()).days + 1 <= 3


def test_a_trip_never_spans_more_than_the_longest_trip() -> None:
    # an event a day for 100 days, every gap short: still cut into trips of at most TRIP_MAX_DAYS
    result = segment(_away_days(0, 100, first_key=1), home=AT_LISBON)
    assert len(result.trips) >= 2
    for trip in result.trips:
        assert (trip.end_local.date() - trip.start_local.date()).days + 1 <= TRIP_MAX_DAYS


def test_two_bursts_of_one_local_day_an_hour_apart_are_one_outing() -> None:
    morning = _shots(T0, 20, timedelta(minutes=1))
    noon = _shots(T0 + timedelta(hours=1, minutes=30), 20, timedelta(minutes=1), first_key=100)
    [event] = segment(morning + noon).events
    assert event.photo_keys == tuple(s.photo_key for s in morning + noon)


def test_a_chain_of_close_bursts_of_one_day_is_one_outing() -> None:
    bursts = [
        _shots(T0 + n * timedelta(hours=2), 15, timedelta(minutes=1), first_key=100 * n)
        for n in range(4)
    ]
    assert len(segment([s for b in bursts for s in b]).events) == 1


def test_bursts_further_apart_than_the_merge_gap_stay_two_events() -> None:
    first = _shots(T0, 20, timedelta(minutes=1))
    second = _shots(
        T0 + SAME_DAY_MERGE_GAP + timedelta(hours=1), 20, timedelta(minutes=1), first_key=100
    )
    assert len(segment(first + second).events) == 2


def test_bursts_on_two_calendar_days_never_merge_however_close() -> None:
    late = _naive(2026, 6, 13, 23, 20)
    first = _shots(late - timedelta(minutes=20), 20, timedelta(minutes=1))
    second = _shots(late + timedelta(hours=1), 20, timedelta(minutes=1), first_key=100)
    days = {e.start_local.date() for e in segment(first + second).events}
    assert len(days) == 2


def test_bursts_of_one_day_at_two_far_places_stay_two_events() -> None:
    assert timedelta(hours=1) <= SAME_DAY_MERGE_GAP
    here = _shots(T0, 20, timedelta(minutes=1), at=LISBON)
    there = _shots(T0 + timedelta(hours=2), 20, timedelta(minutes=1), first_key=100, at=PARIS)
    assert haversine_km(LISBON, PARIS) > PLACE_JUMP_KM
    assert len(segment(here + there).events) == 2


def test_bursts_of_one_day_a_short_move_apart_are_one_outing() -> None:
    here = _shots(T0, 20, timedelta(minutes=1), at=LISBON)
    there = _shots(
        T0 + timedelta(hours=1, minutes=30), 20, timedelta(minutes=1), first_key=100, at=SINTRA
    )
    assert len(segment(here + there).events) == 1


def test_the_merge_gap_is_a_parameter_a_harness_can_sweep() -> None:
    first = _shots(T0, 20, timedelta(minutes=1))
    second = _shots(T0 + timedelta(hours=2), 20, timedelta(minutes=1), first_key=100)
    assert len(segment(first + second, same_day_gap=timedelta(minutes=45)).events) == 2
    assert len(segment(first + second, same_day_gap=timedelta(hours=4)).events) == 1
