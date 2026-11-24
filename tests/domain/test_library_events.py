"""Events and trips from made-up time series with known boundaries (pure, no database)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.domain.library_events import Shot, haversine_km, jaccard, match_kept, segment, shots_of


LISBON = (38.72, -9.14)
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
    burst2 = _shots(T0 + timedelta(hours=4), 20, timedelta(minutes=1), first_key=100)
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
    result = segment(_trip_series(), home=LISBON)
    assert [e.away_from_home for e in result.events] == [False, True, True, False]
    [trip] = result.trips
    assert (trip.first, trip.last) == (1, 2)
    assert set(trip.photo_keys) == {*range(100, 110), *range(200, 210)}
    assert trip.start_local.date() == (T0 + timedelta(days=2)).date()


def test_one_day_away_is_an_event_not_a_trip() -> None:
    shots = _shots(T0, 10, timedelta(minutes=1), at=LISBON) + _shots(
        T0 + timedelta(days=1), 10, timedelta(minutes=1), first_key=100, at=PARIS
    )
    result = segment(shots, home=LISBON)
    assert result.events[1].away_from_home is True
    assert result.trips == ()


def test_a_photo_at_home_between_two_away_days_ends_the_trip() -> None:
    away1 = _shots(T0, 10, timedelta(minutes=1), at=PARIS)
    home = _shots(T0 + timedelta(days=1), 10, timedelta(minutes=1), first_key=100, at=LISBON)
    away2 = _shots(T0 + timedelta(days=2), 10, timedelta(minutes=1), first_key=200, at=ROME)
    assert segment(away1 + home + away2, home=LISBON).trips == ()


def test_there_is_no_trip_while_the_home_place_is_unknown() -> None:
    assert segment(_trip_series()).trips == ()


def test_the_policy_drop_has_no_place_boundary_no_centre_and_no_trip() -> None:
    result = segment(_trip_series(), policy='drop', home=LISBON)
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
    assert segment(shots, home=LISBON).trips == ()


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
