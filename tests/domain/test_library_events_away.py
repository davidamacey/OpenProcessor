"""How an event becomes "away" (``knowledge_graph_plan.md`` sections 7.3 and 7.4): the located centre, the estimate
from located photos on both sides in time, and the camera clock's offset against the home time zone; pure, no
database. Every position and time is made up."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from src.domain.graph_model import HomeModel, Residence
from src.domain.library_events import (
    SEGMENTER_VERSION,
    Interpolation,
    Shot,
    carve_segmentation,
    segment,
    shots_of,
)


HOME = (10.0, 20.0)
FAR = (14.0, 24.0)
"""About 600 km from :data:`HOME`."""
NEAR = (10.2, 20.2)
T0 = datetime(2026, 6, 13, 10, 0, tzinfo=UTC).replace(tzinfo=None)
ZONE = 'Europe/Lisbon'
HOME_OFFSET = 60
"""Lisbon in June: UTC plus one hour, in minutes."""
STEP = timedelta(minutes=1)
INTERPOLATION = Interpolation(36, 100.0)


def _home(*residences: Residence, zone: str | None = ZONE) -> HomeModel:
    return HomeModel(residences or (Residence(HOME, None, None),), zone, None)


def _day(
    n: int,
    *,
    at: tuple[float, float] | None = None,
    offset_min: int | None = None,
    key: int | None = None,
    count: int = 10,
) -> list[Shot]:
    """``count`` photos a minute apart on day ``n``; the camera's clock is ``offset_min`` minutes ahead of UTC."""
    start = T0 + timedelta(days=n)
    first = 1000 * n if key is None else key
    shift = timedelta(minutes=offset_min or 0)
    return [
        Shot(
            first + i,
            start + i * STEP,
            start + i * STEP + shift,
            None if at is None else at[0],
            None if at is None else at[1],
            offset_min,
        )
        for i in range(count)
    ]


def test_the_segmenter_version_is_three() -> None:
    assert SEGMENTER_VERSION == '3'


def test_three_days_shot_five_hours_off_home_time_are_a_trip_by_time_zone() -> None:
    shots = [s for n in range(3) for s in _day(n, offset_min=HOME_OFFSET + 300)]
    result = segment(shots, home=_home())
    assert [e.away_evidence for e in result.events] == ['timezone'] * 3
    [trip] = result.trips
    assert trip.away_evidence == 'timezone'
    assert (trip.first, trip.last) == (0, 2)


def test_a_camera_with_home_time_is_no_trip_and_breaks_a_run() -> None:
    shots = [s for n in range(3) for s in _day(n, offset_min=HOME_OFFSET)]
    result = segment(shots, home=_home())
    assert [e.away_evidence for e in result.events] == [None] * 3
    assert result.trips == ()
    away = _day(0, at=FAR) + _day(1, offset_min=HOME_OFFSET) + _day(2, at=FAR)
    assert segment(away, home=_home()).trips == ()


def test_fewer_than_three_shots_with_an_offset_say_nothing() -> None:
    shots = [
        s
        for n in range(3)
        for s in _day(n, count=2, offset_min=HOME_OFFSET + 300) + _day(n, key=900 + n * 10, count=8)
    ]
    result = segment(shots, home=_home())
    assert [e.away_evidence for e in result.events] == [None] * 3
    assert result.trips == ()


def test_a_share_below_sixty_percent_of_the_shots_is_not_away() -> None:
    far_clock = _day(0, count=5, offset_min=HOME_OFFSET + 300)
    home_clock = _day(0, key=500, count=5, offset_min=HOME_OFFSET)
    [event] = segment(far_clock + home_clock, home=_home()).events
    assert event.away_evidence is None
    mostly = _day(0, count=6, offset_min=HOME_OFFSET + 300) + _day(
        0, key=500, count=4, offset_min=HOME_OFFSET
    )
    assert segment(mostly, home=_home()).events[0].away_evidence == 'timezone'


def test_an_hour_off_home_time_is_away_and_less_is_not() -> None:
    [away] = segment(_day(0, offset_min=HOME_OFFSET + 60), home=_home()).events
    [near] = segment(_day(0, offset_min=HOME_OFFSET + 59), home=_home()).events
    assert (away.away_evidence, near.away_evidence) == ('timezone', None)


def test_daylight_saving_at_home_is_not_an_offset_difference() -> None:
    winter = [
        Shot(
            1 + i,
            T0 - timedelta(days=170) + i * STEP,
            T0 - timedelta(days=170) + i * STEP,
            None,
            None,
            0,
        )
        for i in range(10)
    ]
    [event] = segment(winter, home=_home()).events
    assert event.away_evidence is None


def test_no_home_time_zone_gives_no_time_zone_evidence() -> None:
    shots = [s for n in range(3) for s in _day(n, offset_min=HOME_OFFSET + 300)]
    assert segment(shots, home=_home(zone=None)).trips == ()
    assert segment(shots, home=None).trips == ()


def test_the_policy_drop_has_no_time_zone_evidence_either() -> None:
    shots = [s for n in range(3) for s in _day(n, offset_min=HOME_OFFSET + 300)]
    assert segment(shots, policy='drop', home=_home()).trips == ()


def test_located_beats_time_zone_in_the_evidence() -> None:
    shots = [s for n in range(3) for s in _day(n, at=FAR, offset_min=HOME_OFFSET + 300)]
    result = segment(shots, home=_home())
    assert [e.away_evidence for e in result.events] == ['located'] * 3
    assert result.trips[0].away_evidence == 'located'


def test_a_located_event_near_home_is_not_away_by_position() -> None:
    result = segment([s for n in range(3) for s in _day(n, at=NEAR)], home=_home())
    assert [e.away_evidence for e in result.events] == [None] * 3


def test_an_event_with_no_position_between_away_days_is_neutral() -> None:
    shots = _day(0, at=FAR) + _day(1) + _day(2, at=FAR)
    # the middle day is a day of its own: nothing places it, so it neither breaks nor joins the run
    result = segment(shots, home=_home())
    assert [e.away_evidence for e in result.events] == ['located', None, 'located']
    [trip] = result.trips
    assert (trip.first, trip.last) == (0, 2)


def test_neutral_days_before_and_after_a_run_are_not_in_the_trip() -> None:
    shots = _day(0) + _day(1, at=FAR) + _day(2, at=FAR) + _day(3)
    [trip] = segment(shots, home=_home()).trips
    assert (trip.first, trip.last) == (1, 2)


def test_an_event_with_no_located_photo_takes_the_position_of_its_neighbours() -> None:
    shots = _day(0, at=FAR) + _day(1) + _day(2, at=FAR)
    result = segment(shots, home=_home(), interpolation=INTERPOLATION)
    assert [e.away_evidence for e in result.events] == ['located', 'estimated', 'located']
    assert result.events[1].centre is None, 'an estimate is never the event centre'
    assert result.trips[0].away_evidence == 'located'


def test_an_estimate_near_home_closes_a_run() -> None:
    shots = (
        _day(0, at=FAR) + _day(1) + _day(2, at=FAR) + _day(3, at=NEAR) + _day(4) + _day(5, at=NEAR)
    )
    result = segment(shots, home=_home(), interpolation=INTERPOLATION)
    assert [e.away_evidence for e in result.events] == [
        'located',
        'estimated',
        'located',
        None,
        None,
        None,
    ]
    assert [(t.first, t.last) for t in result.trips] == [(0, 2)]


def test_no_estimate_when_the_neighbours_are_further_apart_in_time_than_the_limit() -> None:
    shots = _day(0, at=FAR) + _day(2) + _day(4, at=FAR)
    result = segment(shots, home=_home(), interpolation=INTERPOLATION)
    assert [e.away_evidence for e in result.events] == ['located', None, 'located']


def test_no_estimate_when_the_neighbours_are_far_apart() -> None:
    shots = _day(0, at=FAR) + _day(1) + _day(2, at=(-30.0, 100.0))
    result = segment(shots, home=_home(), interpolation=INTERPOLATION)
    assert result.events[1].away_evidence is None


def test_no_estimate_without_the_interpolation_numbers() -> None:
    shots = _day(0, at=FAR) + _day(1) + _day(2, at=FAR)
    assert segment(shots, home=_home()).events[1].away_evidence is None


def test_the_residence_valid_on_the_day_is_the_home() -> None:
    old = Residence(HOME, None, date(2026, 6, 14))
    new = Residence(FAR, date(2026, 6, 15), None)
    shots = _day(0, at=FAR) + _day(1, at=FAR) + _day(2, at=FAR) + _day(3, at=FAR)
    result = segment(shots, home=_home(old, new))
    # 13 and 14 June: far from the old home; 15 and 16 June: at the new one
    assert [e.away_evidence for e in result.events] == ['located', 'located', None, None]


def test_no_residence_means_no_position_evidence_but_the_clock_still_speaks() -> None:
    shots = [s for n in range(3) for s in _day(n, at=FAR, offset_min=HOME_OFFSET + 300)]
    result = segment(shots, home=HomeModel((), ZONE, None))
    assert [e.away_evidence for e in result.events] == ['timezone'] * 3


def test_a_carved_event_is_judged_against_the_same_home() -> None:
    shots = [s for n in range(3) for s in _day(n, at=FAR)]
    home = _home()
    seg = segment(shots, home=home)
    carved, _kept = carve_segmentation(
        seg, shots, {}, {}, frozenset(), policy='store', home=home, interpolation=None
    )
    assert carved == seg


def test_shots_of_reads_the_clock_offset_only_where_the_photo_has_a_utc_time() -> None:
    zone = timedelta(hours=2)
    rows = [
        (1, T0 - zone, T0, None, None),
        (2, None, T0 + timedelta(minutes=5), None, None),
        (3, T0 + timedelta(hours=1) - timedelta(minutes=330), T0 + timedelta(hours=1), None, None),
    ]
    shots = shots_of(rows)
    assert [s.offset_min for s in shots] == [120, None, 330]
