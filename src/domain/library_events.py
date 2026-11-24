"""Events and trips: a library's photos grouped by time and place alone. Pure: no database.

Order and gaps use the instant of each photo (UTC, or the local time shifted by the library's home
offset when a photo has no UTC time), so a change of time zone or a daylight-saving step never
splits an event; the local time only gives an event its start, end and calendar days.

The rules (spec ``30_p2c_create.md`` section 2):

* a boundary after photo ``N`` when ``log(g_N) >= K + mean(log g_{N+i}, i = -d..d)`` with ``d = 10``
  and ``K = log 17``: the adaptive gap of PhotoTOC (Platt, Czerwinski and Field, 2003:
  https://www.microsoft.com/en-us/research/publication/phototoc-automatic-clustering-for-browsing-personal-photographs/),
  whose value ``K = log 17`` (a gap 17 times the local geometric mean) is the one the research notes
  cite; two guards of this build: a gap below :data:`MIN_SPLIT_GAP` never splits and one of at least
  :data:`MAX_GAP` always does (the rule alone finds no boundary where the library is sparse);
* a place boundary where consecutive located photos are more than :data:`PLACE_JUMP_KM` apart with a
  gap above :data:`PLACE_MIN_GAP`;
* an event of fewer than :data:`SMALL_EVENT` photos joins its nearer neighbour when the gap is within
  :data:`SMALL_JOIN` and the boundary between them is a time boundary, else it stays alone;
* an event whose centre is more than :data:`TRIP_KM` from home is away; a run of away events (events
  with no position between them do not break it) that touches at least two local calendar days is a
  trip. Under the location policy ``drop`` there are no positions, so no place boundary, centre or
  trip; under ``store_coarse`` a centre is rounded like the positions.

The gap constants are the paper's and plan values; the calibration against a labelled sample is owed
to the gate (the owner's eye on his library).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING

from src.domain.location_policy import COARSE_DECIMALS


if TYPE_CHECKING:
    from collections.abc import Sequence

SEGMENTER_VERSION = '1'
HALF_WINDOW = 10
K = math.log(17)
MIN_SPLIT_GAP = timedelta(minutes=30)
MAX_GAP = timedelta(hours=12)
PLACE_JUMP_KM = 50.0
PLACE_MIN_GAP = timedelta(minutes=30)
SMALL_EVENT = 3
SMALL_JOIN = timedelta(hours=2)
TRIP_KM = 100.0
TRIP_MIN_DAYS = 2
NIGHT_FROM_HOUR = 22
NIGHT_TO_HOUR = 6
EARTH_RADIUS_KM = 6371.0088
CENTRE_DECIMALS = 4


@dataclass(frozen=True)
class Shot:
    """One photo as the segmenter sees it."""

    photo_key: int
    at: datetime
    local: datetime
    lat: float | None = None
    lon: float | None = None


@dataclass(frozen=True)
class Segment:
    """A run of photos: an event."""

    photo_keys: tuple[int, ...]
    start_local: datetime
    end_local: datetime
    first_at: datetime
    last_at: datetime
    centre: tuple[float, float] | None
    away_from_home: bool


@dataclass(frozen=True)
class TripSpan:
    """A trip: the events at ``first`` to ``last`` (indexes into :attr:`Segmentation.events`)."""

    first: int
    last: int
    photo_keys: tuple[int, ...]
    start_local: datetime
    end_local: datetime
    centre: tuple[float, float] | None


@dataclass(frozen=True)
class Segmentation:
    events: tuple[Segment, ...]
    trips: tuple[TripSpan, ...]


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The great-circle distance of two ``(lat, lon)`` points in kilometres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, h)))


def _log_gaps(shots: list[Shot]) -> list[float]:
    """``log`` of each gap in minutes, a gap under a minute counting as one minute."""
    return [math.log(max((b.at - a.at).total_seconds() / 60.0, 1.0)) for a, b in pairwise(shots)]


def _time_boundary(shots: list[Shot], logs: list[float], i: int) -> bool:
    gap = shots[i + 1].at - shots[i].at
    if gap >= MAX_GAP:
        return True
    if gap < MIN_SPLIT_GAP:
        return False
    window = logs[max(0, i - HALF_WINDOW) : i + HALF_WINDOW + 1]
    return logs[i] >= K + sum(window) / len(window)


def _place_boundaries(shots: list[Shot]) -> set[int]:
    """Indexes ``i`` where the jump from the last located photo up to ``i`` is a place boundary."""
    out: set[int] = set()
    last: int | None = None
    for i, shot in enumerate(shots):
        if shot.lat is None or shot.lon is None:
            continue
        if last is not None and i > 0:
            before = shots[last]
            far = haversine_km((before.lat or 0.0, before.lon or 0.0), (shot.lat, shot.lon))
            if far > PLACE_JUMP_KM and shot.at - before.at > PLACE_MIN_GAP:
                out.add(i - 1)
        last = i
    return out


def _chunks(shots: list[Shot], cuts: list[int]) -> list[list[Shot]]:
    """Runs of ``shots`` split after each index of ``cuts`` (ascending)."""
    runs: list[list[Shot]] = []
    start = 0
    for i in cuts:
        runs.append(shots[start : i + 1])
        start = i + 1
    runs.append(shots[start:])
    return runs


def _join_small(
    runs: list[list[Shot]], place_cuts: set[int], offsets: list[int]
) -> list[list[Shot]]:
    """Join each run of fewer than :data:`SMALL_EVENT` photos to its nearer neighbour when the gap is
    within :data:`SMALL_JOIN` and no place boundary lies between them. ``offsets[i]`` is the index in
    the ordered shots of the last photo of run ``i``."""
    runs = [list(r) for r in runs]
    ends = list(offsets)
    changed = True
    while changed:
        changed = False
        for i, run in enumerate(runs):
            if len(run) >= SMALL_EVENT:
                continue
            options: list[tuple[timedelta, int]] = []
            if i > 0 and ends[i - 1] not in place_cuts:
                options.append((run[0].at - runs[i - 1][-1].at, i - 1))
            if i + 1 < len(runs) and ends[i] not in place_cuts:
                options.append((runs[i + 1][0].at - run[-1].at, i + 1))
            options = [o for o in options if o[0] <= SMALL_JOIN]
            if not options:
                continue
            _gap, j = min(options)
            lo, hi = sorted((i, j))
            runs[lo : hi + 1] = [runs[lo] + runs[hi]]
            ends[lo : hi + 1] = [ends[hi]]
            changed = True
            break
    return runs


def _centre(shots: list[Shot], policy: str) -> tuple[float, float] | None:
    if policy == 'drop':
        return None
    located = [(s.lat, s.lon) for s in shots if s.lat is not None and s.lon is not None]
    if not located:
        return None
    lat = sum(p[0] for p in located) / len(located)
    lon = sum(p[1] for p in located) / len(located)
    digits = COARSE_DECIMALS if policy == 'store_coarse' else CENTRE_DECIMALS
    return round(lat, digits), round(lon, digits)


def _trips(events: list[Segment]) -> list[tuple[int, int]]:
    """Index pairs ``(first, last)`` of the runs of away events that span two local days."""
    found: list[tuple[int, int]] = []
    run: list[int] = []

    def close() -> None:
        while run and not events[run[-1]].away_from_home:
            run.pop()
        if run:
            days = (events[run[-1]].end_local.date() - events[run[0]].start_local.date()).days + 1
            if days >= TRIP_MIN_DAYS:
                found.append((run[0], run[-1]))
        run.clear()

    for i, event in enumerate(events):
        if event.away_from_home or (event.centre is None and run):
            run.append(i)
        else:
            close()
    close()
    return found


def segment(
    shots: list[Shot], *, policy: str = 'store', home: tuple[float, float] | None = None
) -> Segmentation:
    """The events and trips of ``shots`` (any order) under the location ``policy``; ``home`` is the
    centre of the home place, ``None`` while it is unknown (no trip then)."""
    located = policy != 'drop'
    ordered = sorted(
        (s if located else Shot(s.photo_key, s.at, s.local) for s in shots),
        key=lambda s: (s.at, s.photo_key),
    )
    if not ordered:
        return Segmentation((), ())
    logs = _log_gaps(ordered)
    time_cuts = {i for i in range(len(ordered) - 1) if _time_boundary(ordered, logs, i)}
    place_cuts = _place_boundaries(ordered) if located else set()
    cuts = sorted(time_cuts | place_cuts)
    runs = _join_small(_chunks(ordered, cuts), place_cuts, [*cuts, len(ordered) - 1])
    events: list[Segment] = []
    for run in runs:
        centre = _centre(run, policy)
        away = home is not None and centre is not None and haversine_km(home, centre) > TRIP_KM
        events.append(
            Segment(
                tuple(s.photo_key for s in run),
                min(s.local for s in run),
                max(s.local for s in run),
                run[0].at,
                run[-1].at,
                centre,
                away,
            )
        )
    by_key = {s.photo_key: s for s in ordered}
    trips = []
    for first, last in _trips(events):
        members = events[first : last + 1]
        keys = tuple(k for e in members for k in e.photo_keys)
        trips.append(
            TripSpan(
                first,
                last,
                keys,
                min(e.start_local for e in members),
                max(e.end_local for e in members),
                _centre([by_key[k] for k in keys], policy),
            )
        )
    return Segmentation(tuple(events), tuple(trips))


def jaccard(a: set[int], b: set[int]) -> float:
    """The overlap of two sets of photo keys: shared over all, ``0`` for two empty sets."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def match_kept(
    old: dict[int, set[int]], new: list[set[int]], *, minimum: float = 0.5
) -> dict[int, int]:
    """Which new group keeps which old entity: ``{old_key: index in new}``. The pairs are taken best
    overlap first and each old key and each new group at most once; an overlap below ``minimum`` keeps
    nothing."""
    pairs = sorted(
        (
            (-score, old_key, i)
            for old_key, members in old.items()
            for i, group in enumerate(new)
            if (score := jaccard(members, group)) >= minimum
        )
    )
    kept: dict[int, int] = {}
    taken: set[int] = set()
    for _neg, old_key, i in pairs:
        if old_key in kept or i in taken:
            continue
        kept[old_key] = i
        taken.add(i)
    return kept


SEGMENTER_PARAMS = {
    'k': round(K, 6),
    'half_window': HALF_WINDOW,
    'min_split_gap_s': int(MIN_SPLIT_GAP.total_seconds()),
    'max_gap_s': int(MAX_GAP.total_seconds()),
    'place_jump_km': PLACE_JUMP_KM,
    'place_min_gap_s': int(PLACE_MIN_GAP.total_seconds()),
    'small_event': SMALL_EVENT,
    'small_join_s': int(SMALL_JOIN.total_seconds()),
    'trip_km': TRIP_KM,
    'trip_min_days': TRIP_MIN_DAYS,
}
"""The numbers of the rules: the parameters of the ``events`` analyser, so a changed number is a new
analyser and every photo is a candidate for a new run."""


def shots_of(
    rows: Sequence[tuple[int, datetime | None, datetime, float | None, float | None]],
) -> list[Shot]:
    """Photos as ``(key, UTC time or None, local time, lat, lon)`` in local order made into
    :class:`Shot`. A photo with no UTC time takes the clock offset of the nearest earlier photo that
    has both (else the nearest later one, else none): the library's own offset at that time."""
    offsets = [None if r[1] is None else r[2] - r[1] for r in rows]
    first = next((o for o in offsets if o is not None), timedelta(0))
    out: list[Shot] = []
    current = first
    for (key, _utc, local, lat, lon), offset in zip(rows, offsets, strict=True):
        if offset is not None:
            current = offset
        out.append(Shot(key, local - current, local, lat, lon))
    return out
