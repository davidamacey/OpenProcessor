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
* events of one local calendar day whose gap is within :data:`SAME_DAY_MERGE_GAP` and that lie at the same
  place (no place boundary between them and centres not more than :data:`PLACE_JUMP_KM` apart) are one
  event, an outing: the adaptive gap finds the pauses of a day (a meal, a rest, a walk with the phone put
  away), and a person reads the pieces as one day twice. This is the time-scale reading of Cooper, Foote,
  Girgensohn and Wilcox (2005, "Temporal event clustering for digital photo collections", ACM TOMM 1(3):
  https://dl.acm.org/doi/10.1145/1083314.1083317): an event is a run whose photos are close at a coarse scale
  even when a finer scale splits it; a day boundary and a change of place always stay a boundary;
* an event whose centre is more than :data:`TRIP_KM` from home is away; a run of away events (events
  with no position between them do not break it) that touches at least two local calendar days is a
  trip, cut where the run is quiet for more than :data:`TRIP_MAX_GAP` between two events or would
  last more than :data:`TRIP_MAX_DAYS` calendar days (a stay that long is a move, and one "trip" over
  years is not a trip). Under the location policy ``drop`` there are no positions, so no place boundary, centre or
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

SEGMENTER_VERSION = '2'
HALF_WINDOW = 10
K = math.log(17)
MIN_SPLIT_GAP = timedelta(minutes=30)
MAX_GAP = timedelta(hours=12)
PLACE_JUMP_KM = 50.0
PLACE_MIN_GAP = timedelta(minutes=30)
SMALL_EVENT = 3
SMALL_JOIN = timedelta(hours=2)
SAME_DAY_MERGE_GAP = timedelta(hours=4)
TRIP_KM = 100.0
TRIP_MIN_DAYS = 2
TRIP_MAX_DAYS = 45
TRIP_MAX_GAP = timedelta(days=5)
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
    """A trip: the events at ``first`` to ``last`` (indexes into :attr:`Segmentation.events`); ``first``
    above ``last`` is a trip that holds no event of its own (see :func:`carve_segmentation`)."""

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


def _one_outing(
    before: list[Shot], after: list[Shot], place_keys: set[int], gap: timedelta
) -> bool:
    """Whether two consecutive runs are one outing: one local calendar day, a gap within ``gap``, no
    place boundary between them and centres within :data:`PLACE_JUMP_KM`. ``place_keys`` are the photo keys
    that end a run at a place boundary."""
    if before[-1].local.date() != after[0].local.date() or after[0].at - before[-1].at > gap:
        return False
    if before[-1].photo_key in place_keys:
        return False
    a, b = _centre(before, 'store'), _centre(after, 'store')
    return a is None or b is None or haversine_km(a, b) <= PLACE_JUMP_KM


def _merge_outings(
    runs: list[list[Shot]], place_keys: set[int], gap: timedelta
) -> list[list[Shot]]:
    """Consecutive runs that are one outing (:func:`_one_outing`) joined into one."""
    merged: list[list[Shot]] = []
    for run in runs:
        if merged and _one_outing(merged[-1], run, place_keys, gap):
            merged[-1] = merged[-1] + run
        else:
            merged.append(list(run))
    return merged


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


def _ends_run(first: Segment, last: Segment, event: Segment) -> bool:
    """Whether ``event`` cannot belong to the run that starts at ``first`` and last held ``last``: too long a
    quiet gap before it, or a run that would pass :data:`TRIP_MAX_DAYS`."""
    quiet = event.start_local - last.end_local > TRIP_MAX_GAP
    days = (event.end_local.date() - first.start_local.date()).days + 1
    return quiet or days > TRIP_MAX_DAYS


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
        if run and _ends_run(events[run[0]], events[run[-1]], event):
            close()
        if event.away_from_home or (event.centre is None and run):
            run.append(i)
        else:
            close()
    close()
    return found


def _segment_of(run: list[Shot], policy: str, home: tuple[float, float] | None) -> Segment:
    """The event of ``run`` (photos in time order)."""
    centre = _centre(run, policy)
    away = home is not None and centre is not None and haversine_km(home, centre) > TRIP_KM
    return Segment(
        tuple(s.photo_key for s in run),
        min(s.local for s in run),
        max(s.local for s in run),
        run[0].at,
        run[-1].at,
        centre,
        away,
    )


def _trip_span(first: int, last: int, run: list[Shot], policy: str) -> TripSpan:
    """The trip of ``run`` (the photos of its events in time order) over the events ``first`` to ``last``."""
    return TripSpan(
        first,
        last,
        tuple(s.photo_key for s in run),
        min(s.local for s in run),
        max(s.local for s in run),
        _centre(run, policy),
    )


def segment(
    shots: list[Shot],
    *,
    policy: str = 'store',
    home: tuple[float, float] | None = None,
    same_day_gap: timedelta = SAME_DAY_MERGE_GAP,
) -> Segmentation:
    """The events and trips of ``shots`` (any order) under the location ``policy``; ``home`` is the
    centre of the home place, ``None`` while it is unknown (no trip then); ``same_day_gap`` is the
    largest gap inside one local day that still makes one outing."""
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
    runs = _merge_outings(runs, {ordered[i].photo_key for i in place_cuts}, same_day_gap)
    events = [_segment_of(run, policy, home) for run in runs]
    by_key = {s.photo_key: s for s in ordered}
    trips = []
    for first, last in _trips(events):
        members = events[first : last + 1]
        keys = tuple(k for e in members for k in e.photo_keys)
        trips.append(_trip_span(first, last, [by_key[k] for k in keys], policy))
    return Segmentation(tuple(events), tuple(trips))


def jaccard(a: set[int], b: set[int]) -> float:
    """The overlap of two sets of photo keys: shared over all, ``0`` for two empty sets."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _share(held: set[int], group: set[int]) -> float:
    """The part of ``held`` that lies in ``group``: late photos only add, so this is not :func:`jaccard`."""
    return len(held & group) / len(held) if held else 0.0


def _assign(pairs: list[tuple[float, int, int]], kept: dict[int, int], taken: set[int]) -> None:
    """Take ``(-score, old key, group index)`` pairs best first, each old key and each group once."""
    for _neg, old_key, i in sorted(pairs):
        if old_key in kept or i in taken:
            continue
        kept[old_key] = i
        taken.add(i)


def match_kept(
    old: dict[int, set[int]],
    new: list[set[int]],
    *,
    minimum: float = 0.5,
    pinned: frozenset[int] = frozenset(),
) -> dict[int, int]:
    """Which new group keeps which old entity: ``{old_key: index in new}``. The pairs are taken best
    first and each old key and each new group at most once.

    The ``pinned`` entities (a person's claim or accepted match hangs on them) go first, over every
    group that holds any of their photos, by the share of their own photos in the group: late photos
    only add, so no minimum applies and an entity whose best group went to another pinned one takes
    its next best. The others follow over the groups still free: overlap (:func:`jaccard`) of at
    least ``minimum``."""
    kept: dict[int, int] = {}
    taken: set[int] = set()
    _assign(
        [
            (-share, k, i)
            for k in pinned
            if k in old
            for i, group in enumerate(new)
            if (share := _share(old[k], group)) > 0
        ],
        kept,
        taken,
    )
    _assign(
        [
            (-score, old_key, i)
            for old_key, members in old.items()
            if old_key not in kept
            for i, group in enumerate(new)
            if i not in taken and (score := jaccard(members, group)) >= minimum
        ],
        kept,
        taken,
    )
    return kept


def carve_pinned(
    old: dict[int, set[int]],
    groups: list[set[int]],
    kept: dict[int, int],
    pinned: frozenset[int],
) -> tuple[list[set[int]], dict[int, set[int]]]:
    """No photo in two entities of one kind. A pinned entity left without a group (``kept`` lacks it)
    whose photos still lie in groups another pinned entity took gets its own photos back: the groups
    without them, and ``{old key: its photos that lie in any group}``. A pinned entity none of whose
    photos is in a group is absent from the second result: it holds no group, so nothing is doubled."""
    in_groups = set().union(*groups) if groups else set()
    carved = {
        k: own for k in sorted(pinned) if k in old and k not in kept and (own := old[k] & in_groups)
    }
    taken = set().union(*carved.values()) if carved else set()
    return [g - taken for g in groups], carved


def _run_of(by_key: dict[int, Shot], keys: set[int]) -> list[Shot]:
    return sorted((by_key[k] for k in keys), key=lambda s: (s.at, s.photo_key))


def carve_segmentation(
    seg: Segmentation,
    shots: Sequence[Shot],
    old_events: dict[int, set[int]],
    old_trips: dict[int, set[int]],
    pinned: frozenset[int],
    *,
    policy: str,
    home: tuple[float, float] | None,
) -> tuple[Segmentation, frozenset[int]]:
    """``seg`` with every pinned stored event and trip that late photos merged into another's group
    given its own photos back (:func:`carve_pinned`), and the keys of those entities. A group that lost
    photos is rebuilt from its remaining shots; each carved entity is a new event or trip appended after
    the others, in key order. A carved trip holds no event of the run (``first`` is above ``last``), so
    the events stay parented to the trip that kept the group."""
    carved_keys: set[int] = set()
    if not pinned:
        return seg, frozenset()
    by_key = {s.photo_key: s for s in shots}
    groups = [set(e.photo_keys) for e in seg.events]
    pin = frozenset(pinned & old_events.keys())
    kept = match_kept(old_events, groups, pinned=pin)
    reduced, carved = carve_pinned(old_events, groups, kept, pin)
    events = [
        e if r == g else _segment_of(_run_of(by_key, r), policy, home)
        for e, g, r in zip(seg.events, groups, reduced, strict=True)
    ]
    events += [_segment_of(_run_of(by_key, own), policy, home) for own in carved.values()]
    carved_keys |= carved.keys()
    trip_groups = [set(t.photo_keys) for t in seg.trips]
    pin = frozenset(pinned & old_trips.keys())
    kept = match_kept(old_trips, trip_groups, pinned=pin)
    reduced, carved = carve_pinned(old_trips, trip_groups, kept, pin)
    trips = [
        t if r == g else _trip_span(t.first, t.last, _run_of(by_key, r), policy)
        for t, g, r in zip(seg.trips, trip_groups, reduced, strict=True)
    ]
    trips += [
        _trip_span(len(events), len(events) - 1, _run_of(by_key, own), policy)
        for own in carved.values()
    ]
    carved_keys |= carved.keys()
    return Segmentation(tuple(events), tuple(trips)), frozenset(carved_keys)


SEGMENTER_PARAMS = {
    'k': round(K, 6),
    'half_window': HALF_WINDOW,
    'min_split_gap_s': int(MIN_SPLIT_GAP.total_seconds()),
    'max_gap_s': int(MAX_GAP.total_seconds()),
    'place_jump_km': PLACE_JUMP_KM,
    'place_min_gap_s': int(PLACE_MIN_GAP.total_seconds()),
    'small_event': SMALL_EVENT,
    'small_join_s': int(SMALL_JOIN.total_seconds()),
    'same_day_merge_gap_s': int(SAME_DAY_MERGE_GAP.total_seconds()),
    'trip_km': TRIP_KM,
    'trip_min_days': TRIP_MIN_DAYS,
    'trip_max_days': TRIP_MAX_DAYS,
    'trip_max_gap_days': TRIP_MAX_GAP.days,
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
