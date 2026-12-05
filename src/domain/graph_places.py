"""Places of the memories knowledge graph: the location ladder of an event, the frequent places, the residences
(``docs/design/photo_library/knowledge_graph_plan.md`` sections 7.1 and 7.2). Pure: rows in, wanted facts out.

*The ladder* gives an event at most one location fact, from the first rung that applies: ``located`` (the event holds
photos with a position), ``estimated`` (located photos on both sides in time within ``interpolate_hours`` and less than
``interpolate_km`` apart: PhotoPrism's rule), else none. An estimate is never written to a photo; it only feeds ``at``
relations with ``basis = 'estimated'`` at half the weight of ``located``.

*The places* come from located photos grouped by local day and a 100 m cell. The cells are clustered with DBSCAN
(done by the caller, :func:`unique_positions` and :func:`clusters_of` are the two ends), clusters within 1.5 km merge.
A cluster is a frequent place with enough visit days over enough span; a residence needs more days and span and a share
of nights; a work place is a frequent place whose days are mostly weekdays and whose photos are mostly daytime. Each
visit day extends the active range by 60 days (Ente's rule), and a move of house gives two ranged residences. A human
``home_place`` setting wins over inference.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from src.domain.graph_model import HomeModel, Residence
from src.domain.library_events import EARTH_RADIUS_KM, haversine_km
from src.domain.place_keys import admin1_key, country_key, locality_key, parse_place_key


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

BASE_RADIUS_KM: Final = 0.6
"""DBSCAN's neighbourhood: two cells within this distance are one place (Ente's ``BASE_RADIUS_KM``)."""
BASE_MERGE_RADIUS_KM: Final = 1.5
"""Clusters whose centres are this close are one place (Ente's ``BASE_MERGE_RADIUS_KM``)."""
EPS_RADIANS: Final = BASE_RADIUS_KM / EARTH_RADIUS_KM
NIGHT_FROM_HOUR: Final = 19
NIGHT_TO_HOUR: Final = 8
"""A photo is a night photo at or after the first hour and before the second (local time)."""
RESIDENCE_NIGHT_SHARE: Final = 0.2
"""The share of a residence's visit days that must hold a night photo."""
WORK_WEEKDAY_SHARE: Final = 0.6
"""The share of a work place's visit days that are weekdays (trackintel's OSNA split, counting days)."""
VISIT_RANGE_DAYS: Final = 60
"""Each visit day keeps the place active this many days before and after it (Ente)."""
RANGE_OVERLAP: Final = 0.5
"""Two residences may overlap by less than this share of the shorter range (a move of house overlaps a little; a
holiday home visited through the same years overlaps entirely, so it is not a second home)."""
MIDPOINT_HOURS: Final = 6
"""An estimate is the midpoint of both neighbours when both are this close in time, else the nearer one."""
ESTIMATED_WEIGHT: Final = 0.5
"""The weight of an estimated ``at`` relation against a located one."""
CONTAINS_MIN_M: Final = BASE_RADIUS_KM * 1000
"""An event is at a frequent place when its centre lies within the place's radius, or this distance."""

HOME: Final = 'home'
WORK: Final = 'work'
FREQUENT: Final = 'frequent'
LOCATED: Final = 'located'
ESTIMATED: Final = 'estimated'
INFERRED: Final = 'inferred'
SETTING: Final = 'setting'
GAZETTEER_KINDS: Final = ('locality', 'admin1', 'country')
PLACE_ENTITY: Final = 'place'
FREQUENT_ENTITY: Final = 'frequent_place'
"""The ``entities.kind`` of a gazetteer place and of a frequent place (``home``, ``work`` or ``frequent``)."""

Point = tuple[float, float]


@dataclass(frozen=True)
class PlaceRules:
    """The numbers of the places stage (the ``graph`` section of the memories profile)."""

    frequent_min_days: int
    frequent_min_span_days: int
    home_min_days: int
    home_min_span_days: int
    interpolate_hours: int
    interpolate_km: float


@dataclass(frozen=True)
class PlaceIds:
    """The gazetteer place of a photo (``photo_places``): country, first-level region, town."""

    country: str | None = None
    admin1: str | None = None
    geonames_id: int | None = None

    def place_keys(self) -> tuple[str, ...]:
        """The place keys of every level the ids name, finest first."""
        keys: list[str] = []
        if self.geonames_id is not None:
            keys.append(locality_key(self.geonames_id))
        if self.country is not None and self.admin1 is not None:
            keys.append(admin1_key(self.country, self.admin1))
        if self.country is not None:
            keys.append(country_key(self.country))
        return tuple(keys)

    def key(self) -> str | None:
        """The finest place key, ``None`` when the photo has no place."""
        keys = self.place_keys()
        return keys[0] if keys else None


def kind_of_key(key: str) -> str:
    """The ``place_kind`` of a gazetteer place key."""
    return parse_place_key(key).level


def within_pairs(ids: PlaceIds) -> tuple[tuple[str, str], ...]:
    """``(child key, parent key)`` of each step up the hierarchy the ids name."""
    keys = ids.place_keys()
    return tuple(pairwise(keys))


@dataclass(frozen=True)
class Cell:
    """The located photos of one local day in one 3-decimal cell (about 100 m) with their gazetteer place."""

    day: dt.date
    lat: float
    lon: float
    photos: int
    night: int
    place: PlaceIds | None = None


def unique_positions(cells: Iterable[Cell]) -> list[Point]:
    """The distinct cell positions in a fixed order, the rows DBSCAN clusters."""
    return sorted({(c.lat, c.lon) for c in cells})


def _mean(points: Sequence[tuple[Point, int]]) -> Point:
    total = sum(w for _p, w in points)
    return (sum(p[0] * w for p, w in points) / total, sum(p[1] * w for p, w in points) / total)


@dataclass(frozen=True, eq=False)
class Cluster:
    """A place the library's photos gather at: its centre, the farthest cell from it, the photos and night photos of
    each local day, and the gazetteer places its photos are in."""

    centre: Point
    radius_m: float
    photos: Mapping[dt.date, int]
    night: Mapping[dt.date, int]
    places: Mapping[PlaceIds, int] = field(default_factory=dict)

    @property
    def visit_days(self) -> int:
        return len(self.photos)

    @property
    def first(self) -> dt.date:
        return min(self.photos)

    @property
    def last(self) -> dt.date:
        return max(self.photos)

    @property
    def span_days(self) -> int:
        return (self.last - self.first).days

    @property
    def night_days(self) -> int:
        return sum(1 for n in self.night.values() if n > 0)

    @property
    def night_share(self) -> float:
        return self.night_days / self.visit_days

    @property
    def weekday_share(self) -> float:
        return sum(1 for d in self.photos if d.weekday() < 5) / self.visit_days

    @property
    def daytime_share(self) -> float:
        return 1 - sum(self.night.values()) / sum(self.photos.values())

    def active_range(self) -> tuple[dt.date, dt.date]:
        pad = dt.timedelta(days=VISIT_RANGE_DAYS)
        return self.first - pad, self.last + pad

    def place_ids(self) -> PlaceIds | None:
        """The finest gazetteer place most of the cluster's photos are in."""
        votes: Counter[str] = Counter()
        ids_of: dict[str, PlaceIds] = {}
        for ids, n in self.places.items():
            if (key := ids.key()) is not None:
                votes[key] += n
                ids_of[key] = ids
        if not votes:
            return None
        best = min(votes, key=lambda k: (-votes[k], k))
        return ids_of[best]

    def inside(self, key: str) -> bool:
        """Whether most of the cluster's photos with a place are in the place ``key`` (any level)."""
        parsed = parse_place_key(key)
        votes: Counter[bool] = Counter()
        for ids, n in self.places.items():
            if ids.key() is None:
                continue
            if parsed.level == 'locality':
                hit = ids.geonames_id == parsed.geonames_id
            elif parsed.level == 'admin1':
                hit = (ids.country, ids.admin1) == (parsed.country, parsed.admin1)
            else:
                hit = ids.country == parsed.country
            votes[hit] += n
        return votes[True] > votes[False]


def _group(cells: Sequence[Cell], labels: Mapping[Point, int]) -> list[list[Cell]]:
    groups: dict[int, list[Cell]] = {}
    for cell in cells:
        groups.setdefault(labels[(cell.lat, cell.lon)], []).append(cell)
    return [groups[k] for k in sorted(groups)]


def _centre_of(cells: Sequence[Cell]) -> Point:
    return _mean([((c.lat, c.lon), c.photos) for c in cells])


def _merge_close(groups: list[list[Cell]]) -> list[list[Cell]]:
    """Merge the closest two groups whose centres are within :data:`BASE_MERGE_RADIUS_KM`, until none are."""
    groups = [list(g) for g in groups]
    while True:
        centres = [_centre_of(g) for g in groups]
        best: tuple[float, int, int] | None = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = haversine_km(centres[i], centres[j])
                if d <= BASE_MERGE_RADIUS_KM and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            return groups
        _d, i, j = best
        groups[i].extend(groups.pop(j))


def clusters_of(cells: Sequence[Cell], labels: Mapping[Point, int]) -> list[Cluster]:
    """The clusters of ``cells``, one per DBSCAN label (``labels`` maps each cell position to its label), merged when
    their centres are within :data:`BASE_MERGE_RADIUS_KM`; oldest first."""
    out: list[Cluster] = []
    for group in _merge_close(_group(cells, labels)):
        centre = _centre_of(group)
        photos: Counter[dt.date] = Counter()
        night: Counter[dt.date] = Counter()
        places: Counter[PlaceIds] = Counter()
        for c in group:
            photos[c.day] += c.photos
            night[c.day] += c.night
            if c.place is not None:
                places[c.place] += c.photos
        radius = max(haversine_km(centre, (c.lat, c.lon)) for c in group) * 1000
        out.append(Cluster(centre, radius, dict(photos), dict(night), dict(places)))
    return sorted(out, key=lambda c: (c.first, c.centre))


@dataclass(frozen=True)
class HomeSetting:
    """The human ``home_place`` setting: the place key, the place's centre (``None`` when no photo is there) and
    the country when the key names it."""

    key: str
    centre: Point | None
    country: str | None = None


@dataclass(frozen=True)
class PlaceFact:
    """A frequent place as ``place_details`` holds it (kinds ``home``, ``work``, ``frequent``)."""

    kind: str
    centre: Point
    radius_m: float | None
    first_seen: dt.date | None
    last_seen: dt.date | None
    visit_days: int
    active_from: dt.date | None
    active_to: dt.date | None
    source: str
    within: str | None = None
    """The place key of the gazetteer place most of its photos are in (the ``within`` relation)."""
    country: str | None = None


@dataclass(frozen=True)
class StoredPlace:
    """A frequent place already in the graph: its entity and what it holds."""

    entity_key: int
    fact: PlaceFact


def _fact(cluster: Cluster, kind: str, *, ranged: bool) -> PlaceFact:
    start, end = cluster.active_range()
    ids = cluster.place_ids()
    return PlaceFact(
        kind=kind,
        centre=cluster.centre,
        radius_m=cluster.radius_m,
        first_seen=cluster.first,
        last_seen=cluster.last,
        visit_days=cluster.visit_days,
        active_from=start if ranged else None,
        active_to=end if ranged else None,
        source=INFERRED,
        within=None if ids is None else ids.key(),
        country=None if ids is None else ids.country,
    )


def _overlap(a: Cluster, b: Cluster) -> float:
    """The days the active ranges share, as a share of the shorter range."""
    (a0, a1), (b0, b1) = a.active_range(), b.active_range()
    shared = (min(a1, b1) - max(a0, b0)).days
    return max(shared, 0) / max(min((a1 - a0).days, (b1 - b0).days), 1)


def _qualifying(frequent: Sequence[Cluster], rules: PlaceRules) -> list[Cluster]:
    """The frequent places with enough days, span and share of nights to be a residence."""
    return [
        c
        for c in frequent
        if c.visit_days >= rules.home_min_days
        and c.span_days >= rules.home_min_span_days
        and c.night_share >= RESIDENCE_NIGHT_SHARE
    ]


def _residences(candidates: Sequence[Cluster]) -> list[Cluster]:
    """The residences among the candidates: the one with the most nights first, then each further one that does
    not sit on top of one already chosen (a move of house)."""
    chosen: list[Cluster] = []
    for c in sorted(candidates, key=lambda c: (-c.night_days, -c.visit_days, c.first, c.centre)):
        if all(_overlap(c, other) < RANGE_OVERLAP for other in chosen):
            chosen.append(c)
    return chosen


def _trimmed(homes: list[PlaceFact]) -> list[PlaceFact]:
    """Homes in time order. Each ends the day before the next begins when their ranges overlap. The first is open at
    its start and the last at its end: a library's owner was at home before the first photo there and is still after
    the last one, so the ranges only limit a home where another takes over."""
    ordered = sorted(homes, key=lambda f: (f.active_from or dt.date.min, f.centre))
    if not ordered:
        return []
    starts = [None, *(h.active_from for h in ordered[1:])]
    ends: list[dt.date | None] = [
        nxt.active_from - dt.timedelta(days=1) if nxt.active_from else home.active_to
        for home, nxt in pairwise(ordered)
    ]
    ends.append(None)
    return [
        replace(home, active_from=start, active_to=end)
        for home, start, end in zip(ordered, starts, ends, strict=True)
    ]


def _is_work(cluster: Cluster) -> bool:
    return cluster.weekday_share >= WORK_WEEKDAY_SHARE and cluster.daytime_share > 0.5


def plan_places(
    clusters: Sequence[Cluster], rules: PlaceRules, setting: HomeSetting | None = None
) -> list[PlaceFact]:
    """The frequent places: homes, work places and the others, with the human setting laid over the inference.

    With a ``setting`` the residences inside the set place are the homes (their centre and range); an inferred
    residence outside it is a frequent place, never home; with none inside, the home is the set place itself
    (source ``setting``, no range). With no setting the inferred residences are the homes; with none, no home.
    """
    frequent = [
        c
        for c in clusters
        if c.visit_days >= rules.frequent_min_days and c.span_days >= rules.frequent_min_span_days
    ]
    qualifying = _qualifying(frequent, rules)
    if setting is None:
        homes, elsewhere = _residences(qualifying), []
    else:
        inside = [c for c in qualifying if c.inside(setting.key)]
        homes = _residences(inside)
        elsewhere = [c for c in qualifying if c not in inside]
    facts = _trimmed([_fact(c, HOME, ranged=True) for c in homes])
    if setting is not None and not homes and setting.centre is not None:
        facts.append(
            PlaceFact(
                kind=HOME,
                centre=setting.centre,
                radius_m=None,
                first_seen=None,
                last_seen=None,
                visit_days=0,
                active_from=None,
                active_to=None,
                source=SETTING,
                within=setting.key,
                country=setting.country,
            )
        )
    for c in frequent:
        if c in homes:
            continue
        kind = WORK if c not in elsewhere and _is_work(c) else FREQUENT
        facts.append(_fact(c, kind, ranged=kind == WORK))
    return facts


def home_model(
    places: Iterable[PlaceFact], time_zone: str | None, country_code: str | None
) -> HomeModel:
    """The home model of the places: the residences are the ``home`` places (centre and range)."""
    return HomeModel(
        tuple(Residence(p.centre, p.active_from, p.active_to) for p in places if p.kind == HOME),
        time_zone,
        country_code,
    )


def home_country(places: Iterable[PlaceFact], setting: HomeSetting | None) -> str | None:
    """The country of home: the set place's when it names one, else that of the most recent home."""
    if setting is not None and setting.country is not None:
        return setting.country
    homes = sorted(
        (p for p in places if p.kind == HOME and p.country is not None),
        key=lambda p: p.active_from or dt.date.min,
    )
    return homes[-1].country if homes else None


def carry_over(stored: Sequence[tuple[int, Point]], wanted: Sequence[Point]) -> dict[int, int]:
    """Which stored place each wanted one continues: the closest pairs within :data:`BASE_MERGE_RADIUS_KM` first,
    each stored place and each wanted one used once. Maps the index in ``wanted`` to the stored entity key."""
    pairs = sorted(
        (d, i, key)
        for i, centre in enumerate(wanted)
        for key, old in stored
        if (d := haversine_km(centre, old)) <= BASE_MERGE_RADIUS_KM
    )
    taken_wanted: set[int] = set()
    taken_stored: set[int] = set()
    out: dict[int, int] = {}
    for _d, i, key in pairs:
        if i not in taken_wanted and key not in taken_stored:
            out[i] = key
            taken_wanted.add(i)
            taken_stored.add(key)
    return out


# --- the location ladder ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceCount:
    """Located photos of an event at one gazetteer place (``ids`` is ``None`` for a photo with no place)."""

    ids: PlaceIds | None
    photos: int


@dataclass(frozen=True)
class EventPlaces:
    """What an event holds: its span, its centre, how many of its shown photos are located and where."""

    event_key: int
    start: dt.datetime
    end: dt.datetime
    centre: Point | None
    located: int
    places: tuple[PlaceCount, ...] = ()


@dataclass(frozen=True)
class Neighbour:
    """A located photo next to an event in time."""

    at: dt.datetime
    position: Point
    ids: PlaceIds | None = None


@dataclass(frozen=True)
class Neighbours:
    before: Neighbour | None
    after: Neighbour | None


@dataclass(frozen=True)
class LocationFact:
    """The one location fact of an event: how it was known, where, the place and the weight of its ``at``."""

    event_key: int
    basis: str
    centre: Point
    ids: PlaceIds | None
    weight: float
    photos: int
    start: dt.datetime
    end: dt.datetime

    @property
    def circle_weight(self) -> float:
        """The weight of the ``at`` row to the frequent place that holds the event: whole when located, the
        estimate's weight when estimated."""
        return 1.0 if self.basis == LOCATED else ESTIMATED_WEIGHT


def _located(event: EventPlaces) -> LocationFact | None:
    if event.centre is None:
        return None
    votes: Counter[str] = Counter()
    ids_of: dict[str, PlaceIds] = {}
    for count in event.places:
        if count.ids is not None and (key := count.ids.key()) is not None:
            votes[key] += count.photos
            ids_of[key] = count.ids
    if not votes:
        return LocationFact(
            event.event_key, LOCATED, event.centre, None, 0.0, 0, event.start, event.end
        )
    best = min(votes, key=lambda k: (-votes[k], k))
    return LocationFact(
        event.event_key,
        LOCATED,
        event.centre,
        ids_of[best],
        votes[best] / event.located,
        votes[best],
        event.start,
        event.end,
    )


def _estimated(event: EventPlaces, near: Neighbours, rules: PlaceRules) -> LocationFact | None:
    before, after = near.before, near.after
    if before is None or after is None:
        return None
    gap_before, gap_after = event.start - before.at, after.at - event.end
    limit = dt.timedelta(hours=rules.interpolate_hours)
    zero = dt.timedelta(0)
    if not (zero <= gap_before <= limit and zero <= gap_after <= limit):
        return None
    if haversine_km(before.position, after.position) >= rules.interpolate_km:
        return None
    nearer = before if gap_before <= gap_after else after
    close = dt.timedelta(hours=MIDPOINT_HOURS)
    if gap_before <= close and gap_after <= close:
        centre = (
            (before.position[0] + after.position[0]) / 2,
            (before.position[1] + after.position[1]) / 2,
        )
    else:
        centre = nearer.position
    return LocationFact(
        event.event_key, ESTIMATED, centre, nearer.ids, ESTIMATED_WEIGHT, 0, event.start, event.end
    )


def locate(event: EventPlaces, near: Neighbours | None, rules: PlaceRules) -> LocationFact | None:
    """The location fact of an event from the first rung that applies: its own located photos, then the estimate
    from the neighbours (``near``, read only for an event with no located photo), else ``None``."""
    if event.located:
        return _located(event)
    return None if near is None else _estimated(event, near, rules)


def contained_by(centre: Point, places: Sequence[tuple[int, Point, float | None]]) -> int | None:
    """The key of the frequent place whose circle holds ``centre`` (the closest one), ``None`` when none does.
    ``places`` are ``(entity key, centre, radius in metres)``."""
    best: tuple[float, int] | None = None
    for key, there, radius_m in places:
        d_m = haversine_km(centre, there) * 1000
        if d_m <= max(radius_m or 0.0, CONTAINS_MIN_M) and (best is None or d_m < best[0]):
            best = (d_m, key)
    return None if best is None else best[1]


# --- the gazetteer places the facts name -----------------------------------------------------------------------


@dataclass(frozen=True)
class GazetteerFact:
    """A gazetteer place as ``place_details`` holds it, from the events at it."""

    key: str
    kind: str
    centre: Point
    first_seen: dt.date
    last_seen: dt.date
    visit_days: int


@dataclass
class _Seen:
    first: dt.date
    last: dt.date
    days: set[dt.date]
    lat: float = 0.0
    lon: float = 0.0
    n: int = 0


class PlaceTally:
    """The gazetteer places the location facts name, with the first and last local day, the distinct days and the
    mean position of the events at each; and the ``within`` pairs of the hierarchy."""

    def __init__(self) -> None:
        self._seen: dict[str, _Seen] = {}
        self.within: set[tuple[str, str]] = set()

    def add(self, fact: LocationFact) -> None:
        if fact.ids is None:
            return
        days = {fact.start.date(), fact.end.date()}
        for key in fact.ids.place_keys():
            seen = self._seen.setdefault(key, _Seen(min(days), max(days), set()))
            seen.first = min(seen.first, *days)
            seen.last = max(seen.last, *days)
            seen.days |= days
            seen.lat += fact.centre[0]
            seen.lon += fact.centre[1]
            seen.n += 1
        self.within.update(within_pairs(fact.ids))

    def keys(self) -> list[str]:
        return sorted(self._seen)

    def facts(self, decimals: int | None = None) -> list[GazetteerFact]:
        """The tally as facts, centres rounded to ``decimals`` places when given (the coarse location policy)."""
        out: list[GazetteerFact] = []
        for key in self.keys():
            s = self._seen[key]
            lat, lon = s.lat / s.n, s.lon / s.n
            if decimals is not None:
                lat, lon = round(lat, decimals), round(lon, decimals)
            out.append(
                GazetteerFact(key, kind_of_key(key), (lat, lon), s.first, s.last, len(s.days))
            )
        return out
