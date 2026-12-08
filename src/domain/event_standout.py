"""Which events stand out: an ordinary day is no memory and no entry of the Events list.

A segmentation cuts every run of photos into an event, and most runs are routine (a few photos of an
ordinary day). A person wants the events with something about them: an outing away from home, a trip, a
stay of several days, a day with far more photos than that library's usual day, a place seen rarely or
for the first time, many people (every person cluster counts and a named one counts twice, since a new
library has none named). Apple Photos works the same way: its memories favour trips, people and
meaningful events, not every day (``docs/design/photo_library/01_feature_research.md``, the
memories rows; ``30_p2c_create.md`` section 4.3, the novelty and importance terms).

Each signal is a term between 0 and 1; the score is their weighted sum and an event is *notable* when it
reaches ``StandoutBar.threshold``. Screenshots, documents and receipts (the utility photos: a utility meaning, its
keep-out band, or the file's metadata) are kept out of every memory, so they count toward no day's volume and no
usual day, and a single day at home that is mostly such photos (``StandoutBar.utility_day_share``) is paperwork,
not a memory, whatever else lifts its score. The numbers are all fields of the ``memories_profile`` (``standout``), so
a tuning run sweeps them. Pure: no database; the library's usual day and its rare places are read from the
events handed in, so one call over the whole library is the whole rule (a harness can run it read-only).
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from src.schemas.curation.memories_profile import StandoutBar

TERMS: Final = (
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
"""The signals, in the order a score lists them; each has a ``weight_<name>`` in the bar."""
TRIP: Final = 'trip'


@dataclass(frozen=True)
class EventFacts:
    """What the rule reads of one event or trip: the stored facts of its details plus the people in its
    photos: ``people`` person clusters seen in enough of them, ``named_people`` of those named."""

    key: int
    kind: str
    start_local: dt.datetime
    end_local: dt.datetime
    photo_count: int
    away_from_home: bool = False
    in_trip: bool = False
    place_label: str | None = None
    people: int = 0
    named_people: int = 0
    first_place: float = 0.0
    """1.0 for the first visit to a country other than home's, 0.6 for a town far from home, else 0."""
    reunion: float = 0.0
    """1.0 when an important person or a group is together again after a long gap."""
    group_present: float = 0.0
    """The members of the strongest group at the event over three, at most 1."""
    occasion: float = 0.0
    """1.0 on a holiday or a present person's birthday, 0.5 on an eve."""
    utility_photos: int = 0
    """Photos of the event that are screenshots, documents or receipts (no memory holds them)."""

    @property
    def shown_photos(self) -> int:
        """The photos a memory could show: all of them but the utility photos."""
        return max(self.photo_count - self.utility_photos, 0)

    @property
    def utility_share(self) -> float:
        return self.utility_photos / self.photo_count if self.photo_count else 0.0


@dataclass(frozen=True)
class Standout:
    """The terms (0 to 1 each), the weighted score and whether it reaches the bar."""

    terms: Mapping[str, float]
    score: float
    notable: bool


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def usual_day(events: Sequence[EventFacts]) -> float:
    """The photos of a usual day of the library: the median, over the local days that have an event, of
    the photos a memory could show of the events that start that day (0 for no event)."""
    per_day: Counter[dt.date] = Counter()
    for e in events:
        per_day[e.start_local.date()] += e.shown_photos
    return float(statistics.median(per_day.values())) if per_day else 0.0


def place_counts(events: Sequence[EventFacts]) -> Counter[str]:
    """How many events (not trips) each place label has."""
    return Counter(e.place_label for e in events if e.kind != TRIP and e.place_label)


def _terms(
    e: EventFacts, bar: StandoutBar, usual: float, places: Mapping[str, int]
) -> dict[str, float]:
    days = (e.end_local.date() - e.start_local.date()).days + 1
    ratio = e.shown_photos / max(usual, 1.0)
    rare = e.place_label is not None and places.get(e.place_label, 0) <= bar.rare_place_events
    return {
        'away': 1.0 if e.kind == TRIP or e.away_from_home or e.in_trip else 0.0,
        'span': _clamp((days - 1) / max(bar.span_days_full - 1, 1)),
        'volume': _clamp((ratio - 1.0) / (bar.volume_factor - 1.0)),
        'place': 1.0 if rare else 0.0,
        'people': _clamp((e.people + e.named_people) / bar.people_full),
        'first': _clamp(e.first_place),
        'reunion': _clamp(e.reunion),
        'group': _clamp(e.group_present),
        'occasion': _clamp(e.occasion),
    }


def paperwork(e: EventFacts, terms: Mapping[str, float], bar: StandoutBar) -> bool:
    """Whether ``e`` is a single day at home (not away, not in a trip, one calendar day) whose photos are at
    least ``bar.utility_day_share`` utility photos: the day someone photographed papers, receipts or screens.
    Away from home or over a stay the odd ticket or map belongs to the outing."""
    return (
        terms['away'] == 0.0 and terms['span'] == 0.0 and e.utility_share >= bar.utility_day_share
    )


def event_runs(
    events: Sequence[EventFacts], found: Mapping[int, Standout], bar: StandoutBar
) -> list[tuple[int, ...]]:
    """The memories the events make: runs of events, each a tuple of keys in time order. Events (not trips)
    that reach ``run_member_share`` of the bar's threshold join into one run while they lie on the same or on
    consecutive calendar days; a small event between two of them (a few photos of the evening of a big day) is
    not a member and breaks nothing. A run longer than ``run_max_days`` calendar days is cut into even pieces
    (:func:`_pieces`). A run (or piece) is kept when one of its events is notable. With ``run_member_share``
    0 every notable event is a run of its own. A library with no GPS has no trips, so a stay of several days is
    found here."""
    member = bar.run_member_share * bar.threshold
    ordered = sorted((e for e in events if e.kind != TRIP), key=lambda e: (e.start_local, e.key))
    runs: list[list[EventFacts]] = []
    for e in ordered:
        if bar.run_member_share > 0 and found[e.key].score < member:
            continue
        if (
            bar.run_member_share > 0
            and runs
            and (e.start_local.date() - max(x.end_local.date() for x in runs[-1])).days <= 1
        ):
            runs[-1].append(e)
        else:
            runs.append([e])
    pieces = [piece for run in runs for piece in _pieces(run, bar.run_max_days)]
    return [tuple(e.key for e in p) for p in pieces if any(found[e.key].notable for e in p)]


def _pieces(run: list[EventFacts], max_days: int) -> list[list[EventFacts]]:
    """``run`` cut into the fewest even pieces of at most ``max_days`` calendar days (from its first start to its
    last end), each event in the piece of the day it starts, so the events of one day stay together and no two
    pieces share a day (``max_days`` 0: the run whole). Eight days at three a day are three, three and two."""
    first = run[0].start_local.date()
    days = (max(e.end_local.date() for e in run) - first).days + 1
    if max_days <= 0 or days <= max_days:
        return [run]
    n = -(-days // max_days)
    pieces: list[list[EventFacts]] = [[] for _ in range(n)]
    for e in run:
        pieces[(e.start_local.date() - first).days * n // days].append(e)
    return [p for p in pieces if p]


def cap_per_month(
    runs: Sequence[tuple[int, ...]],
    start_of: Mapping[int, dt.datetime],
    score_of: Mapping[int, float],
    cap: int,
) -> list[tuple[int, ...]]:
    """``runs`` with at most ``cap`` of each calendar month (the month of the run's first event), the
    highest-scoring first (the best score of a run's events, then the lower key); the order of ``runs`` is
    kept. A ``cap`` of 0 keeps every run."""
    if cap <= 0:
        return list(runs)
    best = sorted(runs, key=lambda r: (-max(score_of[k] for k in r), r[0]))
    taken: Counter[tuple[int, int]] = Counter()
    keep: set[tuple[int, ...]] = set()
    for run in best:
        month = (start_of[run[0]].year, start_of[run[0]].month)
        if taken[month] < cap:
            taken[month] += 1
            keep.add(run)
    return [r for r in runs if r in keep]


def listed_keys(
    events: Sequence[EventFacts], found: Mapping[int, Standout], min_photos: int
) -> list[int]:
    """The keys, in order, of the notable events and trips with at least ``min_photos`` photos: the Events
    list. One term can carry a tiny event over the bar (an event inside a trip scores ``away`` alone, a full
    1.0, whatever its size), and a person does not want an outing of one photo listed. ``min_photos`` is
    ``minimums.event_moments``: an event memory needs that many distinct moments, which are never more than
    its photos, so the list shows no event the memories could not make one of."""
    return sorted(e.key for e in events if found[e.key].notable and e.photo_count >= min_photos)


def standouts(events: Sequence[EventFacts], bar: StandoutBar) -> dict[int, Standout]:
    """The standout of every event of ``events`` (the library's events and trips together: the usual day
    and the rare places are read from them)."""
    usual = usual_day(events)
    places = place_counts(events)
    out: dict[int, Standout] = {}
    for e in events:
        terms = _terms(e, bar, usual, places)
        score = sum(getattr(bar, f'weight_{name}') * terms[name] for name in TERMS)
        out[e.key] = Standout(terms, score, score >= bar.threshold and not paperwork(e, terms, bar))
    return out
