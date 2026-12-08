"""The pure plan of chapter 8's test library (lane EK8): what is held back, who is named, what repeats.

Everything here is a function of the manifest of chapter 5's kit (``library_eval_memories.prepare``), its
``calendar.ics`` and a seed; nothing touches a file or the API, so the plan is the same for the same seed and the
expected sets of every row are worked out from it, never from the product.

A *photo* of the plan is a dict with ``file`` (a path under ``--work``), ``series`` (``-1`` for none), ``kind``
(``face``, ``fill``, ``utility`` or ``edge``), ``identity``, ``excluded``, ``taken`` (``YYYY:MM:DD HH:MM:SS``),
``group`` (``base``, ``late``, ``edge`` or ``tradition``) and, for a photo copied from the fill set, ``fill``.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

from icalendar import Calendar, Event

from scripts.bench import library_eval_memories as lm


HOLD_BACK_EVERY = 10  # every tenth photo of a series arrives late, at least one
ALL_LATE_SERIES = 3  # series with no photo at all before the late ingest
NAMED_IN = 20  # entries titled with an identity that is in the series
NAMED_OUT = 5  # entries titled with an identity that is not
PRIVATE = 10
PRIVATE_NAMED = 4  # of the private entries, titled with a person
EDGE_SERIES = 12  # series with a photo just before and one just after the entry
EDGE_LEAD_MINUTES = 90  # before the entry's start: inside the album's lead hours, outside the entry
EDGE_TAIL_MINUTES = 150  # after the entry's end
BY_HAND = 5
MIN_SERIES_ELIGIBLE = 8  # an album needs this many photos in its window to be suggested
TRADITION_YEARS = (2020, 2021, 2022, 2023, 2024)
TRADITION_PHOTOS = 10  # per occurrence
TRADITIONS = (
    ('Lantern night', 'timed'),
    ('Harvest supper', 'timed'),
    ('Lake reunion', 'allday3'),
    ('Hill weekend', 'allday3'),
    (
        'Pancake morning',
        'oneday',
    ),  # a one-day yearly all-day entry: a birthday waiting for its person
)
ALL_DAY_SPAN = {'allday3': 3, 'oneday': 1}
SERIES_UID = '@library-eval-memories'
FIRST_NAMES = (
    'Aldric', 'Brisa', 'Corvin', 'Delphi', 'Esmer', 'Fenwick',
    'Galen', 'Hestia', 'Ilmar', 'Junia', 'Kestrel', 'Lisbet',
)  # fmt: skip
LAST_NAMES = (
    'Ashdown', 'Bramley', 'Cobbold', 'Dunmore', 'Eastry', 'Fairlie',
    'Garrow', 'Hollin', 'Ivesly', 'Jarrow', 'Kelham', 'Larkin',
)  # fmt: skip
TAKEN_FORMAT = '%Y:%m:%d %H:%M:%S'


def eligible(photo: dict[str, Any]) -> bool:
    """A photo a created output may hold: not an excluded identity's, not a utility photo."""
    return not photo['excluded'] and photo['kind'] != 'utility'


def label_of(identity: str, identities: list[str]) -> str:
    """The name the kit gives an identity: invented, two words, the same for the same list."""
    i = identities.index(identity)
    suffix = i // (len(FIRST_NAMES) * len(LAST_NAMES))
    last = LAST_NAMES[(i // len(FIRST_NAMES)) % len(LAST_NAMES)]
    return f'{FIRST_NAMES[i % len(FIRST_NAMES)]} {last}{suffix or ""}'


def parse_taken(taken: str) -> datetime:
    return datetime.strptime(taken, TAKEN_FORMAT).replace(tzinfo=UTC)


def windows_of(ics_text: str) -> dict[int, tuple[datetime, datetime]]:
    """Entry window ``(start, end)`` of every series of chapter 5's ``calendar.ics``, by series index."""
    out: dict[int, tuple[datetime, datetime]] = {}
    for entry in Calendar.from_ical(ics_text).walk('VEVENT'):
        uid = str(entry['UID'])
        if uid.startswith('series-') and uid.endswith(SERIES_UID):
            start, end = entry.decoded('DTSTART'), entry.decoded('DTEND')
            out[int(uid.removeprefix('series-').removesuffix(SERIES_UID))] = (
                start.replace(tzinfo=UTC),
                end.replace(tzinfo=UTC),
            )
    return out


def series_index(day: date, first: date | None = None) -> int | None:
    """The series whose entry starts on ``day`` (series start ``SERIES_SPACING_DAYS`` apart), or ``None``."""
    offset = (day - (first or lm.FIRST_SERIES.date())).days
    k, rest = divmod(offset, lm.SERIES_SPACING_DAYS)
    return k if rest == 0 and k >= 0 else None


def times_of(photos: list[dict[str, Any]]) -> dict[str, str]:
    """The capture time ``prepare`` wrote for each file, by its place in its series (manifest order)."""
    slots: Counter[int] = Counter()
    out: dict[str, str] = {}
    for p in photos:
        out[p['file']] = lm.taken(p['series'], slots[p['series']])
        slots[p['series']] += 1
    return out


def in_window(
    taken: str, window: tuple[datetime, datetime], lead_hours: int, tail_hours: int
) -> bool:
    """Whether a capture time is inside an entry's window widened by the lead and tail hours (both ends in)."""
    start, end = window
    when = parse_taken(taken)
    return start - timedelta(hours=lead_hours) <= when <= end + timedelta(hours=tail_hours)


def expected_files(
    photos: list[dict[str, Any]],
    series: int,
    window: tuple[datetime, datetime],
    hours: tuple[int, int],
    *,
    late: bool,
) -> set[str]:
    """Files an album of ``series`` must hold: eligible photos of that series inside the window.

    ``hours`` is ``(lead, tail)``: the album's, or ``(0, 0)`` for the entry's own window. ``late`` picks the
    held-back photos or the others.
    """
    return {
        p['file']
        for p in photos
        if p['series'] == series
        and (p['group'] == 'late') == late
        and eligible(p)
        and in_window(p['taken'], window, *hours)
    }


def _take(rng: random.Random, pool: list[int], n: int, used: set[int]) -> list[int]:
    free = sorted(k for k in pool if k not in used)
    if len(free) < n:
        msg = f'the library has {len(free)} series left for a role that needs {n}'
        raise lm.SampleTooSmallError(msg)
    chosen = sorted(rng.sample(free, n))
    used.update(chosen)
    return chosen


def _main_identity(rows: list[dict[str, Any]]) -> str:
    counts: Counter[str] = Counter(
        p['identity'] for p in rows if p['identity'] and not p['excluded']
    )
    return min(counts, key=lambda i: (-counts[i], i))


def _roles(by_series: dict[int, list[dict[str, Any]]], rng: random.Random) -> dict[str, Any]:
    ids = sorted(by_series)
    big = [
        k
        for k in ids
        if len(by_series[k]) >= lm.EVENT_PHOTOS
        and sum(eligible(p) for p in by_series[k]) >= MIN_SERIES_ELIGIBLE
    ]
    named_pool = [k for k in ids if any(p['identity'] and not p['excluded'] for p in by_series[k])]
    used: set[int] = set()
    all_late = _take(rng, big, ALL_LATE_SERIES, used)
    named_in = _take(rng, named_pool, NAMED_IN, used)
    named_out = _take(rng, ids, NAMED_OUT, used)
    private = sorted(rng.sample(named_in, PRIVATE_NAMED))
    private += _take(rng, ids, PRIVATE - PRIVATE_NAMED, used)
    edge = _take(rng, [k for k in big if k not in private], EDGE_SERIES, set(all_late))
    return {
        'all_late': all_late,
        'named_in': named_in,
        'named_out': named_out,
        'private': sorted(private),
        'edge': edge,
    }


def _held_back(
    by_series: dict[int, list[dict[str, Any]]], roles: dict[str, Any], by_hand: set[str], seed: int
) -> set[str]:
    late: set[str] = set()
    for k, rows in sorted(by_series.items()):
        files = [p['file'] for p in rows if p['file'] not in by_hand]
        if k in roles['all_late']:
            late.update(files)
            continue
        rng = random.Random(f'{seed}:late:{k}')
        rng.shuffle(files)
        chosen = files[: max(1, len(rows) // HOLD_BACK_EVERY)]
        good = {p['file'] for p in rows if eligible(p)}
        if not good.intersection(chosen):
            chosen[-1] = next(f for f in files if f in good)
        late.update(chosen)
    return late


def _tradition_photos(
    spec: str, month: int, day: int, years: tuple[int, ...]
) -> list[dict[str, Any]]:
    out = []
    for year in years:
        for i in range(TRADITION_PHOTOS):
            if spec == 'timed':
                when = datetime(year, month, day, 18, 10, tzinfo=UTC) + timedelta(minutes=8 * i)
            else:
                span = ALL_DAY_SPAN[spec]
                when = datetime(year, month, day, 10, 0, tzinfo=UTC) + timedelta(
                    days=i % span, minutes=7 * (i // span)
                )
            out.append({'year': year, 'taken': when.strftime(TAKEN_FORMAT)})
    return out


def plan_life(
    photos: list[dict[str, Any]],
    windows: dict[int, tuple[datetime, datetime]],
    spare: list[str],
    seed: int,
) -> dict[str, Any]:
    """The whole plan: roles of the series, held-back files, names, traditions, edge photos.

    ``photos`` is the manifest of chapter 5's kit, ``windows`` its entries, ``spare`` the fill photos the
    kit did not use. ``SampleTooSmallError`` when the library cannot give a role its series or the fill runs out.
    """
    by_series: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in photos:
        by_series[p['series']].append(p)
    rng = random.Random(seed + 8)
    roles = _roles(by_series, rng)
    identities = sorted({p['identity'] for p in photos if p['identity'] and not p['excluded']})
    in_a_series = {k: {p['identity'] for p in rows} for k, rows in by_series.items()}
    named = {k: _main_identity(by_series[k]) for k in roles['named_in']}
    for k in roles['named_out']:
        named[k] = rng.choice([i for i in identities if i not in in_a_series[k]])
    utility = sorted(
        p['file'] for p in photos if p['kind'] == 'utility' and p['series'] not in roles['all_late']
    )
    by_hand = sorted(rng.sample(utility, BY_HAND))
    late = _held_back(by_series, roles, set(by_hand), seed)
    fill = iter(spare)
    edge_photos: list[dict[str, Any]] = []
    traditions: list[dict[str, Any]] = []
    for k in roles['edge']:
        start, end = windows[k]
        for side, when in (
            ('lead', start - timedelta(minutes=EDGE_LEAD_MINUTES)),
            ('tail', end + timedelta(minutes=EDGE_TAIL_MINUTES)),
        ):
            edge_photos.append({'series': k, 'side': side, 'taken': when.strftime(TAKEN_FORMAT)})
    for j, (summary, spec) in enumerate(TRADITIONS):
        month, day = 3 + 2 * j, 5 + rng.randint(0, 17)
        traditions.append(
            {
                'uid': f'tradition-{j}{SERIES_UID}',
                'summary': summary,
                'spec': spec,
                'month': month,
                'day': day,
                'photos': _tradition_photos(spec, month, day, TRADITION_YEARS),
            }
        )
    wanted: list[dict[str, Any]] = [*edge_photos, *(p for t in traditions for p in t['photos'])]
    for item in wanted:
        path = next(fill, None)
        if path is None:
            msg = f'the fill set has {len(spare)} unused photos; the plan needs more'
            raise lm.SampleTooSmallError(msg)
        item['fill'] = path
    return {
        'seed': seed,
        **roles,
        'named': {str(k): v for k, v in named.items()},
        'labels': {i: label_of(i, identities) for i in sorted(set(named.values()))},
        'by_hand': by_hand,
        'late': sorted(late),
        'edge_photos': edge_photos,
        'traditions': traditions,
    }


def summary_of(plan: dict[str, Any], series: int, base: str) -> str:
    """The entry's title: ``Visit <name>`` for the series that name a person, else the kit's own."""
    who = plan['named'].get(str(series))
    return f'Visit {plan["labels"][who]}' if who else base


def rewrite_ics(base_text: str, plan: dict[str, Any]) -> str:
    """Chapter 5's ``calendar.ics`` with titles and privacy of the plan, plus the repeating entries.

    Each series keeps its one entry (one UID); only ``SUMMARY`` and ``CLASS`` change, so no series gets a
    second entry and no twin album or memory can come from the calendar.
    """
    calendar = Calendar.from_ical(base_text)
    for entry in calendar.walk('VEVENT'):
        uid = str(entry['UID'])
        k = int(uid.removeprefix('series-').removesuffix(SERIES_UID))
        entry['SUMMARY'] = summary_of(plan, k, str(entry['SUMMARY']))
        if k in plan['private']:
            entry.add('class', 'PRIVATE')
    for t in plan['traditions']:
        calendar.add_component(_repeating(t))
    return str(calendar.to_ical().decode())


def _repeating(t: dict[str, Any]) -> Event:
    first = TRADITION_YEARS[0]
    event = Event()
    event.add('uid', t['uid'])
    event.add('summary', t['summary'])
    if t['spec'] == 'timed':
        # floating times, as chapter 5's entries (the calendar's own zone)
        day = datetime(first, t['month'], t['day'], tzinfo=UTC)
        event.add('dtstart', (day + timedelta(hours=18)).replace(tzinfo=None))
        event.add('dtend', (day + timedelta(hours=21)).replace(tzinfo=None))
    else:
        start = date(first, t['month'], t['day'])
        event.add('dtstart', start)
        event.add('dtend', start + timedelta(days=ALL_DAY_SPAN[t['spec']]))
    event.add('rrule', {'freq': 'yearly'})
    return event
