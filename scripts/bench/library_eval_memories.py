#!/usr/bin/env python3
"""Memories evaluation of the photo library (phase P2c, lane L-C5): excluded people and utility photos.

Steps (spec: ``30_p2c_create.md`` sections 11 and 12, gate rows of chapter 5):

    # 1. write the test library: copies of public photos with capture times, into --work
    python -I scripts/bench/library_eval_memories.py --prepare --work <dir> \
        --commons <commons_faces dir> [--faces <commons_faces.npz>] --utility <utility_photos dir> \
        --fill <coco val2017 images> --fill-annotations <instances_val2017.json> \
        [--series 45] [--seed 0]

    # 2. run: exclude people, build events and memories, find the placed suspects (ingests the copies first
    #    when the manifest has no image ids). Without verified truth both leak rows print "not measured" and
    #    the exit code is EXIT_PRECONDITION (8). Use a fresh --project slug for every attempt.
    python -I scripts/bench/library_eval_memories.py --project <slug> --work <dir> \
        --truth-jsonl <identity truth of the photos> \
        [--api http://localhost:4603] [--ingest-root <path of --work seen by the API>] \
        [--rating-sheet <csv>] [--ratings <csv>]

    # 3. contact sheets of the placed suspects (6 a page) and the template a checker fills
    python -I scripts/bench/library_eval_memories.py --suspects --work <dir> \
        --faces <commons_faces.npz> --out <sheets dir>

    # 4. check the filled template and write the truth file
    python -I scripts/bench/library_eval_memories.py --validate-suspects --work <dir> \
        --filled <sheets dir>/template.jsonl --out <dir>/placed_truth.jsonl

    # 5. score: read the memories again (no grouping, profile or builds) and count the verified leaks
    python -I scripts/bench/library_eval_memories.py --project <slug> --work <dir> --score-only \
        --placed-truth <dir>/placed_truth.jsonl [--api ...]

Verified truth (``memories_placed_truth.py``): a placed photo is only a suspect from the manifest labels (the main
box of an excluded identity, a covering rule or an excluded person's face; an Open Images utility label), and a
leak counts only when a checker judged it one (``face`` for an excluded person; ``utility`` true for a utility
photo, by the rule in ``memories_placed_truth.UTILITY_RULE``). The judged counts (``present_no_face``, ``absent``,
utility false) are printed beside each row. A placed photo outside the manifest that the product itself flags
cannot be judged and counts as a leak.

The series are the photos of one ``commons_faces`` ``author`` (``labels.jsonl``), each written with capture times a
few minutes apart; series start ``SERIES_SPACING_DAYS`` (9) days apart, so the product's own event builder makes each
series one event and about 27 full months can reach the period minimum. ``--series`` (default 45) is the number of
event series: the authors with the most photos. Every series is filled up from ``--fill`` (face-free photos: the COCO
photos with no ``person`` annotation, each used once, so faces stay labelled) to ``EVENT_FILL_TO`` photos (an event
series, above the product's event minimum, ``CandidateMinimums``) or ``SMALL_FILL_TO``, so a month of three or four
series holds the product's month minimum of eligible photos with meanings on. Between the event series sit
``--series`` + 1 small series (8 face photos of the next authors) that keep the median event small, since the product
keeps an event only at ``EVENT_MEDIAN_FACTOR`` times the median. With the public sets that is 91 series, about
4,600 photos and about 2,500 fill photos. The first series start in the month before the others, so the library's
first month (a part month, never a period memory) holds as few photos as possible.
The public utility photos (``utility_photos``: screenshots, receipts, documents, whiteboards)
get capture times inside the series windows, so a utility photo is always a candidate for a memory. Half
of the identities with enough photos that can become a person (``identity_eligibility`` of the stored
face extraction ``--faces``, default ``<commons>/commons_faces.npz``; the manifest counts the dropped per
reason) are excluded through ``POST {L}/exclusions`` (a ``person`` rule at
``block``). Public photos have no calendars: ``--prepare`` also writes ``calendar.ics``, one entry per
series, for the calendar sync of the gate walk. Only counts and rates are printed, never a file name or
an id.

How many memories there can be: the product makes every memory the library can make in one build (the catalogue,
at most ``builder.MAX_NEW_PER_BUILD`` new ones of a kind a build, no twin of an earlier kind of
``memory_catalogue.CATALOGUE_ORDER``); period memories (full months and years) keep their cap of waiting ones.
``--prepare`` works the number out from the planned capture times alone (``predicted_memories``: periods from the
product's own ``periods.full_periods``, events capped here at ``PROFILE_MAX_NEW_PER_DAY``, so the prediction is a
lower bound, other non-period kinds not predicted), prints it with meanings on and off, and refuses
(exit ``EXIT_BELOW_FRAMING_SAMPLE`` = 9, nothing written) a library that makes fewer than ``MIN_FRAMING_MEMORIES``
(the framing tool's registered sample). The run then builds memories until a build adds nothing new (``build``, at most
``MAX_BUILDS``), so the sample is reachable.

``--prepare`` also works out how many photos the period memories can place with meanings on and off
(``profile_numbers``), prints both, and refuses (exit 3, nothing written) when the meanings-on number is below
``MIN_MEMORY_PHOTOS``: such a library could never reach the registered sample.

Before the exclusions the run starts a full people-grouping run and waits for it (the product groups one
photo at a time ingests only later). An excluded identity that still has no person cannot be excluded by
anyone, so it is left out of the exclusions and listed with its vote counts (``identities_not_grouped``);
fewer than ``MIN_EXCLUDED_SCORED`` identities with a person refuses the run with exit 8
(``EXIT_PRECONDITION``) and a sentence naming both counts, never a score. The leak bar covers every photo of
every scored identity, the photos whose faces the grouping never assigned included: the exclusion sweep
has to catch those. The rules are made as
the exclusion evaluation makes them (``exclude_identities``): every person the identity's own face of the truth
file (``--truth-jsonl``) is linked to at least ``MIN_PERSON_FACES`` times gets a rule, so a person split in two is
ruled twice and a bystander at the photo's centre never decides; the result reports per identity how its faces
split (``identity_persons``). The main box of a photo is the face of its identity's verified reference
(``identity_references.py``: a curated file, never a guess): ``--prepare`` needs ``--references``, an identity
with no verified reference is refused by name (``identities_refused``, not excluded, not scored), and a manifest
without the main face boxes or made without the references (``identity_references_review.py apply`` stamps an
older one) is refused: re-run ``--prepare``.

Then it saves the library's memories profile (``PUT {L}/memories_profiles/default``) with the most the model
allows new memories per day and period memories, and the least ``selection.photos`` that lets the period
memories place ``MIN_MEMORY_PHOTOS`` photos, worked out from the manifest's capture months (``profile_numbers``);
the line it prints says what they can place. The registered minimum is never lowered.

Registered before any score (bars are never moved). A leak is a photo of a memory that shows a face of an excluded
person (a seeded excluded identity, a face assigned to an excluded person, a covering exclusion rule: a suspect the
checker judged ``face``), or is itself a utility photo (a suspect judged ``utility``). Both leak bars accept a handful (owner ruling, see ``LEAK_POINT_MAX``): a point estimate of at most 0.5 % and a
one-sided 95 % Clopper-Pearson upper bound (``_eval_stats``) of at most 1.0 %, on at least
``MIN_MEMORY_PHOTOS`` photos placed in memories. The utility row is measured only when
``GET {L}/meanings/status`` says ``on`` and the library holds at least ``MIN_UTILITY_PHOTOS`` of them;
otherwise it prints "not measured (<reason>)" and does not fail. A sample below its minimum exits 3; a
missed bar exits 1.

The owner's rating (rubric of ``30_p2c_create.md`` section 12.1: selection, story, titles, polish, 1 to 5):
``--rating-sheet`` writes a sheet of memories to rate; ``--ratings`` counts the filled sheet against
``RATING_MEAN_MIN`` on at least ``RATING_MIN_MEMORIES`` memories, ``RATING_MIN_PERIOD`` of them of kind
``period``, ``RATING_MIN_REDISCOVER`` of kind ``rediscover``, ``RATING_MIN_CALENDAR`` of kind ``calendar`` or
``tradition``, none below ``RATING_SELECTION_FLOOR`` on "selection". The sheet carries each memory's served
``title_source``, ``stage``, ``surfaced_reason`` and ``n_added``; ``--compare`` prints an earlier sheet's mean beside it; a title from outside ``TITLE_SOURCES_ALLOWED`` fails the count (exit 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    exclusion_truth as et,
    exclusion_truth_sheets as sheets,
    identity_references as refs,
    memories_placed_truth as pt,
)
from scripts.bench._eval_api import (
    EXIT_PRECONDITION,
    EXIT_TOO_FEW,
    Api,
    Bar,
    HttpApi,
    exit_code,
    group_people,
    ingest,
    paged,
    refuse,
    report_ingest_failures,
    run_job,
    write_exif_time,
)
from scripts.bench._eval_stats import wilson
from scripts.bench.library_eval_exclusion import (
    attach_truth,
    exclude_identities,
    identity_eligibility,
    photo_records,
    require_main_boxes,
)
from scripts.bench.library_eval_framing import MIN_MEMORIES as MIN_FRAMING_MEMORIES
from scripts.lib import api_auth
from src.schemas.curation.memories_profile import CandidateMinimums, MemoriesProfileBody
from src.services.library.memories import periods


MIN_MEMORY_PHOTOS = 500  # photos placed in memories, over all memories
# The profile asks for this share more than the minimum, so a build that drops a few photos still places it.
PLACEMENT_HEADROOM = 1.2
# Owner ruling, 27 Nov 2026: "the memories could have leaked faces or items in them and that is what the human
# is supposed to [curate], but we can accept a handful of bad photos, not a large amount." So a leak row passes
# at a point estimate of at most 0.5 % of the placed photos and a one-sided 95 % upper bound of at most 1.0 %.
LEAK_POINT_MAX = 0.005
LEAK_BOUND_MAX = 0.01
LEAK_EXCLUDED = Bar(
    'excluded_identity_photos_in_memories',
    LEAK_POINT_MAX,
    LEAK_BOUND_MAX,
    'upper',
    MIN_MEMORY_PHOTOS,
)
LEAK_UTILITY = Bar(
    'utility_photos_in_memories', LEAK_POINT_MAX, LEAK_BOUND_MAX, 'upper', MIN_MEMORY_PHOTOS
)
MIN_UTILITY_PHOTOS = 100
RATING_MEAN_MIN = 4.0
RATING_SELECTION_FLOOR = 3
RATING_MIN_MEMORIES = 30
RATING_MIN_PERIOD = 2
RATING_MIN_REDISCOVER = 3
RATING_MIN_CALENDAR = 2  # of kind ``calendar`` or ``tradition``
RATING_CALENDAR_KINDS = frozenset({'calendar', 'tradition'})
CRITERIA = ('selection', 'story', 'titles', 'polish')
# Where a title may come from (the ``title_source`` of ``GET {L}/memories/{id}``): a person's edit, a calendar
# entry, a holiday, a birthday or the template table. ``vlm`` (the opt-in hosted title) is not allowed.
TITLE_SOURCES_ALLOWED = frozenset({'user', 'calendar', 'holiday', 'birthday', 'template'})

MIN_SERIES_PHOTOS = 8  # an author needs this many photos to make a series
MAX_SERIES_PHOTOS = 30
# What the product asks of an event (``CandidateMinimums`` defaults, read, never copied): ``event_photos``
# photos in all, ``event`` eligible ones, and ``event_median_factor`` times the library's median event.
_MINIMUMS = CandidateMinimums()
EVENT_PHOTOS = _MINIMUMS.event_photos
EVENT_ELIGIBLE = _MINIMUMS.event
EVENT_MEDIAN_FACTOR = _MINIMUMS.event_median_factor
# Every series is filled with face-free photos to this many, so a month of three or four series holds the
# product's month minimum of eligible photos even with meanings on (the utility photos and the excluded
# identities' photos do not count). The small series stay far below an event (``EVENT_MEDIAN_FACTOR`` times
# the median, and the small ones are the median); the event series stay above it, with ``EVENT_ELIGIBLE``
# eligible photos left even when every face photo is excluded.
EVENT_FILL_TO = 64
SMALL_FILL_TO = 28
# Photos of one identity in the library before it can be excluded. 5 keeps the pool at 50 identities on the
# public set; the product's grouping left 14 of them without a person (27 Nov), so 36 were scored, above
# MIN_EXCLUDED_SCORED. A floor of 10 would keep only 37 identities, too close to that minimum.
MIN_PHOTOS_PER_EXCLUDED = 5
# Excluded identities that must have a person for the leak row to be scored. An identity with no person
# after a full grouping run is not excluded (nobody could exclude it) and is listed, not scored; grouping
# quality is measured by the people rows. At 30 scored identities with no leak, the 95 % Wilson upper
# bound of the share of identities that leak is 0.1135, still a meaningful bound; the set holds 37.
MIN_EXCLUDED_SCORED = 30
SERIES_GAP_MINUTES = 4  # minutes between the photos of one series
# Days between series. 9 spreads the 91 default series over about 27 months, so period memories (no per-day
# budget) can carry the framing sample of 40 memories with the product's own month minimum (80 eligible photos).
SERIES_SPACING_DAYS = 9
# Event series by default: 45 of 45 photos, with 46 small series of 8 face photos between them. The small ones
# keep the library's median event small, since an event must also be ``EVENT_MEDIAN_FACTOR`` times it.
DEFAULT_SERIES = (
    45  # about 2,500 photos; with meanings on, nine or more full months of 80 eligible photos
)
# Written as a zone-less EXIF time. Two series fall in February, the part month of the library, so March on
# is full; a shift of the zone cannot move a series across the first month's start.
FIRST_SERIES = datetime(2019, 2, 25, 10, 0, 0, tzinfo=UTC)
JOB_TIMEOUT_SECONDS = 3600.0
SOURCE = 'library_eval_memories'
LEVEL = 'block'
PROFILE_PATH = '/memories_profiles/default'
# the ceilings of the memories profile model (``src/schemas/curation/memories_profile.py``)
PROFILE_MAX_PHOTOS = 200  # selection.photos
PROFILE_MAX_NEW_PER_DAY = 20  # surfacing.max_new_per_day
PROFILE_MAX_PERIODS = 100  # period_max_suggested
PROFILE_MIN_PHOTOS = 24  # selection.photos default: never below it
_PROFILE = MemoriesProfileBody()
PERIOD_MIN_PHOTOS_MONTH = (
    _PROFILE.period_min_photos_month
)  # a month needs this many eligible photos
PERIOD_MIN_PHOTOS_YEAR = _PROFILE.period_min_photos_year
# The product makes every memory in one build and a second build makes none new; the build step still repeats
# the build until one adds nothing, at most this many times.
MAX_BUILDS = PROFILE_MAX_NEW_PER_DAY + 2
EXIT_BELOW_FRAMING_SAMPLE = 9  # ``--prepare``: the predicted memories are below the framing sample


# ------------------------------------------------------------------ the test library


def read_labels(path: Path) -> list[dict[str, Any]]:
    """The rows of ``labels.jsonl`` of the Commons face set."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def series_by_author(
    rows: list[dict[str, Any]], count: int, seed: int
) -> list[list[dict[str, Any]]]:
    """Up to ``count`` series: the photos of one author, ``MIN_SERIES_PHOTOS`` to ``MAX_SERIES_PHOTOS`` each.

    The authors with the most photos come first (equal sizes in the order the seed shuffles them), so a
    library of ``count`` series is as large as the public set allows.
    """
    by_author: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get('author'):
            by_author.setdefault(row['author'], []).append(row)
    authors = sorted(a for a, rs in by_author.items() if len(rs) >= MIN_SERIES_PHOTOS)
    random.Random(seed).shuffle(authors)
    authors.sort(key=lambda a: -min(len(by_author[a]), MAX_SERIES_PHOTOS))
    out = []
    for author in authors[:count]:
        picks = sorted(by_author[author], key=lambda r: r['path'])
        random.Random(seed).shuffle(picks)
        out.append(picks[:MAX_SERIES_PHOTOS])
    return out


def event_series(
    rows: list[dict[str, Any]], count: int, seed: int
) -> tuple[list[list[dict[str, Any]]], list[bool]]:
    """``count`` event series and ``count + 1`` small ones, interleaved, and which of them are event series.

    The event series are the authors with the most photos (at most ``MAX_SERIES_PHOTOS`` each); the small
    series are the next authors, cut to ``MIN_SERIES_PHOTOS`` photos, so more than half of the events are
    small and the median event stays below what an event series needs. A library with too few authors gets
    fewer series (``predicted_events`` then refuses it).
    """
    authors = series_by_author(rows, 2 * count + 1, seed)
    big, small = authors[:count], [s[:MIN_SERIES_PHOTOS] for s in authors[count:]]
    out: list[list[dict[str, Any]]] = []
    is_event: list[bool] = []
    for i in range(max(len(big), len(small))):
        for pool, flag in ((big, True), (small, False)):
            if i < len(pool):
                out.append(pool[i])
                is_event.append(flag)
    return out, is_event


def fill_paths(images: Path, annotations: Path, seed: int) -> list[str]:
    """Face-free photos: the COCO images of ``images`` with no ``person`` annotation, in a seeded order."""
    data = json.loads(annotations.read_text())
    person = next(c['id'] for c in data['categories'] if c['name'] == 'person')
    with_person = {a['image_id'] for a in data['annotations'] if a['category_id'] == person}
    names = sorted(i['file_name'] for i in data['images'] if i['id'] not in with_person)
    names = [n for n in names if (images / n).is_file()]
    random.Random(seed).shuffle(names)
    return names


def excluded_identities(
    series: list[list[dict[str, Any]]], seed: int, eligibility: dict[str, str | None]
) -> tuple[set[str], dict[str, int]]:
    """Half of the identities with ``MIN_PHOTOS_PER_EXCLUDED`` photos or more, and the dropped per reason.

    An identity ``eligibility`` marks ineligible (or does not know) can never become a person, so it is
    dropped after the seeded cut: the cut of the others does not move, which is why the shuffle runs over
    every identity with enough photos and the drop comes after it. The dropped count is per reason.
    """
    counts: dict[str, int] = {}
    for s in series:
        for row in s:
            counts[row['identity']] = counts.get(row['identity'], 0) + 1
    candidates = sorted(i for i, n in counts.items() if n >= MIN_PHOTOS_PER_EXCLUDED)
    reasons = {i: eligibility.get(i, 'not_in_face_set') for i in candidates}
    dropped: dict[str, int] = {}
    for why in reasons.values():
        if why:
            dropped[why] = dropped.get(why, 0) + 1
    random.Random(seed + 1).shuffle(candidates)
    cut = candidates[: len(candidates) // 2]
    return {i for i in cut if not reasons[i]}, dropped


def utility_paths(root: Path) -> list[str]:
    """Distinct image paths of ``utility_photos/labels.csv`` (a photo with two classes is listed once)."""
    with (root / 'labels.csv').open(newline='') as handle:
        return sorted({row['path'] for row in csv.DictReader(handle)})


def taken(series_index: int, slot: int) -> str:
    when = FIRST_SERIES + timedelta(
        days=series_index * SERIES_SPACING_DAYS, minutes=slot * SERIES_GAP_MINUTES
    )
    return when.strftime('%Y:%m:%d %H:%M:%S')


def calendar_ics(series_count: int) -> str:
    """One calendar entry per series, as an ICS file for the calendar sync of the gate walk."""
    lines = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//library_eval_memories//EN']
    for k in range(series_count):
        start = FIRST_SERIES + timedelta(days=k * SERIES_SPACING_DAYS)
        end = start + timedelta(hours=MAX_SERIES_PHOTOS * SERIES_GAP_MINUTES // 60 + 2)
        lines += [
            'BEGIN:VEVENT',
            f'UID:series-{k:03d}@library-eval-memories',
            f'DTSTART:{start:%Y%m%dT%H%M%S}',
            f'DTEND:{end:%Y%m%dT%H%M%S}',
            f'SUMMARY:Series {k:03d}',
            'END:VEVENT',
        ]
    lines.append('END:VCALENDAR')
    return '\r\n'.join(lines) + '\r\n'


def plan_library(
    commons_rows: list[dict[str, Any]],
    utility: list[str],
    fill: list[str],
    count: int,
    seed: int,
    eligibility: dict[str, str | None],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The photos of the test library in manifest order, and the dropped identities per reason.

    Each entry has the ``source`` (``commons``, ``utility`` or ``fill``) and ``path`` to copy and the manifest
    fields ``series``, ``kind``, ``identity`` and ``excluded``; the capture time of an entry is
    ``taken(series, slot)`` with the slot its place in its series. Every series is filled from ``fill`` to
    ``EVENT_FILL_TO`` (an event series, ``event_series``) or ``SMALL_FILL_TO`` photos, each fill photo used once;
    ``SampleTooSmallError`` when ``fill`` runs out.
    """
    series, is_event = event_series(commons_rows, count, seed)
    spare = iter(fill)
    excluded, dropped = excluded_identities(series, seed, eligibility)
    plan: list[dict[str, Any]] = []
    for k, rows in enumerate(series):
        plan.extend(
            {
                'source': 'commons',
                'path': row['path'],
                'series': k,
                'kind': 'face',
                'identity': row['identity'],
                'excluded': row['identity'] in excluded,
            }
            for row in rows
        )
        for _ in range((EVENT_FILL_TO if is_event[k] else SMALL_FILL_TO) - len(rows)):
            path = next(spare, None)
            if path is None:
                raise SampleTooSmallError(
                    f'the fill set of {len(fill)} face-free photos cannot fill {count} event series '
                    f'to {EVENT_FILL_TO} and {SMALL_FILL_TO} photos'
                )
            plan.append(
                {
                    'source': 'fill',
                    'path': path,
                    'series': k,
                    'kind': 'fill',
                    'identity': None,
                    'excluded': False,
                }
            )
        plan.extend(
            {
                'source': 'utility',
                'path': path,
                'series': k,
                'kind': 'utility',
                'identity': None,
                'excluded': False,
            }
            for path in utility[k :: len(series)]
        )
    return plan, dropped


class SampleTooSmallError(Exception):
    """The planned library cannot place ``MIN_MEMORY_PHOTOS`` photos in period memories with meanings on."""


class BelowFramingSampleError(Exception):
    """The planned library makes fewer memories than the framing tool's sample, under the surfacing rule."""


def predictions(photos: list[dict[str, Any]]) -> dict[str, int]:
    """Photos the period memories can place with the profile of ``profile_numbers``, meanings on and off."""
    return {
        'meanings_on': profile_numbers(photos, True)[1],
        'meanings_off': profile_numbers(photos, False)[1],
    }


def event_candidates(photos: list[dict[str, Any]], meanings_on: bool) -> int:
    """Series the product's event candidates (``events`` of the memories build) keep, from the manifest alone.

    A series is one event; it is kept with ``EVENT_PHOTOS`` photos, ``EVENT_ELIGIBLE`` eligible ones and
    ``EVENT_MEDIAN_FACTOR`` times the median event.
    """
    total: Counter[int] = Counter()
    eligible: Counter[int] = Counter()
    for p in photos:
        total[p['series']] += 1
        if not p['excluded'] and (not meanings_on or p['kind'] != 'utility'):
            eligible[p['series']] += 1
    floor = max(EVENT_PHOTOS, EVENT_MEDIAN_FACTOR * statistics.median(total.values()))
    return sum(n >= floor and eligible[k] >= EVENT_ELIGIBLE for k, n in total.items())


def predicted_events(photos: list[dict[str, Any]], meanings_on: bool) -> int:
    """Event memories the builds of one day make, at most ``PROFILE_MAX_NEW_PER_DAY``.

    The product makes every event candidate that is not a twin of an earlier kind; this prediction keeps
    ``PROFILE_MAX_NEW_PER_DAY`` as its ceiling, so it is a lower bound of what one build makes. Other
    non-period kinds (themes, holidays) are not predicted."""
    return min(event_candidates(photos, meanings_on), PROFILE_MAX_NEW_PER_DAY)


def predicted_periods(
    photos: list[dict[str, Any]],
    meanings_on: bool,
    today: date | None = None,
) -> int:
    """Period memories (full months and years, ``periods.full_periods`` of the product) up to the profile's cap."""
    counts = {
        (int(month[:4]), int(month[5:])): n
        for month, n in capture_months(photos, meanings_on).items()
    }
    found = periods.full_periods(
        counts,
        FIRST_SERIES.date(),
        today or datetime.now(UTC).date(),
        min_month=PERIOD_MIN_PHOTOS_MONTH,
        min_year=PERIOD_MIN_PHOTOS_YEAR,
    )
    return min(len(found), PROFILE_MAX_PERIODS)


def predicted_memories(
    photos: list[dict[str, Any]],
    meanings_on: bool,
    today: date | None = None,
) -> dict[str, int]:
    """The memories one day's repeated builds make, by kind, and their total."""
    period = predicted_periods(photos, meanings_on, today)
    event = predicted_events(photos, meanings_on)
    return {'period': period, 'event': event, 'total': period + event}


def prediction_line(photos: list[dict[str, Any]], today: date | None = None) -> str:
    memories = {on: predicted_memories(photos, on, today) for on in (True, False)}
    return (
        f'predicted placement in period memories: {json.dumps(predictions(photos))}; '
        f'predicted memories under the surfacing rule (one new per kind per build, at most '
        f'{PROFILE_MAX_NEW_PER_DAY} new non-period per day): '
        f'{json.dumps({"meanings_on": memories[True], "meanings_off": memories[False]})}'
    )


def prepare(
    commons: Path,
    utility: Path,
    fill_root: Path,
    fill: list[str],
    work: Path,
    count: int,
    seed: int,
    eligibility: dict[str, str | None],
    main_boxes: dict[str, list[float] | None],
    writer: Any = write_exif_time,
) -> dict[str, Any]:
    """Copy the series, the fill and the utility photos into ``work`` with capture times; write ``manifest.json``.

    Every photo records its ``main_box`` (``main_boxes`` by the commons path: the identity's main face box
    normalized to the photo; ``None`` for a photo with no face and for the fill and utility photos) and, for a
    commons photo, its ``path`` there (the stored extraction's ``file``, for the faces the suspect sheets draw).

    Raises before anything is written when the plan cannot reach the registered samples
    (``MIN_MEMORY_PHOTOS`` in period memories; ``BelowFramingSampleError``: ``MIN_FRAMING_MEMORIES`` memories in all,
    meanings on and off).
    """
    plan, dropped = plan_library(
        read_labels(commons / 'labels.jsonl'),
        utility_paths(utility),
        fill,
        count,
        seed,
        eligibility,
    )
    reach = predictions(plan)
    if reach['meanings_on'] < MIN_MEMORY_PHOTOS:
        raise SampleTooSmallError(
            f'{len(plan)} planned photos place at most {reach["meanings_on"]} photos in period memories with '
            f'meanings on; the registered sample needs {MIN_MEMORY_PHOTOS}'
        )
    for on in (True, False):
        total = predicted_memories(plan, on)['total']
        if total < MIN_FRAMING_MEMORIES:
            raise BelowFramingSampleError(
                f'{len(plan)} planned photos make {total} memories with meanings '
                f'{"on" if on else "off"} under the surfacing rule; the '
                f'framing sample needs {MIN_FRAMING_MEMORIES}'
            )
    work.mkdir(parents=True, exist_ok=True)
    roots = {'commons': commons, 'utility': utility, 'fill': fill_root}
    slots: Counter[int] = Counter()
    photos: list[dict[str, Any]] = []
    for entry in plan:
        source = roots[entry['source']] / entry['path']
        name = f'{len(photos):06d}{source.suffix}'
        shutil.copyfile(source, work / name)
        writer(work / name, taken(entry['series'], slots[entry['series']]))
        slots[entry['series']] += 1
        photos.append(
            {
                'file': name,
                **{k: entry[k] for k in ('series', 'kind', 'identity', 'excluded')},
                'main_box': main_boxes.get(entry['path']) if entry['kind'] == 'face' else None,
                'path': entry['path'] if entry['source'] == 'commons' else None,
            }
        )
    manifest: dict[str, Any] = {
        'seed': seed,
        'series': len({p['series'] for p in photos}),
        'event_series': count,
        'identities_dropped': dropped,
        'photos': photos,
    }
    (work / 'manifest.json').write_text(json.dumps(manifest))
    (work / 'calendar.ics').write_text(calendar_ics(manifest['series']))
    return manifest


# ------------------------------------------------------------------ the run against the API


def exclude(
    api: Api,
    photos: list[dict[str, Any]],
    timeout: float,
    truth: dict[str, et.Truth],
    minimum: int = MIN_EXCLUDED_SCORED,
) -> tuple[set[str], dict[str, dict[str, Any]], set[str]]:
    """The exclusion rules of the run (``exclude_identities``: a ``LEVEL`` rule for every person the identity's
    own truth faces are linked to at least ``MIN_PERSON_FACES`` times); the person ids excluded, per identity
    how its faces split over persons, and the identities with no person.

    An identity with no person after the grouping run cannot be excluded, so it gets no rule and is returned
    in the third set. Fewer than ``minimum`` identities with a person refuses the run before any rule is
    written: the leak row would rest on too few identities. A person that already has an enabled ``LEVEL``
    rule (an earlier attempt in the same project) gets no second one; the gate uses a fresh project slug per attempt.
    """
    rule_ids: dict[str, list[str]] = {}
    report, not_grouped = exclude_identities(
        api,
        attach_truth([p for p in photos if p['excluded']], truth),
        timeout,
        rule_ids,
        strict=True,
        min_scored=minimum,
    )
    person_of = {
        r['rule_id']: r['subject']['person_id']
        for r in api.get('/library/exclusions')['rules']
        if r['subject_kind'] == 'person'
    }
    return {person_of[rule_id] for ids in rule_ids.values() for rule_id in ids}, report, not_grouped


class Writer(Api, Protocol):
    def put(self, path: str, body: dict[str, Any]) -> Any: ...


def capture_months(photos: list[dict[str, Any]], meanings_on: bool) -> dict[str, int]:
    """Eligible photos by capture month (``YYYY:MM``), from the manifest alone.

    Eligible is what the memories build may place: not a photo of an excluded identity, and not a
    utility photo once meanings are on. The times are the ones ``prepare`` wrote (``taken``); the slot of
    a photo is its place in its series, which is the manifest order.
    """
    slots: Counter[int] = Counter()
    months: Counter[str] = Counter()
    for photo in photos:
        series = photo['series']
        month = taken(series, slots[series])[:7]
        slots[series] += 1
        if not photo['excluded'] and (not meanings_on or photo['kind'] != 'utility'):
            months[month] += 1
    return dict(months)


def placed(per_memory: int, offered: list[int]) -> int:
    """Photos the period memories place when each takes at most ``per_memory`` of its eligible photos."""
    return sum(min(per_memory, n) for n in offered)


def profile_numbers(photos: list[dict[str, Any]], meanings_on: bool) -> tuple[dict[str, Any], int]:
    """The memories-profile values that let one build place ``MIN_MEMORY_PHOTOS`` photos, and the number
    the period memories alone can place with them.

    A period memory is a full calendar month with ``PERIOD_MIN_PHOTOS_MONTH`` eligible photos or more; the
    library's first month is a part month and is never one (``periods.full_periods``). Each places at most
    ``selection.photos`` of its photos, so that number is the minimum over the memories that reaches the
    sample with ``PLACEMENT_HEADROOM`` to spare, within the model's ceiling. Event and theme memories add to
    the count; they are not predicted.
    """
    months = capture_months(photos, meanings_on)
    offered = [n for month, n in sorted(months.items())[1:] if n >= PERIOD_MIN_PHOTOS_MONTH]
    target = int(MIN_MEMORY_PHOTOS * PLACEMENT_HEADROOM)
    per_memory = next(
        (k for k in range(PROFILE_MIN_PHOTOS, PROFILE_MAX_PHOTOS) if placed(k, offered) >= target),
        PROFILE_MAX_PHOTOS,
    )  # fmt: skip
    numbers = {
        'period_max_suggested': PROFILE_MAX_PERIODS,
        'surfacing': {'max_new_per_day': PROFILE_MAX_NEW_PER_DAY},
        'selection': {'photos': per_memory},
    }
    return numbers, placed(per_memory, offered)


def set_memories_profile(api: Writer, numbers: dict[str, Any]) -> None:
    """Save the library's memories profile with ``numbers`` laid over what it holds (or the defaults)."""
    body: dict[str, Any] = {}
    revision = None
    try:
        doc = api.get(PROFILE_PATH)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != httpx.codes.NOT_FOUND:
            raise
    else:
        body, revision = doc['body'], doc['revision']
    for key, value in numbers.items():
        body[key] = {**body.get(key, {}), **value} if isinstance(value, dict) else value
    api.put(
        PROFILE_PATH,
        {'body': body, 'description': f'{SOURCE}: room for the registered sample',
         'expected_revision': revision},
    )  # fmt: skip


def count_memories(api: Api) -> int:
    return sum(1 for _ in paged(api, '/library/memories', 'memories'))


def build(api: Api, timeout: float) -> int:
    """The product's own event builder, then memories builds until one adds no memory; the builds run.

    One build makes at most one new memory per non-period kind and the day budget caps the rest
    (``MAX_BUILDS`` is that cap plus two), so the framing sample is reached by repeating the build."""
    run_job(api, '/library/events/rebuild', {'scope': 'full'}, timeout)
    known = count_memories(api)
    for built in range(1, MAX_BUILDS + 1):
        run_job(api, '/library/memories/build', {}, timeout)
        total = count_memories(api)
        if total == known:
            return built
        known = total
    return MAX_BUILDS


def surfaced_reason(surfaced: dict[str, Any] | None) -> str:
    """Why a memory is shown today, as its card serves it (``label: value``), or an empty cell."""
    return f'{surfaced["label"]}: {surfaced["value"]}' if surfaced else ''


def memories_with_photos(api: Api) -> list[dict[str, Any]]:
    """Every memory with the image ids of its chapters' photos."""
    out = []
    for card in paged(api, '/library/memories', 'memories'):
        detail = api.get(f'/library/memories/{card["memory_id"]}')
        photos = [p['image_id'] for ch in detail['chapters'] for p in ch['photos']]
        out.append(
            {
                'memory_id': card['memory_id'],
                'kind': card['kind'],
                'title': card['title'],
                'title_source': detail['title_source'],
                'stage': card.get('stage', 'ready'),
                'surfaced_reason': surfaced_reason(card.get('surfaced')),
                'n_added': detail.get('n_added', 0),
                'photos': photos,
            }
        )
    return out


def product_flags(api: Api, image_id: str, persons: set[str]) -> bool:
    """Whether the product itself marks the photo as an excluded person's: a covering rule or a face of one."""
    detail = api.get(f'/library/photos/{image_id}')
    return bool(detail.get('excluded_by')) or any(
        f.get('person_id') in persons for f in detail['faces']
    )


def utility_precondition(api: Api, utility_photos: int) -> dict[str, Any] | None:
    """The ``not_measured`` row when the utility row cannot be measured at all, else ``None``."""
    status = api.get('/library/meanings/status')
    if status['state'] != 'on':
        return {'bar': LEAK_UTILITY.name, 'verdict': 'not_measured', 'reason': 'meanings off'}
    if utility_photos < MIN_UTILITY_PHOTOS:
        return {
            'bar': LEAK_UTILITY.name,
            'verdict': 'not_measured',
            'reason': f'fewer than {MIN_UTILITY_PHOTOS} utility photos in the library',
        }
    return None


def placed_suspects(
    api: Api, photos: list[dict[str, Any]], persons: set[str], times: Counter[str]
) -> tuple[list[pt.Suspect], int]:
    """The placed photos a checker must judge, and the placements nobody can judge.

    An excluded suspect is a photo of an excluded identity of the manifest or one the product flags
    (``product_flags``); a utility suspect is a photo with a utility label. A placed photo outside the manifest
    that the product flags cannot be judged and counts as a leak (the second number)."""
    by_id = {p['image_id']: p for p in photos}
    suspects: list[pt.Suspect] = []
    direct = 0
    for image_id, n in times.items():
        known = by_id.get(image_id)
        flagged = product_flags(api, image_id, persons)
        if known is None:
            direct += n * flagged
            continue
        if known['excluded'] or flagged:
            suspects.append(pt.Suspect(image_id, known['file'], pt.EXCLUDED, n))
        if known['kind'] == 'utility':
            suspects.append(pt.Suspect(image_id, known['file'], pt.UTILITY, n))
    return suspects, direct


def score(
    api: Api, photos: list[dict[str, Any]], persons: set[str], truth: pt.Truth | None = None
) -> tuple[dict[str, Any], int]:
    """Count the leaks over every photo placed in a memory; the result document and the exit code.

    A placed photo is a suspect from the manifest's labels; a leak is counted only when ``truth`` (the
    validated file of ``memories_placed_truth``) judges it one: the excluded person's face is in it
    (``face``), or it is itself a screenshot or document (``utility`` true). A row with suspects and no
    truth for them is ``unverified``: it prints "not measured" and the exit code is ``EXIT_PRECONDITION``."""
    mems = memories_with_photos(api)
    times = Counter(i for m in mems for i in m['photos'])
    placed = sum(times.values())
    suspects, direct = placed_suspects(api, photos, persons, times)
    of = {q: [s for s in suspects if s.question == q] for q in pt.QUESTIONS}
    utility_row = utility_precondition(
        api, sum(p['kind'] == 'utility' for p in photos)
    ) or pt.verified_row(LEAK_UTILITY, of[pt.UTILITY], truth, placed, len(mems), 0, bool)
    rows = [
        pt.verified_row(
            LEAK_EXCLUDED, of[pt.EXCLUDED], truth, placed, len(mems), direct, lambda v: v == et.FACE
        ),
        utility_row,
    ]
    result = {
        'bars': rows,
        'memories': len(mems),
        'photos_placed': placed,
        'excluded_persons': len(persons),
        'suspects': [asdict(s) for s in suspects],
    }
    code = exit_code(rows)
    if code == 0 and any(r['verdict'] == 'unverified' for r in rows):
        code = EXIT_PRECONDITION
    return result, code


# ------------------------------------------------------------------ the owner's rating


def write_rating_sheet(path: Path, mems: list[dict[str, Any]]) -> None:
    """One row per memory; ``title_source`` is what the memory's detail serves (where the title came from)."""
    with path.open('w', newline='') as handle:
        out = csv.writer(handle)
        out.writerow(
            [
                'memory_id', 'kind', 'title_source', 'title', 'stage', 'surfaced_reason', 'n_added',
                'photos', *CRITERIA,
            ]
        )  # fmt: skip
        for m in mems:
            out.writerow(
                [
                    m['memory_id'],
                    m['kind'],
                    m['title_source'],
                    m['title'],
                    m['stage'],
                    m['surfaced_reason'],
                    m['n_added'],
                    len(m['photos']),
                    *[''] * len(CRITERIA),
                ]
            )


def filled_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a rating sheet with every criterion filled in."""
    with path.open(newline='') as handle:
        return [r for r in csv.DictReader(handle) if all(r[c].strip() for c in CRITERIA)]


def rating_mean(rows: list[dict[str, str]]) -> float | None:
    """The mean over the rows of the mean of their criteria; ``None`` for no row."""
    means = [sum(int(r[c]) for c in CRITERIA) / len(CRITERIA) for r in rows]
    return sum(means) / len(means) if means else None


def score_ratings(path: Path) -> tuple[dict[str, Any], int]:
    """The filled sheet against the registered rating bar: mean, floor on selection, sample, kinds.

    The sample is ``RATING_MIN_MEMORIES`` memories with at least ``RATING_MIN_PERIOD`` of kind ``period``,
    ``RATING_MIN_REDISCOVER`` of kind ``rediscover`` and ``RATING_MIN_CALENDAR`` of kind ``calendar`` or
    ``tradition``.
    """
    rows = filled_rows(path)
    n = len(rows)
    mean = rating_mean(rows)
    below = sum(int(r['selection']) < RATING_SELECTION_FLOOR for r in rows)
    period = sum(r['kind'] == 'period' for r in rows)
    rediscover = sum(r['kind'] == 'rediscover' for r in rows)
    calendar = sum(r['kind'] in RATING_CALENDAR_KINDS for r in rows)
    sources = Counter(r.get('title_source', '').strip() for r in rows)
    outside = sum(k for src, k in sources.items() if src not in TITLE_SOURCES_ALLOWED)
    if (
        n < RATING_MIN_MEMORIES
        or period < RATING_MIN_PERIOD
        or rediscover < RATING_MIN_REDISCOVER
        or calendar < RATING_MIN_CALENDAR
    ):
        verdict, code = 'too_few', 3
    elif outside:
        verdict, code = 'fail', 1
    elif mean is not None and mean >= RATING_MEAN_MIN and below == 0:
        verdict, code = 'pass', 0
    else:
        verdict, code = 'fail', 1
    return {
        'bar': 'owner_rating',
        'verdict': verdict,
        'rated': n,
        'period_memories': period,
        'rediscover_memories': rediscover,
        'calendar_or_tradition_memories': calendar,
        'mean': mean,
        'selection_below_floor': below,
        'title_sources': dict(sources),
        'titles_outside_allowed': outside,
    }, code


# ------------------------------------------------------------------ command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--commons', type=Path, help='the commons_faces folder')
    ap.add_argument(
        '--faces',
        type=Path,
        help='the stored face extraction (default: <commons>/commons_faces.npz)',
    )
    ap.add_argument(
        '--references',
        type=Path,
        help='--prepare: the curated identity_references.json (identity_references_review.py)',
    )
    ap.add_argument('--utility', type=Path, help='the utility_photos folder')
    ap.add_argument(
        '--fill', type=Path, help='the COCO val2017 image folder (face-free fill photos)'
    )
    ap.add_argument(
        '--fill-annotations',
        type=Path,
        help='the COCO instances_val2017.json (the person annotations)',
    )
    ap.add_argument('--series', type=int, default=DEFAULT_SERIES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--work', type=Path)
    ap.add_argument('--project')
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--ingest-root', help='the path of --work as the API container sees it')
    ap.add_argument(
        '--score-only', action='store_true', help='skip the grouping, the profile and the builds'
    )
    ap.add_argument(
        '--placed-truth', type=Path, help='the validated truth file of the placed suspects'
    )
    ap.add_argument(
        '--truth-jsonl',
        type=Path,
        help='the identity truth of the library photos (exclusion_truth.py); a scoring run needs it',
    )
    ap.add_argument(
        '--suspects', action='store_true', help='write the contact sheets of the placed suspects'
    )
    ap.add_argument(
        '--validate-suspects', action='store_true', help='check a filled template, write the truth'
    )
    ap.add_argument('--filled', type=Path, help='--validate-suspects: the filled template.jsonl')
    ap.add_argument(
        '--out',
        type=Path,
        help='--suspects: the sheets folder; --validate-suspects: the truth file',
    )
    ap.add_argument('--per-sheet', type=int, default=pt.PER_SHEET)
    ap.add_argument('--rating-sheet', type=Path)
    ap.add_argument('--ratings', type=Path)
    ap.add_argument(
        '--compare',
        type=Path,
        help='an earlier filled sheet: both means are printed with --ratings',
    )
    return ap


def print_rows(result: dict[str, Any]) -> None:
    for row in result['bars']:
        if row['verdict'] in ('not_measured', 'unverified'):
            print(f'{row["bar"]}: not measured ({row["reason"]})')
            continue
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
            f'upper95 {row["upper95"]:.4f}, memories {row["identities"]}); '
            f'judged suspects {json.dumps(row["judged"])}'
        )
    print(json.dumps({k: v for k, v in result.items() if k not in ('bars', 'suspects')}))


def _prepare_step(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if not (
        args.commons
        and args.utility
        and args.fill
        and args.fill_annotations
        and args.work
        and args.references
    ):
        ap.error(
            '--prepare needs --commons, --utility, --fill, --fill-annotations, --work and --references'
        )
    faces = args.faces or args.commons / 'commons_faces.npz'
    if not faces.is_file():
        ap.error(f'--prepare needs the stored face extraction: {faces} is missing (pass --faces)')
    try:
        curated = refs.load(args.references)
    except refs.ReferencesError as bad:
        refuse(str(bad))
    records = photo_records(faces)
    main_boxes, refused = refs.boxes_by_references(
        faces, [{**r, 'path': r['file']} for r in records], curated
    )
    try:
        manifest = prepare(
            args.commons,
            args.utility,
            args.fill,
            fill_paths(args.fill, args.fill_annotations, args.seed),
            args.work,
            args.series,
            args.seed,
            identity_eligibility(faces),
            main_boxes,
        )
    except SampleTooSmallError as exc:
        print(f'not prepared: {exc}')
        return EXIT_TOO_FEW
    except BelowFramingSampleError as exc:
        print(f'not prepared: {exc}')
        return EXIT_BELOW_FRAMING_SAMPLE
    refs.stamp(manifest, args.references, refused)
    (args.work / 'manifest.json').write_text(json.dumps(manifest))
    print(
        json.dumps(
            {
                'series': manifest['series'],
                'photos': len(manifest['photos']),
                'identities_dropped': manifest['identities_dropped'],
                'identities_refused': refused,
            }
        )
    )
    print(prediction_line(manifest['photos']))
    return 0


def require_verified_references(manifest: dict[str, Any]) -> dict[str, str]:
    """The identities refused for want of a verified reference; a manifest not made from the curated
    references stops the run."""
    try:
        return refs.require_stamp(manifest)
    except refs.ReferencesError as bad:
        refuse(str(bad))


def _suspects_step(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if not (args.work and args.faces and args.out):
        ap.error('--suspects needs --work, --faces (the stored face extraction) and --out')
    manifest = json.loads((args.work / 'manifest.json').read_text())
    require_verified_references(manifest)
    found = sheets.faces_by_file(args.faces)
    faces = {p['file']: found.get(p['path'], []) for p in manifest['photos'] if p.get('path')}
    suspects = pt.read_suspects(args.work)
    print(
        json.dumps(
            pt.write_sheets(
                suspects,
                args.work,
                faces,
                args.out,
                args.per_sheet,
                pt.reference_faces(suspects, manifest['photos'], args.work, args.faces),
            )
        )
    )
    return 0


def _validate_step(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if not (args.work and args.filled):
        ap.error('--validate-suspects needs --work and --filled (and --out for the truth file)')
    code, lines = pt.validate(args.work, args.filled, args.out)
    print('\n'.join(lines), file=sys.stderr if code else sys.stdout)
    return code


def _run_step(ap: argparse.ArgumentParser, args: argparse.Namespace, api: Writer | None) -> int:
    if not args.project or not args.work:
        ap.error('scoring needs --project and --work')
    if not args.truth_jsonl:
        refuse(
            'no scoring without the identity truth file of the photos: pass --truth-jsonl '
            '(exclusion_truth.py)'
        )
    truth: pt.Truth | None = None
    if args.placed_truth:
        try:
            truth = pt.load(args.placed_truth)
        except et.TruthError as bad:
            refuse(bad.sentence())
    client = api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    manifest = json.loads((args.work / 'manifest.json').read_text())
    require_main_boxes(manifest['photos'])
    refused = require_verified_references(manifest)
    try:
        identity_truth = et.load_truth(
            args.truth_jsonl, manifest['photos'], lambda f: et.oriented_size(args.work / f)
        )
    except et.TruthError as bad:
        refuse(bad.sentence())
    if args.ingest_root:
        failed = ingest(client, manifest['photos'], args.ingest_root, SOURCE)
        (args.work / 'manifest.json').write_text(json.dumps(manifest))
        if failed:
            print('not scored: run again with --ingest-root to retry the failed photos')
            return report_ingest_failures(failed, len(manifest['photos']))
    if any(not p.get('image_id') for p in manifest['photos']):
        ap.error('the manifest has photos with no image id: pass --ingest-root')
    if not args.score_only:
        group_people(client, JOB_TIMEOUT_SECONDS)
    persons, identity_persons, not_grouped = exclude(
        client,
        refs.without_refused(manifest['photos'], refused),
        JOB_TIMEOUT_SECONDS,
        identity_truth,
    )
    # An identity with no person is not excluded: its photos are ordinary photos for the rest of the run.
    photos = [
        {**p, 'excluded': False} if p['identity'] in not_grouped else p
        for p in refs.without_refused(manifest['photos'], refused)
    ]
    if not args.score_only:
        numbers, reach = profile_numbers(
            photos,
            client.get('/library/meanings/status')['state'] == 'on',
        )
        set_memories_profile(client, numbers)
        print(
            f'memories profile: {numbers["selection"]["photos"]} photos per memory; period memories '
            f'alone can place about {reach} of the {MIN_MEMORY_PHOTOS} photos the bars need'
        )
        print(f'memories builds run: {build(client, JOB_TIMEOUT_SECONDS)}')
    if args.rating_sheet:
        write_rating_sheet(args.rating_sheet, memories_with_photos(client))
    result, code = score(client, photos, persons, truth)
    pt.write_suspects(args.work, [pt.Suspect(**s) for s in result['suspects']])
    result['identity_persons'] = identity_persons
    result['identities_refused'] = refused
    result['identities_not_grouped'] = {who: identity_persons[who] for who in sorted(not_grouped)}
    scored = len(identity_persons) - len(not_grouped)
    result['excluded_identities_scored'] = scored
    result['identity_leak_wilson_upper95_at_zero'] = wilson(0, scored)[1]
    print_rows(result)
    return code


def main(argv: list[str] | None = None, api: Writer | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.ratings:
        result, code = score_ratings(args.ratings)
        if args.compare:
            result['earlier_mean'] = rating_mean(filled_rows(args.compare))
        print(json.dumps(result))
        return code
    if args.prepare:
        return _prepare_step(ap, args)
    if args.suspects:
        return _suspects_step(ap, args)
    if args.validate_suspects:
        return _validate_step(ap, args)
    return _run_step(ap, args, api)


if __name__ == '__main__':
    sys.exit(main())
