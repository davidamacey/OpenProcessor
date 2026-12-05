"""The events job: segment the photos into events and trips and store them as machine entities.

An event or trip is an ``entities`` row (kind ``event`` or ``trip``, made by the ``events``
analyser) with an ``event_details`` row; its photos are ``entity_edges`` folded into
``membership_state`` (:func:`~src.db.repos.gallery_state.store_memberships`), so the ``event`` and
``trip`` filter fields and a person's own claims work as they do for an album.

A run takes a time window (the whole library for ``full``; for ``incremental`` the span of the next
batch of photos the ``events`` ledger lists, plus or minus :data:`WINDOW` and widened to whole
stored events and trips), segments its photos in memory, keeps the identity of each stored entity
whose photos overlap a new group by at least half, and writes the difference. An entity a person
touched (any claim on it, such as a note set once, or a calendar match a person accepted or rejected) is *pinned*: it keeps its
identity through any share of its own photos in a group and is never deleted (a pinned entity two groups merged keeps its own
photos, so no photo is in two events), and the result counts those under ``pinned_kept``. Each step is its own
transaction and every step is idempotent, so a killed run resumes: the ledger rows of a window close
only after its last write. A killed run may leave a group half written, and the next run then keeps
its identity only if the half still overlaps by half.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos import (
    event_judge_work,
    library_events as repo,
    library_place_reads,
    settings as settings_repo,
)
from src.db.repos.analysers import (
    LedgerEntry,
    get_or_create_analyser,
    photos_needing,
    record_ledger,
)
from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import create_machine_entities, store_memberships
from src.db.repos.photo_locks import lock_photos
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.domain.country_names import country_name
from src.domain.library_events import (
    SEGMENTER_PARAMS,
    SEGMENTER_VERSION,
    Segment,
    Segmentation,
    Shot,
    TripSpan,
    carve_segmentation,
    match_kept,
    segment,
    shots_of,
)
from src.domain.place_keys import parse_place_key
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.library import settings as library_settings
from src.services.library.calendar import matching as calendar_matching
from src.services.library.graph import home_cut


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

LEDGER_KIND = 'events'
ANALYSER_NAME = 'library_events'
BATCH = 2_000
"""Photos of the ledger's work list one incremental window starts from."""
WINDOW = dt.timedelta(days=7)
READ_PAGE = 20_000
MAX_PHOTOS = 2_000_000
"""The most photos one window holds in memory; a larger library fails closed, naming this number."""
PAIR_CHUNK = 5_000
PLACE_CHUNK = 20_000
MAX_WIDEN = 5
EVENT, TRIP = 'event', 'trip'
BY = 'events job'


class WindowTooLargeError(RuntimeError):
    """A window holds more photos than :data:`MAX_PHOTOS`."""


@dataclass(frozen=True)
class Window:
    lo: dt.datetime
    hi: dt.datetime


async def events_analyser(session: AsyncSession) -> int:
    """The analyser of the events job: the segmenter's version, its numbers the parameters."""
    return await get_or_create_analyser(
        session,
        kind='events',
        name=ANALYSER_NAME,
        version=SEGMENTER_VERSION,
        params=SEGMENTER_PARAMS,
    )


async def photos_waiting(
    session: AsyncSession, project: uuid.UUID, analyser_id: int, n: int
) -> list[int]:
    """The next ``n`` photos the ``events`` ledger has not closed for the current analyser."""
    return await photos_needing(
        session, project, kind=LEDGER_KIND, analyser_id=analyser_id, limit=n
    )


async def _load_shots(session: AsyncSession, project: uuid.UUID, window: Window) -> list[Shot]:
    rows: list[Any] = []
    after = (window.lo, -1)
    while True:
        page = await repo.shot_rows(
            session, project, lo=window.lo, hi=window.hi, after=after, limit=READ_PAGE
        )
        rows.extend((r.photo_key, r.taken_utc, r.taken_local, r.lat, r.lon) for r in page)
        if len(rows) > MAX_PHOTOS:
            msg = f'a window holds more than {MAX_PHOTOS} photos'
            raise WindowTooLargeError(msg)
        if len(page) < READ_PAGE:
            return shots_of(rows)
        after = (page[-1].taken_local, page[-1].photo_key)


async def _widen(
    session: AsyncSession, project: uuid.UUID, window: Window
) -> tuple[Window, list[repo.StoredSpan]]:
    """``window`` grown to hold every stored event and trip it touches, whole."""
    for _ in range(MAX_WIDEN):
        stored = await repo.overlapping(session, project, window.lo, window.hi)
        lo = min([window.lo, *(s.start_local for s in stored)])
        hi = max([window.hi, *(s.end_local for s in stored)])
        if (lo, hi) == (window.lo, window.hi):
            return window, stored
        window = Window(lo, hi)
    return window, await repo.overlapping(session, project, window.lo, window.hi)


def _label(counts: Sequence[repo.PlaceCount], names: dict[tuple[str, str], str]) -> str | None:
    """The place most photos of one group lie in, as ``Town, Country`` (a first-level name when the
    policy kept no town)."""
    if not counts:
        return None
    best = max(counts, key=lambda c: (c.n, c.country, c.admin1 or '', c.locality or ''))
    inner = best.locality or (names.get((best.country, best.admin1 or '')) if best.admin1 else None)
    country = country_name(best.country)
    return f'{inner}, {country}' if inner else country


async def place_labels(session: AsyncSession, groups: Sequence[Sequence[int]]) -> list[str | None]:
    """The place label of each group of photo keys: one read per chunk of photos, never per group."""
    flat = [(p, g) for g, keys in enumerate(groups) for p in keys]
    counts: dict[int, list[repo.PlaceCount]] = defaultdict(list)
    for start in range(0, len(flat), PLACE_CHUNK):
        part = flat[start : start + PLACE_CHUNK]
        for c in await repo.place_counts(session, [p for p, _g in part], [g for _p, g in part]):
            counts[c.group].append(c)
    pairs = sorted({(c.country, c.admin1) for cs in counts.values() for c in cs if c.admin1})
    names = await library_place_reads.admin1_names(session, pairs)
    return [_label(counts.get(g, []), names) for g in range(len(groups))]


def _wanted_edges(
    entity_of_event: list[int], entity_of_trip: list[int], seg: Segmentation
) -> dict[int, set[int]]:
    wanted: dict[int, set[int]] = {}
    for key, event in zip(entity_of_event, seg.events, strict=True):
        wanted[key] = set(event.photo_keys)
    for key, trip in zip(entity_of_trip, seg.trips, strict=True):
        wanted[key] = set(trip.photo_keys)
    return wanted


async def _reconcile(
    project: uuid.UUID,
    analyser_id: int,
    seg: Segmentation,
    stored: list[repo.StoredSpan],
    before: dict[int, set[int]],
    pinned: frozenset[int],
    labels: list[str | None],
    policy: str,
) -> tuple[list[int], list[int], int]:
    """Keep, create and delete the entities of a window and write their details; the keys of the
    events and of the trips in the order of ``seg``, and how many pinned entities held no group.

    A pinned entity (a claim or a person's decided match hangs on it) is never deleted: the delete reads the
    pinned set again under the entity locks, so a note written during the run is respected too."""
    async with async_session_factory()() as session, project_tx(session, project):
        old_keys = [s.entity_key for s in stored]
        kinds = {s.entity_key: s.kind for s in stored}
        keys: dict[str, list[int]] = {}
        gone = set(old_keys)
        for kind, groups in (
            (EVENT, [set(e.photo_keys) for e in seg.events]),
            (TRIP, [set(t.photo_keys) for t in seg.trips]),
        ):
            old = {k: v for k, v in before.items() if kinds[k] == kind}
            kept = match_kept(old, groups, pinned=frozenset(pinned & old.keys()))
            by_group = {i: k for k, i in kept.items()}
            gone -= set(kept)
            fresh = [i for i in range(len(groups)) if i not in by_group]
            await lock_entities(session, [*kept, *gone])
            made = await create_machine_entities(
                session, project, kind, [(None, {'analyser_id': analyser_id})] * len(fresh)
            )
            by_group.update({i: ref.entity_key for i, ref in zip(fresh, made, strict=True)})
            keys[kind] = [by_group[i] for i in range(len(groups))]
        spared = await repo.pinned_among(session, sorted(gone))
        await repo.delete_entities(session, project, sorted(gone - spared))
        trip_of = _trip_of(seg.trips, keys[TRIP], len(seg.events))
        rows = [
            _event_row(keys[EVENT][i], e, labels[i], trip_of[i], analyser_id, policy)
            for i, e in enumerate(seg.events)
        ] + [
            _trip_row(k, t, labels[len(seg.events) + i], analyser_id, policy)
            for i, (k, t) in enumerate(zip(keys[TRIP], seg.trips, strict=True))
        ]
        # trips first: an event's ``parent_trip_key`` names a trip row
        rows.sort(key=lambda r: r['parent_trip_key'] is not None)
        await repo.write_details(session, project, rows)
    return keys[EVENT], keys[TRIP], len(spared)


def _trip_of(trips: Sequence[TripSpan], trip_keys: list[int], n_events: int) -> list[int | None]:
    out: list[int | None] = [None] * n_events
    for key, trip in zip(trip_keys, trips, strict=True):
        for i in range(trip.first, trip.last + 1):
            out[i] = key
    return out


def _centre(centre: tuple[float, float] | None) -> dict[str, float | None]:
    return {
        'centre_lat': None if centre is None else centre[0],
        'centre_lon': None if centre is None else centre[1],
    }


def _event_row(
    key: int, e: Segment, label: str | None, trip: int | None, analyser_id: int, policy: str
) -> dict[str, Any]:
    return {
        'entity_key': key,
        'start_local': e.start_local,
        'end_local': e.end_local,
        'photo_count': len(e.photo_keys),
        **_centre(e.centre),
        'place_label': None if policy == 'drop' else label,
        'away_from_home': e.away_from_home,
        'parent_trip_key': trip,
        'segmenter_version': SEGMENTER_VERSION,
        'analyser_id': analyser_id,
    }


def _trip_row(
    key: int, t: TripSpan, label: str | None, analyser_id: int, policy: str
) -> dict[str, Any]:
    return {
        'entity_key': key,
        'start_local': t.start_local,
        'end_local': t.end_local,
        'photo_count': len(t.photo_keys),
        **_centre(t.centre),
        'place_label': None if policy == 'drop' else label,
        'away_from_home': True,
        'parent_trip_key': None,
        'segmenter_version': SEGMENTER_VERSION,
        'analyser_id': analyser_id,
    }


async def _write_edges(
    project: uuid.UUID,
    analyser_id: int,
    wanted: dict[int, set[int]],
    before: dict[int, set[int]],
) -> int:
    """Bring the edges of every entity in ``wanted`` to its photos, a chunk of pairs at a time (each
    chunk holds its entities, then its photos, and refolds its pairs); the edges changed.

    Each event whose photos changed also opens a judging row on its first photo
    (:mod:`~src.db.repos.event_judge_work`), in the chunk's transaction, so the meanings build judges
    the event again."""
    add = sorted((e, p) for e, ps in wanted.items() for p in ps - before.get(e, set()))
    drop = sorted((e, p) for e, ps in before.items() if e in wanted for p in ps - wanted[e])
    changed = 0
    for start in range(0, max(len(add), len(drop)), PAIR_CHUNK):
        part_add, part_drop = add[start : start + PAIR_CHUNK], drop[start : start + PAIR_CHUNK]
        async with async_session_factory()() as session, project_tx(session, project):
            await lock_entities(session, {e for e, _p in (*part_add, *part_drop)})
            judge_on = {min(wanted[e]) for e, _p in (*part_add, *part_drop)}
            held = set(
                await lock_photos(session, {p for _e, p in (*part_add, *part_drop)} | judge_on)
            )
            kept_add = [(e, p) for e, p in part_add if p in held]
            kept_drop = [(e, p) for e, p in part_drop if p in held]
            await repo.delete_edges(session, kept_drop, analyser_id)
            await upsert_results(
                session,
                project,
                [
                    ResultWrite(
                        'entity_edges',
                        [
                            {
                                'entity_key': e,
                                'subject_kind': 'photo',
                                'subject_key': p,
                                'analyser_id': analyser_id,
                                'weight': None,
                            }
                            for e, p in kept_add
                        ],
                    )
                ],
            )
            changed += await store_memberships(session, project, [*kept_add, *kept_drop])
            await event_judge_work.open_work(
                session,
                project,
                analyser_id=analyser_id,
                photo_keys=sorted(judge_on & held),
            )
    return changed


async def _close_ledger(
    project: uuid.UUID, analyser_id: int, closed: dict[int, str | None]
) -> None:
    keys = sorted(closed)
    for start in range(0, len(keys), PAIR_CHUNK):
        part = keys[start : start + PAIR_CHUNK]
        async with async_session_factory()() as session, project_tx(session, project):
            held = await lock_photos(session, part)
            await record_ledger(
                session,
                project,
                [LedgerEntry(k, LEDGER_KIND, analyser_id, 'done', closed[k]) for k in held],
            )


async def _read_window(
    project: uuid.UUID, analyser_id: int, window: Window
) -> tuple[list[repo.StoredSpan], list[Shot], dict[int, set[int]], frozenset[int]]:
    """The stored events and trips the window touches whole, the photos of that span, the photos each
    stored entity holds and which of them are pinned: one transaction."""
    async with async_session_factory()() as session, project_tx(session, project):
        wide, stored = await _widen(session, project, window)
        keys = [s.entity_key for s in stored]
        return (
            stored,
            await _load_shots(session, project, wide),
            await repo.members_of(session, keys, analyser_id),
            await repo.pinned_among(session, keys),
        )


async def build_window(
    project: uuid.UUID,
    analyser_id: int,
    window: Window,
    *,
    policy: str,
    home: tuple[float, float] | None,
    extra_keys: Sequence[int] = (),
) -> dict[str, int]:
    """Segment one window and write it; the counts of ``photos``, ``events``, ``trips`` and
    ``edges``. ``extra_keys`` are photos with no time that the ledger closes with the window."""
    stored, shots, before, pinned = await _read_window(project, analyser_id, window)
    seg = await asyncio.to_thread(segment, shots, policy=policy, home=home)
    kinds = {s.entity_key: s.kind for s in stored}
    seg, carved = await asyncio.to_thread(
        carve_segmentation,
        seg,
        shots,
        {k: v for k, v in before.items() if kinds[k] == EVENT},
        {k: v for k, v in before.items() if kinds[k] == TRIP},
        pinned,
        policy=policy,
        home=home,
    )
    groups = [e.photo_keys for e in seg.events] + [t.photo_keys for t in seg.trips]
    labels: list[str | None] = [None] * len(groups)
    if policy != 'drop' and groups:
        async with async_session_factory()() as session, project_tx(session, project):
            labels = await place_labels(session, groups)
    event_keys, trip_keys, spared = await _reconcile(
        project, analyser_id, seg, stored, before, pinned, labels, policy
    )
    edges = await _write_edges(
        project, analyser_id, _wanted_edges(event_keys, trip_keys, seg), before
    )
    closed: dict[int, str | None] = {s.photo_key: None for s in shots}
    closed.update({k: 'no_time' for k in extra_keys if k not in closed})
    await _close_ledger(project, analyser_id, closed)
    async with async_session_factory()() as session, project_tx(session, project):
        await calendar_matching.match_events(session, project, [*event_keys, *trip_keys])
    return {
        'photos': len(shots),
        'events': len(seg.events),
        'trips': len(seg.trips),
        'edges': edges,
        'pinned_kept': len(carved) + spared,
    }


async def _home_centre(
    session: AsyncSession, project: uuid.UUID, policy: str
) -> tuple[float, float] | None:
    """The centre of the home place: the person's ``home_place``, else the night-time place the
    photos suggest (written once as ``home_place_suggestion``). ``None`` under ``drop`` or while no
    photo has a place."""
    if policy == 'drop':
        return None
    values = await library_settings.read_values(session, project)
    key = values.home_place or values.home_place_suggestion
    if key is None:
        key = await repo.night_place(session, project)
        if key is None:
            return None
        await settings_repo.merge_library_keys(
            session, project, {'home_place_suggestion': key}, by=BY
        )
    parsed = parse_place_key(key)
    if parsed.level == 'locality':
        return await repo.town_centre(session, parsed.geonames_id or 0)
    return await repo.area_centre(session, project, parsed.country or '', parsed.admin1)


def _full_window() -> Window:
    return Window(repo.LOCAL_MIN, repo.LOCAL_MAX)


async def run_events_job(ctx: JobContext) -> dict[str, Any]:
    """``library_events_build``: ``scope`` ``full`` re-segments the whole library; ``incremental``
    takes the photos the ledger lists, :data:`BATCH` at a time, with the window each spans."""
    scope = str(ctx.params.get('scope', 'incremental'))
    totals = {'photos': 0, 'events': 0, 'trips': 0, 'edges': 0, 'pinned_kept': 0, 'windows': 0}
    async with bound_job_project(ctx) as project:
        policy, _revision = await read_location_policy(fresh=True)
        async with async_session_factory()() as session, project_tx(session, project):
            analyser_id = await events_analyser(session)
            home = await _home_centre(session, project, policy)
            cut_with = await home_cut.stored_fingerprint(session, project)
        if scope == 'full':
            counts = await build_window(
                project, analyser_id, _full_window(), policy=policy, home=home
            )
            await _every_photo_closed(project, analyser_id)
            async with async_session_factory()() as session, project_tx(session, project):
                await home_cut.record_cut(session, project, cut_with)
            return {**_add(totals, counts)}
        while not ctx.cancelled():
            async with async_session_factory()() as session, project_tx(session, project):
                keys = await photos_waiting(session, project, analyser_id, BATCH)
                span = await repo.span_of(session, keys) if keys else None
            if not keys:
                break
            if span is None:
                await _close_ledger(project, analyser_id, dict.fromkeys(keys, 'no_time'))
                continue
            window = Window(span[0] - WINDOW, span[1] + WINDOW)
            counts = await build_window(
                project, analyser_id, window, policy=policy, home=home, extra_keys=keys
            )
            _add(totals, counts)
            await ctx.progress(totals['photos'], None, 'events', totals)
    return totals


async def _every_photo_closed(project: uuid.UUID, analyser_id: int) -> None:
    """After a full run, close the ledger for photos with no time (the window held none of them)."""
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await photos_waiting(session, project, analyser_id, BATCH)
        if not keys:
            return
        await _close_ledger(project, analyser_id, dict.fromkeys(keys, 'no_time'))


def _add(totals: dict[str, int], counts: dict[str, int]) -> dict[str, int]:
    for name in ('photos', 'events', 'trips', 'edges', 'pinned_kept'):
        totals[name] += counts[name]
    totals['windows'] += 1
    return totals
