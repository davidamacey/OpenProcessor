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
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos import (
    event_judge_work,
    graph_entities,
    library_events as repo,
    library_place_reads,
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
from src.domain.graph_places import HOME, PlaceFact, home_model as home_model_of
from src.domain.library_events import (
    SEGMENTER_PARAMS,
    SEGMENTER_VERSION,
    Interpolation,
    Segment,
    Segmentation,
    Shot,
    TripSpan,
    carve_segmentation,
    match_kept,
    segment,
    shots_of,
)
from src.domain.location_policy import serves_places, serves_towns
from src.domain.place_keys import parse_place_key
from src.services.jobs.bound import bound_job_project
from src.services.library import event_places, settings as library_settings
from src.services.library.calendar import matching as calendar_matching
from src.services.library.graph import home_cut
from src.services.library.memories import retitle
from src.services.library.memories.profile import load_profile
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.graph_model import HomeModel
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
GRAPH_JOB = 'library_graph_build'
REQUESTER = 'library-events'


class WindowTooLargeError(RuntimeError):
    """A window holds more photos than :data:`MAX_PHOTOS`."""


@dataclass(frozen=True)
class Window:
    lo: dt.datetime
    hi: dt.datetime


async def events_analyser(session: AsyncSession, rule: Interpolation | None = None) -> int:
    """The analyser of the events job: the segmenter's version, its numbers the parameters. ``rule`` is the
    estimate's numbers (``None``: no estimate); a changed number is another analyser, so every photo is a
    candidate for a new run."""
    params = (
        SEGMENTER_PARAMS
        if rule is None
        else {**SEGMENTER_PARAMS, 'interpolate_hours': rule.hours, 'interpolate_km': rule.km}
    )
    return await get_or_create_analyser(
        session, kind='events', name=ANALYSER_NAME, version=SEGMENTER_VERSION, params=params
    )


async def current_analyser(session: AsyncSession, project: uuid.UUID) -> tuple[int, Interpolation]:
    """The analyser the events job runs under now and the estimate's numbers it uses: the ``graph`` numbers
    ``interpolate_hours`` and ``interpolate_km`` of the library's memories profile, the same ones the graph's places
    stage estimates an event's place with.

    Raises:
        ProfileError: the stored profile no longer fits its model (nothing is cut).
    """
    graph = (await load_profile(session, project)).graph
    rule = Interpolation(graph.interpolate_hours, graph.interpolate_km)
    return await events_analyser(session, rule), rule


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


def _without_towns(counts: Sequence[repo.PlaceCount]) -> list[repo.PlaceCount]:
    """The counts of one group by country and first level alone."""
    found: Counter[tuple[int, str, str | None]] = Counter()
    for c in counts:
        found[c.group, c.country, c.admin1] += c.n
    return [
        repo.PlaceCount(g, country, admin1, None, n) for (g, country, admin1), n in found.items()
    ]


def _label(counts: Sequence[repo.PlaceCount], names: dict[tuple[str, str], str]) -> str | None:
    """The place most photos of one group lie in, as ``Town, Country`` (a first-level name when the
    counts hold no town)."""
    if not counts:
        return None
    best = max(counts, key=lambda c: (c.n, c.country, c.admin1 or '', c.locality or ''))
    inner = best.locality or (names.get((best.country, best.admin1 or '')) if best.admin1 else None)
    country = country_name(best.country)
    return f'{inner}, {country}' if inner else country


async def place_labels(
    session: AsyncSession, groups: Sequence[Sequence[int]], *, towns: bool
) -> list[str | None]:
    """The place label of each group of photo keys: one read per chunk of photos, never per group. Without
    ``towns`` a label names a first-level region or a country, whatever the photos' places still hold."""
    flat = [(p, g) for g, keys in enumerate(groups) for p in keys]
    counts: dict[int, list[repo.PlaceCount]] = defaultdict(list)
    for start in range(0, len(flat), PLACE_CHUNK):
        part = flat[start : start + PLACE_CHUNK]
        for c in await repo.place_counts(session, [p for p, _g in part], [g for _p, g in part]):
            counts[c.group].append(c)
    pairs = sorted({(c.country, c.admin1) for cs in counts.values() for c in cs if c.admin1})
    names = await library_place_reads.admin1_names(session, pairs)
    return [
        _label(found if towns else _without_towns(found), names)
        for found in (counts.get(g, []) for g in range(len(groups)))
    ]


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
        if not serves_towns(policy):
            # a kept entity with no group is not written again, so its old label would stay
            await repo.clear_labels(session, sorted(spared))
        trip_of = _trip_of(seg.trips, keys[TRIP], len(seg.events))
        rows = [
            _event_row(keys[EVENT][i], e, labels[i], trip_of[i], analyser_id)
            for i, e in enumerate(seg.events)
        ] + [
            _trip_row(k, t, labels[len(seg.events) + i], analyser_id)
            for i, (k, t) in enumerate(zip(keys[TRIP], seg.trips, strict=True))
        ]
        # trips first: an event's ``parent_trip_key`` names a trip row
        rows.sort(key=lambda r: r['parent_trip_key'] is not None)
        await repo.write_details(session, project, rows, policy)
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
    key: int, e: Segment, label: str | None, trip: int | None, analyser_id: int
) -> dict[str, Any]:
    return {
        'entity_key': key,
        'start_local': e.start_local,
        'end_local': e.end_local,
        'photo_count': len(e.photo_keys),
        **_centre(e.centre),
        'place_label': label,
        'away_from_home': e.away_from_home,
        'away_evidence': e.away_evidence,
        'parent_trip_key': trip,
        'segmenter_version': SEGMENTER_VERSION,
        'analyser_id': analyser_id,
    }


def _trip_row(key: int, t: TripSpan, label: str | None, analyser_id: int) -> dict[str, Any]:
    return {
        'entity_key': key,
        'start_local': t.start_local,
        'end_local': t.end_local,
        'photo_count': len(t.photo_keys),
        **_centre(t.centre),
        'place_label': label,
        'away_from_home': True,
        'away_evidence': t.away_evidence,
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
    home: HomeModel | None,
    interpolation: Interpolation | None = None,
    extra_keys: Sequence[int] = (),
) -> dict[str, int]:
    """Segment one window and write it; the counts of ``photos``, ``events``, ``trips`` and
    ``edges``. ``extra_keys`` are photos with no time that the ledger closes with the window."""
    stored, shots, before, pinned = await _read_window(project, analyser_id, window)
    seg = await asyncio.to_thread(
        segment, shots, policy=policy, home=home, interpolation=interpolation
    )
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
        interpolation=interpolation,
    )
    groups = [e.photo_keys for e in seg.events] + [t.photo_keys for t in seg.trips]
    labels: list[str | None] = [None] * len(groups)
    if serves_places(policy) and groups:
        async with async_session_factory()() as session, project_tx(session, project):
            labels = await place_labels(session, groups, towns=serves_towns(policy))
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


def _home_place_key(setting: str | None, homes: Sequence[PlaceFact]) -> str | None:
    """The place key home is in: the person's ``home_place``, else the gazetteer place of the residence that
    started last."""
    if setting is not None:
        return setting
    residences = sorted(
        (p for p in homes if p.kind == HOME and p.within is not None),
        key=lambda p: p.active_from or dt.date.min,
    )
    return residences[-1].within if residences else None


async def _home_country(
    session: AsyncSession, setting: str | None, homes: Sequence[PlaceFact]
) -> str | None:
    """The country of home. A place key of a country or region names it; a town's key does not, so the town's
    country is read from the data set (``None`` for a town the data set lacks)."""
    key = _home_place_key(setting, homes)
    if key is None:
        return None
    parsed = parse_place_key(key)
    if parsed.level != 'locality':
        return parsed.country
    return await repo.town_country(session, parsed.geonames_id or 0)


async def home_model(session: AsyncSession, project: uuid.UUID, policy: str) -> HomeModel | None:
    """The home the events are cut with: the residences the graph's places stage stored (a human ``home_place``
    already won there), the library's time zone and the home country. ``None`` under ``drop``: no position is
    kept, so no event is away. While the graph holds no residence the model has none, so only the camera's clock
    can say an event is away; the places stage finds the residences, and the events are cut again when they change
    (:mod:`~src.services.library.graph.home_cut`)."""
    if policy == 'drop':
        return None
    values = await library_settings.read_values(session, project)
    homes = [s.fact for s in await graph_entities.frequent_places(session, project)]
    return home_model_of(
        homes, values.time_zone, await _home_country(session, values.home_place, homes)
    )


async def _start_graph(ctx: JobContext, project: uuid.UUID) -> None:
    """Build the graph after a run that changed events or trips: the places and holidays stages read them. A graph
    build already in flight is not an error (the nightly build, or the one that asked for this run, reads the result
    when it next runs)."""
    await start_job_or_busy(
        project,
        GRAPH_JOB,
        f'{GRAPH_JOB}:events:{ctx.job_id}',
        params={'scope': 'full'},
        requested_by=REQUESTER,
        parent_job_id=ctx.job_id,
    )


def _full_window() -> Window:
    return Window(repo.LOCAL_MIN, repo.LOCAL_MAX)


async def _cut_again(project: uuid.UUID, cut: event_places.CutState) -> None:
    """After a whole build under a tightened policy: the stored memories and calendar matches lose the place, and
    the cut is recorded when it is final (else the events tick starts another once the purge and the place job are
    done)."""
    await retitle.forget_places(project)
    await calendar_matching.forget_places(project)
    if cut.settled:
        async with async_session_factory()() as session, project_tx(session, project):
            await event_places.record_cut(session, project, cut)


async def run_events_job(ctx: JobContext) -> dict[str, Any]:
    """``library_events_build``: ``scope`` ``full`` re-segments the whole library; ``incremental``
    takes the photos the ledger lists, :data:`BATCH` at a time, with the window each spans. A run that changed
    the events' photos starts the graph build."""
    scope = str(ctx.params.get('scope', 'incremental'))
    totals = {'photos': 0, 'events': 0, 'trips': 0, 'edges': 0, 'pinned_kept': 0, 'windows': 0}
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            cut = await event_places.cut_state(session, project)
            policy = cut.policy
            analyser_id, rule = await current_analyser(session, project)
            home = await home_model(session, project, policy)
            cut_with = await home_cut.stored_fingerprint(session, project)
        if scope == 'full':
            counts = await build_window(
                project, analyser_id, _full_window(), policy=policy, home=home, interpolation=rule
            )
            await _every_photo_closed(project, analyser_id)
            async with async_session_factory()() as session, project_tx(session, project):
                await home_cut.record_cut(session, project, cut_with)
            if cut.stale:
                await _cut_again(project, cut)
            _add(totals, counts)
        else:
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
                    project,
                    analyser_id,
                    window,
                    policy=policy,
                    home=home,
                    interpolation=rule,
                    extra_keys=keys,
                )
                _add(totals, counts)
                await ctx.progress(totals['photos'], None, 'events', totals)
        if totals['edges'] and not ctx.cancelled():
            await _start_graph(ctx, project)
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
