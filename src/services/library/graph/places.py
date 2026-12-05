"""The stage ``places`` of the graph build (``knowledge_graph_plan.md`` sections 7.1 and 7.2).

It writes the place entities (gazetteer places by place key, frequent places carried over by position), their
details, and the relations ``at`` (event to place or frequent place, from the location ladder) and ``within`` (place to
place). Home, work and the other frequent places are found from the located photos grouped by local day and 100 m cell,
clustered with scikit-learn's DBSCAN (haversine metric, ball tree, ``eps`` in radians:
https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html; the haversine metric takes ``(lat, lon)``
in radians, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.haversine_distances.html).

When the home model (the residences and their ranges) differs from the one the events were last cut with
(:mod:`~src.services.library.graph.home_cut`), the stage starts
``library_events_build`` with the scope ``full`` through the existing job, so the trips are cut again with the new home.
Under the location policy ``drop`` the stage writes nothing and removes what it wrote.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from src.db.repos import (
    graph_entities,
    graph_reads,
    graph_relations,
    library_events,
    library_place_reads,
)
from src.db.repos.entities import lock_entities
from src.db.session import async_session_factory, project_tx
from src.domain import graph_places as gp
from src.domain.country_names import country_name
from src.domain.graph_model import Relation, StageResult
from src.domain.location_policy import COARSE_DECIMALS
from src.domain.place_keys import parse_place_key
from src.services.curation.location_policy_store import read_location_policy
from src.services.library import settings as library_settings
from src.services.library.graph import home_cut
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.graph_places import Point
    from src.services.library.graph.stages import StageContext

logger = logging.getLogger(__name__)

PLACES_VERSION: Final = '1'
CHUNK: Final = 2_000
"""Events per read and per transaction."""
STORED_PAGE: Final = 5_000
"""Source keys per page when the stored ``within`` rows are read."""
AT: Final = 'at'
WITHIN: Final = 'within'
EVENTS_JOB: Final = 'library_events_build'
_FREQUENT_NAMES: Final = {gp.HOME: 'Home', gp.WORK: 'Work', gp.FREQUENT: 'Frequent place'}
_STAGE_ZERO: Final = StageResult(0, 0, 0)


def _add(total: StageResult, more: StageResult) -> StageResult:
    return StageResult(
        total.written + more.written,
        total.deleted + more.deleted,
        total.unchanged + more.unchanged,
    )


def _rules(ctx: StageContext) -> gp.PlaceRules:
    p = ctx.profile
    return gp.PlaceRules(
        p.frequent_min_days,
        p.frequent_min_span_days,
        p.home_min_days,
        p.home_min_span_days,
        p.interpolate_hours,
        p.interpolate_km,
    )


def _labels(positions: list[Point]) -> dict[Point, int]:
    """DBSCAN labels of the cell positions: ``eps`` 0.6 km in radians, every cell its own core (``min_samples`` 1),
    so there is no noise and a lone cell is a cluster of one."""
    if not positions:
        return {}
    import numpy as np  # scikit-learn and numpy are needed by this stage only
    from sklearn.cluster import DBSCAN  # imported where used: the stage runs in a job

    model = DBSCAN(
        eps=gp.EPS_RADIANS, min_samples=1, metric='haversine', algorithm='ball_tree'
    ).fit(np.radians(np.asarray(positions, dtype=float)))
    return {p: int(label) for p, label in zip(positions, model.labels_, strict=True)}


def _rounded(point: Point, decimals: int | None) -> Point:
    return point if decimals is None else (round(point[0], decimals), round(point[1], decimals))


async def _setting(
    session: AsyncSession, project: uuid.UUID, key: str | None, decimals: int | None
) -> gp.HomeSetting | None:
    """The human ``home_place`` as a setting for the plan: the place's centre (a town's own position, else the mean
    position of the library's photos in the area) and, for a country or region, its country."""
    if key is None:
        return None
    parsed = parse_place_key(key)
    if parsed.level == 'locality':
        centre = await library_events.town_centre(session, parsed.geonames_id or 0)
    else:
        centre = await library_events.area_centre(
            session, project, parsed.country or '', parsed.admin1
        )
    return gp.HomeSetting(
        key, None if centre is None else _rounded(centre, decimals), parsed.country
    )


async def _names(session: AsyncSession, keys: Sequence[str]) -> dict[str, str | None]:
    """The machine name of each place key: a town's, a region's or a country's name (``None`` when unknown)."""
    parsed = {k: parse_place_key(k) for k in keys}
    towns = await library_events.locality_names(
        session, [p.geonames_id for p in parsed.values() if p.geonames_id is not None]
    )
    pairs = sorted(
        {
            (p.country, p.admin1)
            for p in parsed.values()
            if p.level == 'admin1' and p.country and p.admin1
        }
    )
    regions = await library_place_reads.admin1_names(session, pairs)
    names: dict[str, str | None] = {}
    for key, p in parsed.items():
        if p.level == 'locality':
            names[key] = towns.get(p.geonames_id or 0)
        elif p.level == 'admin1':
            names[key] = regions.get((p.country or '', p.admin1 or ''))
        else:
            names[key] = country_name(p.country or '')
    return names


def _details(key: int, analyser_id: int, fact: gp.PlaceFact) -> dict[str, object]:
    centre = fact.centre
    return {
        'entity_key': key,
        'analyser_id': analyser_id,
        'place_kind': fact.kind,
        'place_key': None,
        'centre_lat': centre[0],
        'centre_lon': centre[1],
        'radius_m': fact.radius_m,
        'first_seen': fact.first_seen,
        'last_seen': fact.last_seen,
        'visit_days': fact.visit_days,
        'active_from': fact.active_from,
        'active_to': fact.active_to,
        'source': fact.source,
    }


async def _remove(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], *, forget_pinned: bool
) -> frozenset[int]:
    """Delete place entities no relation needs; one a person's claim or note keeps alive stays (and, under the
    ``drop`` policy, loses its position). Returns the ones that stayed."""
    if not keys:
        return frozenset()
    await lock_entities(session, keys)
    pinned = await library_events.pinned_among(session, keys)
    await library_events.delete_entities(session, project, sorted(set(keys) - pinned))
    if forget_pinned:
        await graph_entities.forget_positions(session, project, sorted(pinned))
    return pinned


async def _frequent(
    ctx: StageContext, rules: gp.PlaceRules, decimals: int | None, home_place: str | None
) -> tuple[list[tuple[int, gp.PlaceFact]], gp.HomeSetting | None, StageResult]:
    """The frequent places of the library, made or carried over and written: ``(entity key, fact)`` of each, the
    setting and the rows written."""
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        cells = await graph_reads.located_cells(session, ctx.project)
        stored = await graph_entities.frequent_places(session, ctx.project)
        setting = await _setting(session, ctx.project, home_place, decimals)
    positions = gp.unique_positions(cells)
    labels = await asyncio.to_thread(_labels, positions)
    facts = [
        replace(f, centre=_rounded(f.centre, decimals))
        for f in gp.plan_places(gp.clusters_of(cells, labels), rules, setting)
    ]
    carried = gp.carry_over(
        [(s.entity_key, s.fact.centre) for s in stored], [f.centre for f in facts]
    )
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        fresh = [i for i in range(len(facts)) if i not in carried]
        made = await graph_entities.create_places(
            session,
            ctx.project,
            gp.FREQUENT_ENTITY,
            ctx.analyser_id,
            [(_FREQUENT_NAMES[facts[i].kind], None) for i in fresh],
        )
        keys = {**carried, **dict(zip(fresh, made, strict=True))}
        placed = [(keys[i], f) for i, f in enumerate(facts)]
        written = await graph_entities.write_place_details(
            session,
            ctx.project,
            [_details(k, ctx.analyser_id, f) for k, f in placed],
        )
        gone = sorted({s.entity_key for s in stored} - set(carried.values()))
        kept = await _remove(session, ctx.project, gone, forget_pinned=False)
        # a place a claim keeps alive, no longer found, is no home any more
        await _demote(session, ctx, [s for s in stored if s.entity_key in kept])
    return placed, setting, StageResult(written, len(gone), len(placed) - written)


async def _demote(
    session: AsyncSession, ctx: StageContext, stale: Sequence[gp.StoredPlace]
) -> None:
    """A stale frequent place that survived the removal (a person's claim keeps it) becomes a plain frequent place
    with no range, so it is never read as a residence."""
    rows = [
        _details(
            s.entity_key,
            ctx.analyser_id,
            gp.PlaceFact(
                gp.FREQUENT,
                s.fact.centre,
                s.fact.radius_m,
                s.fact.first_seen,
                s.fact.last_seen,
                s.fact.visit_days,
                None,
                None,
                gp.INFERRED,
            ),
        )
        for s in stale
    ]
    await graph_entities.write_place_details(session, ctx.project, rows)


async def _ensure_places(
    session: AsyncSession,
    ctx: StageContext,
    known: dict[str, int],
    keys: Sequence[str],
) -> None:
    """Make the gazetteer place entities for ``keys`` that do not exist yet, each with a minimal details row at
    once, so a killed run never leaves a place without its details (it would be made twice)."""
    missing = sorted(set(keys) - known.keys())
    if not missing:
        return
    names = await _names(session, missing)
    made = await graph_entities.create_places(
        session,
        ctx.project,
        gp.PLACE_ENTITY,
        ctx.analyser_id,
        [(names[k], parse_place_key(k).geonames_id) for k in missing],
    )
    await graph_entities.write_place_details(
        session,
        ctx.project,
        [
            {
                'entity_key': entity,
                'analyser_id': ctx.analyser_id,
                'place_kind': gp.kind_of_key(key),
                'place_key': key,
                'source': 'gazetteer',
            }
            for key, entity in zip(missing, made, strict=True)
        ],
    )
    known.update(zip(missing, made, strict=True))


def _at_row(fact: gp.LocationFact, dst_key: int, weight: float) -> Relation:
    return Relation(
        fact.event_key,
        AT,
        dst_key,
        weight,
        basis=fact.basis,
        n_events=1,
        n_days=1,
        n_photos=fact.photos,
        first_at=fact.start,
        last_at=fact.end,
        support=(fact.event_key,),
    )


def _at_rows(
    fact: gp.LocationFact,
    known: dict[str, int],
    circles: Sequence[tuple[int, Point, float | None]],
) -> list[Relation]:
    """The ``at`` rows of an event's location fact: the place it is at and the frequent place whose circle holds it."""
    rows: list[Relation] = []
    if fact.ids is not None and (key := fact.ids.key()) is not None:
        rows.append(_at_row(fact, known[key], fact.weight))
    inside = gp.contained_by(fact.centre, circles)
    if inside is not None:
        rows.append(_at_row(fact, inside, fact.circle_weight))
    return rows


async def _events(
    ctx: StageContext,
    rules: gp.PlaceRules,
    known: dict[str, int],
    circles: Sequence[tuple[int, Point, float | None]],
) -> tuple[gp.PlaceTally, StageResult] | None:
    """The ladder over every event, a chunk at a time; ``None`` when the job was cancelled first."""
    tally = gp.PlaceTally()
    result = _STAGE_ZERO
    after = 0
    while True:
        if ctx.cancelled():
            return None
        async with async_session_factory()() as session, project_tx(session, ctx.project):
            events = await graph_reads.event_places_chunk(session, ctx.project, after, CHUNK)
            waiting = [(e.event_key, e.start, e.end) for e in events if not e.located]
            near = await graph_reads.neighbours_in_time(
                session, ctx.project, waiting, rules.interpolate_hours
            )
            facts = [
                f for e in events if (f := gp.locate(e, near.get(e.event_key), rules)) is not None
            ]
            for fact in facts:
                tally.add(fact)
            await _ensure_places(
                session, ctx, known, sorted({k for f in facts if f.ids for k in f.ids.place_keys()})
            )
            keys = [e.event_key for e in events]
            result = _add(
                result,
                await graph_relations.write_diff(
                    session,
                    ctx.project,
                    AT,
                    ctx.analyser_id,
                    ctx.today,
                    [row for f in facts for row in _at_rows(f, known, circles)],
                    await graph_relations.touched_by_events(session, AT, keys),
                ),
            )
        if len(events) < CHUNK:
            return tally, result
        after = events[-1].event_key


async def _stored_within(session: AsyncSession, project: uuid.UUID) -> list[tuple[int, int]]:
    stored: list[tuple[int, int]] = []
    after = 0
    while page := await graph_relations.stored_chunk(session, project, WITHIN, after, STORED_PAGE):
        stored.extend(page)
        after = page[-1][0]
    return stored


async def _finish(
    ctx: StageContext,
    known: dict[str, int],
    tally: gp.PlaceTally,
    placed: Sequence[tuple[int, gp.PlaceFact]],
    decimals: int | None,
) -> StageResult:
    """Write the gazetteer places' details and ``within`` rows, and remove the places nothing is at any more."""
    inside = sorted({f.within for _k, f in placed if f.within is not None})
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        await _ensure_places(session, ctx, known, [*tally.keys(), *inside])
        facts = tally.facts(decimals)
        written = await graph_entities.write_place_details(
            session,
            ctx.project,
            [
                {
                    'entity_key': known[f.key],
                    'analyser_id': ctx.analyser_id,
                    'place_kind': f.kind,
                    'place_key': f.key,
                    'centre_lat': f.centre[0],
                    'centre_lon': f.centre[1],
                    'first_seen': f.first_seen,
                    'last_seen': f.last_seen,
                    'visit_days': f.visit_days,
                    'source': 'gazetteer',
                }
                for f in facts
            ],
        )
        wanted = [
            Relation(known[child], WITHIN, known[parent], 1.0)
            for child, parent in sorted(tally.within)
        ] + [Relation(k, WITHIN, known[f.within], 1.0) for k, f in placed if f.within is not None]
        result = await graph_relations.write_diff(
            session,
            ctx.project,
            WITHIN,
            ctx.analyser_id,
            ctx.today,
            wanted,
            await _stored_within(session, ctx.project),
        )
        used = set(tally.keys()) | set(inside)
        unused = sorted(known[k] for k in set(known) - used)
        await _remove(session, ctx.project, unused, forget_pinned=False)
    return StageResult(result.written + written, result.deleted + len(unused), result.unchanged)


async def _start_recut(ctx: StageContext, fingerprint: str) -> None:
    """Cut the events and trips again with the new home, through the events job. The events job records the home it was
    cut with (:mod:`~src.services.library.graph.home_cut`), so a start that did not happen or did not finish is made
    again by the next build; the idempotency key carries the library's day, so a start made twice in a day is one job."""
    started = await start_job_or_busy(
        ctx.project,
        EVENTS_JOB,
        f'library_events:graph_home:{ctx.project}:{fingerprint[:16]}:{ctx.today.isoformat()}',
        params={'scope': 'full'},
    )
    if not started:
        logger.warning('graph_home_recut_deferred project=%s reason=events_job_busy', ctx.project)


async def _drop(ctx: StageContext) -> StageResult:
    """Under the ``drop`` policy: no ``at`` and ``within`` row, no place entity (one a person's claim keeps loses its
    position)."""
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        result = _STAGE_ZERO
        for relation in (AT, WITHIN):
            stored: list[tuple[int, int]] = []
            after = 0
            while page := await graph_relations.stored_chunk(
                session, ctx.project, relation, after, STORED_PAGE
            ):
                stored.extend(page)
                after = page[-1][0]
            result = _add(
                result,
                await graph_relations.write_diff(
                    session, ctx.project, relation, ctx.analyser_id, ctx.today, [], stored
                ),
            )
        places = list((await graph_entities.place_entities(session, ctx.project)).values())
        frequent = [
            s.entity_key for s in await graph_entities.frequent_places(session, ctx.project)
        ]
        await _remove(session, ctx.project, [*places, *frequent], forget_pinned=True)
    return StageResult(result.written, result.deleted + len(places) + len(frequent), 0)


async def places(ctx: StageContext) -> StageResult:
    """``at``, ``within`` and the place entities, and the re-cut of the events when the home changed."""
    policy, _revision = await read_location_policy(fresh=True)
    if policy == 'drop':
        return await _drop(ctx)
    decimals = COARSE_DECIMALS if policy == 'store_coarse' else None
    rules = _rules(ctx)
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        values = await library_settings.read_values(session, ctx.project)
    placed, setting, result = await _frequent(ctx, rules, decimals, values.home_place)
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        known = await graph_entities.place_entities(session, ctx.project)
    circles = [(k, f.centre, f.radius_m) for k, f in placed]
    done = await _events(ctx, rules, known, circles)
    if done is None:
        return result
    tally, at_result = done
    result = _add(_add(result, at_result), await _finish(ctx, known, tally, placed, decimals))
    facts = [f for _k, f in placed]
    now = gp.home_model(facts, values.time_zone, gp.home_country(facts, setting)).fingerprint()
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        cut = await home_cut.cut_fingerprint(session, ctx.project)
    if now != cut:
        await _start_recut(ctx, now)
    return result
