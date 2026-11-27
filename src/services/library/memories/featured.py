"""Featured photos: six a day from earlier years, and the strip that serves them.

``library_featured_build`` (started at the end of the nightly memories build) picks the day's photos
and writes them to ``featured_log``: eligible photos (the one function of
:mod:`~src.services.library.memories.eligibility`) taken before this year, none shown in the last
90 days, chosen by their quality and their difference from each other (the same greedy maximal
marginal relevance the memories use). ``GET {L}/featured`` reads today's rows and applies the
eligibility again, so a rule added after the build removes a photo at once. Nothing opens a picture.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    featured_reads as reads,
    library_memory_reads as eligible_reads,
    photo_exposure,
)
from src.db.repos.photo_locks import lock_photos
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.memory_selection import mmr_pick
from src.schemas.curation.library_create import Featured, FeaturedPhoto
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query, settings as library_settings
from src.services.library.memories import shots
from src.services.library.memories.builder import load_profile
from src.services.library.memories.eligibility import eligibility
from src.services.library.tiles import keyed_tiles_for


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_featured_build'
JOB_LABEL: Final = 'Pick featured photos'
PER_DAY: Final = 6
"""Photos featured in a day."""
NOT_AGAIN_DAYS: Final = 90
"""A photo shown on any of the last this-many days is not picked again."""
CANDIDATES: Final = 1_500
"""The newest eligible photos of earlier years a day's picks are chosen from."""


async def today_of(project: uuid.UUID) -> dt.date:
    """The library's day (its time zone's date), for a job that holds no session."""
    async with async_session_factory()() as session:
        return await library_settings.local_today(session, project)


async def build_day(project: uuid.UUID, day: dt.date) -> int:
    """Pick and record the photos of ``day``; how many were recorded (0 when the day was already picked,
    or no eligible photo of an earlier year is left that was not shown in the last 90 days).

    A day is picked once: a second run finds its rows and writes nothing, so a repeat or a resumed job
    never changes what a person already saw.
    """
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        if await reads.photos_of_day(session, project, day):
            return 0
        profile = await load_profile(session, project)
        recent = await reads.recent_photos(
            session, project, day - dt.timedelta(days=NOT_AGAIN_DAYS), day
        )
        found = await reads.candidate_photos(
            session,
            project,
            dt.datetime.combine(dt.date(day.year, 1, 1), dt.time.min),
            e.where,
            e.params,
            CANDIDATES + len(recent),
        )
        keys = [k for k in found if k not in recent][:CANDIDATES]
        pool = await shots.shots_of(session, project, keys, e, profile)
        picked = [s.photo_key for s in mmr_pick(pool.shots, PER_DAY, profile.selection.diversity)]
    if not picked:
        return 0
    async with async_session_factory()() as session, project_tx(session, project):
        held = await lock_photos(session, picked)
        added = await reads.add_picks(session, project, day, held)
        if added:
            await photo_exposure.mark_shown(session, project, held, dt.datetime.now(dt.UTC))
        return added


async def run_featured_job(ctx: JobContext) -> dict[str, Any]:
    """``library_featured_build``: today's six photos."""
    async with bound_job_project(ctx) as project:
        day = await today_of(project)
        picked = await build_day(project, day)
    return {'day': day.isoformat(), 'picked': picked}


async def start_for_day(project: uuid.UUID, slug: str, day: dt.date) -> bool:
    """Queue the day's job once (the key carries the day); ``False`` while one runs."""
    async with async_session_factory()() as session:
        try:
            await start_job(
                session,
                JOB_KIND,
                project,
                params={},
                idempotency_key=f'library_featured:{slug}:{day.isoformat()}',
            )
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
                return False
            raise
    return True


async def start_after_build(ctx: JobContext, result: Mapping[str, Any]) -> None:
    """Queue today's featured photos when the nightly (or asked-for) memories build ran to its end: not
    after a paused build, nor one that did nothing because the library's memories are off."""
    if ctx.cancelled() or result.get('skipped') or ctx.project_id is None or not ctx.project_slug:
        return
    await start_for_day(ctx.project_id, ctx.project_slug, await today_of(ctx.project_id))


def _years_ago(day: dt.date, taken_local: str | None) -> int | None:
    if taken_local is None:
        return None
    return day.year - dt.datetime.fromisoformat(taken_local).year


async def get_featured(
    session: AsyncSession, project: uuid.UUID, day: dt.date | None = None
) -> Featured:
    """The photos featured today that the library's rules let a created output show now.

    The strip is a photo list, so it keeps what ``query.build`` keeps for every other list (the view and
    exclusion clauses, in one place) and, besides, what a memory may hold (the eligibility conjuncts)."""
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
        view = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    day = day or scope.today
    if day is None:
        msg = 'the library scope carries no day'
        raise ValueError(msg)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        keys = await reads.photos_of_day(session, project, day)
        shown = await eligible_reads.eligible_among(
            session, project, keys, [*view.where, *e.where], {**view.params, **e.params}
        )
        tiles = await keyed_tiles_for(session, scope, [k for k in keys if k in shown])
    photos = []
    for _key, tile in tiles:
        years = _years_ago(day, tile.taken_local)
        if years is not None:
            photos.append(FeaturedPhoto(**tile.model_dump(), years_ago=years))
    return Featured(photos=photos)
