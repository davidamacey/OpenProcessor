"""The memories build as a job: ``library_memories_build``, started by the nightly tick and by
``POST {L}/memories/build``.

Both do nothing while the library setting ``memories_enabled`` is off (the tick starts no job, the route
refuses with 409 ``memories_disabled``, and a job that starts anyway returns at once). The build is sliced
per memory kind: each slice commits whole memories, so a job that is killed or paused (``ctx.cancelled()``)
and started again finds what it made already stored, matched by subject, and goes on with the next.

After the slices, a build that saw every slice it was asked for to the end cleans the catalogue
(:mod:`~src.services.library.memories.cleanup`) for those kinds only. A stopped or cancelled build cleans
nothing: it does not know tonight's candidates.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.db.session import async_session_factory, project_tx
from src.domain import memories_job_words as words
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import settings as library_settings
from src.services.library.meanings import document
from src.services.library.memories.builder import KindResult, build_kind
from src.services.library.memories.candidates import PRODUCERS
from src.services.library.memories.cleanup import clean_memories
from src.services.library.memories.look import look_model
from src.services.library.memories.profile import load_profile
from src.services.library.memories.ranking import start_after_pick
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_create import MemoryKind
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_memories_build'
JOB_LABEL: Final = 'Make memories'
MAX_REMOVED_LISTED: Final = 500
"""The most removed memories the job's result names; ``cleaned`` counts every one."""


async def memories_enabled(session: AsyncSession, project: uuid.UUID) -> bool:
    """The library setting ``memories_enabled`` (the session is not inside ``project_tx``)."""
    async with project_tx(session, project):
        return (await library_settings.read_values(session, project)).memories_enabled


async def start_build(
    session: AsyncSession, project: uuid.UUID, kinds: list[MemoryKind] | None
) -> str:
    """Queue the build for ``kinds`` (all the producers' kinds when ``None``); the job id.

    Raises:
        RequestRejectedError: 409 ``memories_disabled`` while the library's memories are off, 409
            ``job_busy`` while a build runs, 422 for a kind no producer makes.
    """
    if not await memories_enabled(session, project):
        raise rejection(
            409, 'memories_disabled', 'memories are switched off in the library settings'
        )
    known = [kind for kind, _producer in PRODUCERS]
    unknown = sorted(set(kinds or ()) - set(known))
    if unknown:
        raise rejection(
            422, 'validation_failed', f'no memories are built for the kind {unknown[0]}'
        )
    started = await start_job(
        session, JOB_KIND, project, params={'kinds': kinds or known}, requested_by='api'
    )
    return str(started.job.id)


async def run_memories_job(ctx: JobContext) -> dict[str, Any]:
    """``library_memories_build``: one slice per kind in :data:`PRODUCERS` order, then the clean-up.
    Progress is ``done`` of the kinds asked (0 before the first). The result's ``outcome`` is the one word a button
    shows: ``made`` (something was made or rebuilt), ``up_to_date`` (every candidate was already made),
    ``too_few_photos`` (no kind found enough eligible photos to reach its minimum), ``paused`` (stopped between
    kinds) or ``memories_off``. The result counts what was made and rebuilt, the candidates seen, the kinds that stopped at the bound of new memories
    (``bounded``), the memories cleaned per kind (``cleaned``) and each memory removed with the reason it went
    (``removed``: ``memory_id``, ``kind`` and ``reason``, at most :data:`MAX_REMOVED_LISTED`; both left out when the
    clean-up did not run)."""
    wanted = set(ctx.params.get('kinds') or [kind for kind, _producer in PRODUCERS])
    totals: dict[str, Any] = {
        'created': 0,
        'rebuilt': 0,
        'candidates': 0,
        'kinds': [],
        'bounded': [],
    }
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            if not await memories_enabled(session, project):
                return {
                    **totals,
                    'skipped': 'memories_disabled',
                    'outcome': 'memories_off',
                    'sentence': words.MEMORIES_OFF,
                }
        loaded = await document.load_set()
        look = await look_model()
        slices = [(kind, producer) for kind, producer in PRODUCERS if kind in wanted]
        results: list[KindResult] = []
        await ctx.progress(0, len(slices), 'memories', totals, force=True)
        for done, (kind, producer) in enumerate(slices):
            if ctx.cancelled():
                break
            result: KindResult = await build_kind(
                project,
                kind,
                producer,
                loaded=loaded,
                now=dt.datetime.now(dt.UTC),
                cancelled=ctx.cancelled,
                look=look,
            )
            totals['created'] += result.created
            totals['rebuilt'] += result.rebuilt
            totals['candidates'] += result.candidates
            totals['kinds'].append(kind)
            if result.bounded:
                totals['bounded'].append(kind)
            results.append(result)
            await ctx.progress(done + 1, len(slices), 'memories', totals)
        if len(results) == len(slices) and all(r.finished for r in results) and not ctx.cancelled():
            cleaned = await clean_memories(
                project,
                [r.kind for r in results],
                [s for r in results for s in r.present],
                retired={key: why for r in results for key, why in r.retired.items()},
                now=dt.datetime.now(dt.UTC),
            )
            totals['cleaned'] = cleaned.counts
            totals['removed'] = [
                {'memory_id': str(r.memory_id), 'kind': r.kind, 'reason': r.reason}
                for r in cleaned.removed[:MAX_REMOVED_LISTED]
            ]
        totals['outcome'] = _outcome(totals, finished=len(results) == len(slices))
        totals['sentence'] = await _sentence(totals, project)
    return totals


def _outcome(totals: dict[str, Any], *, finished: bool) -> str:
    if not finished:
        return 'paused'
    if totals['created'] or totals['rebuilt']:
        return 'made'
    return 'up_to_date' if totals['candidates'] else 'too_few_photos'


async def _sentence(totals: dict[str, Any], project: uuid.UUID) -> str:
    """The one sentence the result is shown as; for too few photos the minimum is the library's own profile's."""
    match totals['outcome']:
        case 'made':
            return words.made(totals['created'], totals['rebuilt'])
        case 'up_to_date':
            return words.UP_TO_DATE
        case 'paused':
            return words.PAUSED
    async with async_session_factory()() as session, project_tx(session, project):
        profile = await load_profile(session, project)
    return words.too_few_photos(words.fewest_photos(profile.minimums))


async def fit_after_pick(ctx: JobContext, result: dict[str, Any]) -> bool:
    """Queue the ranking's fit after the nightly pick when the person's saved and dismissed memories grew by
    ten since the last fit: not after a paused build, nor one that did nothing because the library's memories
    are off."""
    if ctx.cancelled() or result.get('skipped') or ctx.project_id is None or not ctx.project_slug:
        return False
    async with bound_job_project(ctx) as project, async_session_factory()() as session:
        return await start_after_pick(session, project, ctx.project_slug)
