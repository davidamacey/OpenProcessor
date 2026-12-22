"""The ``combine`` job as a worker runs it: load the run, bind the projects, call the body.

The job's project is the combine target, so the handler is already in the target's scope; the
sources are looked up by the slugs the run recorded. The near-duplicate pending rows and the
events of every copied photo and item are written by the page transaction itself.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any

from src.config.project_context import bind_project
from src.core.logging import get_logger
from src.db.repos import combine_runs
from src.schemas.curation.library_people import SendToProjectJobResult
from src.services.curation.location_policy_store import get_location_policy
from src.services.library.video.send_stills import send_stills
from src.services.models.model_wait import BACKOFF_CAP_S, BACKOFF_START_S, WAIT_BUDGET_S
from src.services.projects import lifecycle
from src.services.projects.combine.execute import (
    LEFT_OUT_BY_RULES,
    LeaseLostError,
    load_plan,
    run_combine,
)
from src.services.projects.combine.models import CLONE_AXES
from src.services.projects.combine.selection import SendSelection
from src.services.projects.records import record_from_row
from src.services.projects.registry import get_project_registry
from src.services.projects.store import get_row
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.config.projects import ProjectRecord
    from src.services.projects.combine.execute import Plan
    from src.services.projects.combine.selection import KeepPhotos
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)


class CombineJobError(RuntimeError):
    """The run cannot start: a project it names is gone (fail closed, nothing is written)."""


async def _lookup(slug: str) -> ProjectRecord:
    record = await get_project_registry().lookup(slug)
    if record is None:
        raise CombineJobError(f"project '{slug}' is not registered")
    return record


def _settle_for(target: ProjectRecord) -> Callable[[bool], Awaitable[None]]:
    async def settle(ok: bool) -> None:
        await lifecycle.finish_building(target, ok=ok)
        if ok:
            from src.services.events.publish import apublish_global_event

            await apublish_global_event(
                'project.created', target=target.slug, status='active', revision=target.revision
            )

    return settle


async def _build_target(slug: str, settings_from: str | None) -> None:
    """The target's directories, vector tables, cloned settings and class seed. The API claimed
    the ``building`` row but holds no ``op_vector`` credential; every step checks what exists, so
    a resume builds the same project again."""
    record = record_from_row(await get_row(slug))
    if record.status != 'building':
        return
    await lifecycle.build_project(
        record,
        clone_settings_from=settings_from,
        clone_axes=CLONE_AXES if settings_from else None,
        activate=False,
    )


async def _location_policy_of(target: ProjectRecord) -> str:
    with bind_project(target):
        return await get_location_policy()


async def _run_document(ctx: JobContext) -> dict[str, Any]:
    async with ctx.session() as session:
        document = await combine_runs.class_mapping(session, ctx.job_id)
    if document is None:
        raise CombineJobError(f'job {ctx.job_id} has no combine run')
    return dict(document)


async def run_combine_job(ctx: JobContext) -> dict[str, Any] | None:
    plan = load_plan(ctx.params, await _run_document(ctx))
    await _build_target(str(ctx.project_slug), plan.request.settings_from)
    target = await _lookup(str(ctx.project_slug))
    sources = [await _lookup(s.project) for s in plan.request.sources]
    return await run_combine(
        ctx,
        plan=plan,
        sources=sources,
        target=target,
        settle=_settle_for(target),
        location_policy=await _location_policy_of(target),
    )


SEND_PARAM_KEYS = ('send', 'target_slug', 'document')
WAIT_STAGE = 'waiting_for_target'
COMBINED = 'combined'
"""The checkpoint key of the photo copy's report: set when the still phase starts, so a resume skips the copy."""


async def _target_when_active(ctx: JobContext, slug: str) -> ProjectRecord | None:
    """The target of a part that was posted while the project was still being made by an earlier
    part: wait for it with the bounded exponential backoff of a job that waits for its models
    (:mod:`src.services.models.model_wait`, same constants and the stage ``waiting_for_target``).
    ``None`` when the job is cancelled while it waits."""
    deadline = asyncio.get_running_loop().time() + WAIT_BUDGET_S
    delay = BACKOFF_START_S
    while True:
        record = await get_project_registry().lookup(slug)
        if record is None or record.status not in ('building', 'active'):
            state = 'gone' if record is None else record.status
            raise CombineJobError(f"project '{slug}' is {state}: nothing is copied into it")
        if record.status == 'active':
            return record
        if ctx.cancelled():
            return None
        if asyncio.get_running_loop().time() >= deadline:
            raise CombineJobError(
                f"project '{slug}' was still being made after {WAIT_BUDGET_S:.0f} s"
            )
        await ctx.progress(0, None, WAIT_STAGE, force=True)
        await asyncio.sleep(delay)
        delay = min(delay * 2, BACKOFF_CAP_S)


async def run_send_job(
    ctx: JobContext, *, keep: KeepPhotos | None = None
) -> dict[str, Any] | JobResult | None:
    """The ``library_send`` job: the selected photos of the job's own project (the library), copied
    into the target through the combine's page step (ruling K5). The job's project is the library;
    the target is named by ``params['target_slug']``. A new target is built and settled here by the
    first part; an existing one is only waited for until it is active. The previewed mapping travels
    in the parameters (the job's scope is the library, which cannot read the target's combine run).
    ``keep`` reads each page's keys again when it is copied (``SendSelection.keep``); the photos it
    drops count as left out by the rules. After the photos the still phase sends the kept stills of the
    selected videos (:mod:`src.services.library.video.send_stills`), a page of them at a time, with the same
    ``keep``. The result carries the counts of ``SendToProjectJobResult``; a photo or still that
    could not be copied ends the job ``completed_with_errors``."""
    send = dataclasses.replace(SendSelection.from_params(ctx.params['send']), keep=keep)
    params = {k: v for k, v in ctx.params.items() if k not in SEND_PARAM_KEYS}
    plan = load_plan(params, ctx.params['document'], send)
    library = await _lookup(str(ctx.project_slug))
    slug = str(ctx.params['target_slug'])
    if send.existing_target:
        waited = await _target_when_active(ctx, slug)
        if waited is None:
            return None
        target = waited
    else:
        target = await _made_active(slug)
    report = await _copied_photos(ctx, plan, library, target)
    if report is None:
        return None
    try:
        stills = await send_stills(
            ctx, library=library, target=target, send=send, carry={COMBINED: report}
        )
    except LeaseLostError:
        logger.warning('send_stills_lease_lost', job_id=str(ctx.job_id))
        return None
    if ctx.cancelled():
        return None
    result = SendToProjectJobResult(
        n_photos_copied=report.get('images_copied', 0),
        n_photos_failed=report.get('images_failed', 0),
        n_items_copied=report.get('items_copied', 0),
        n_classes_copied=len(plan.mapping.target_classes),
        n_left_out_by_rules=send.n_left_out_by_rules
        + report.get(LEFT_OUT_BY_RULES, 0)
        + len(stills.left_out),
        n_video_stills_copied=stills.stills,
        n_still_items_copied=stills.items,
        n_video_stills_failed=stills.failed,
    )
    if result.n_photos_failed or result.n_video_stills_failed:
        return JobResult(result.model_dump(), with_errors=True)
    return result.model_dump()


async def _copied_photos(
    ctx: JobContext, plan: Plan, library: ProjectRecord, target: ProjectRecord
) -> dict[str, int] | None:
    """The report of the photo copy: run now, or, for a job resumed in its still phase, the report that phase's
    checkpoint carries (the photos are copied already). ``None`` when the copy was cancelled or lost its lease."""
    resumed = ctx.resume_from
    if isinstance(resumed, dict) and COMBINED in resumed:
        return {k: int(v) for k, v in resumed[COMBINED].items()}
    outcome = await run_combine(
        ctx,
        plan=plan,
        sources=[library],
        target=target,
        settle=_keep_target,
        location_policy=await _location_policy_of(target),
    )
    if outcome is None:
        return None
    return {k: int(v) for k, v in outcome['report'].items()}


async def _made_active(slug: str) -> ProjectRecord:
    """Build the project this send's request claimed and activate it BEFORE the copy, so the later
    parts that wait for it can start. A resume finds it active and builds nothing."""
    await _build_target(slug, None)
    target = await _lookup(slug)
    if target.status == 'building':
        await _settle_for(target)(True)
        target = await _lookup(slug)
    if target.status != 'active':
        # a retried send, or one whose project the sweep settled: nothing is copied into it
        raise CombineJobError(f"project '{slug}' is {target.status}: nothing is copied into it")
    return target


async def _keep_target(ok: bool) -> None:
    """A send never settles its target after the copy: it is active already, and a copy that fails
    leaves the photos it wrote (the next send skips them by content)."""
