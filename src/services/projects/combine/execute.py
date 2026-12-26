"""The combine job body (projects plan section 6): registry, one operation per source, the pages of
each source copied into the target with a durable checkpoint per page, the holdout record, then
the result. The target project's own status (``building`` -> ``active`` or ``failed``) is the
caller's (:func:`~src.services.projects.lifecycle.finish_building`), handed in as ``settle`` and
awaited BEFORE the job's terminal status is written, so a job never reads done while its target is
still ``building``.

The job runs in the target's scope (``jobs.project_id`` is the target); a source is read only in
its own read-only transaction (:func:`~src.services.projects.combine.source.read_page`). Resume
re-reads the persisted plan (the job parameters and the run's ``class_mapping``), never the
sources' current classes, so a resumed run copies what the preview showed (a source's registry is
read only to tell what a stored, older class name means now); the cursor is the job
checkpoint: the last photo key read per source, the claims written per source and the counters so
far. A page written whose checkpoint was lost is read again and writes nothing twice (D12).
"""

from __future__ import annotations

import dataclasses
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.env import env_int
from src.config.project_context import bind_project
from src.core.logging import get_logger
from src.db.repos.fold_load import load_registry
from src.db.repos.records import get_label_operation, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.services.classes.registry import get_class_registry
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.curation.next_steps import recluster_items
from src.services.curation.plate_text_gate import texts_admitted
from src.services.projects.combine import holdout, record_copy, region_seed, source_hold
from src.services.projects.combine.mapping import CombineMapping
from src.services.projects.combine.models import CombineRequest
from src.services.projects.combine.source import LEFT_OUT_BY_RULES, read_page
from src.services.projects.combine.spaces import plan_space_copy
from src.services.record.human import open_operation
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from src.config.projects import ProjectRecord
    from src.domain.results import RegistrySnapshot
    from src.services.projects.combine.plan import Analysis
    from src.services.projects.combine.selection import SendSelection
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)


class LeaseLostError(Exception):
    """The job lost its lease (another worker owns it now): stop without writing."""


class SettleError(Exception):
    """The target could not leave ``building`` after a complete copy."""


@dataclass
class Plan:
    """What a job runs: persisted at start, reloaded on resume."""

    request: CombineRequest
    mapping: CombineMapping
    images_total: int
    selection: SendSelection | None = None
    """A send's photo keys; ``None`` for a combine of whole projects."""


def plan_documents(analysis: Analysis, preview_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(job params, run class_mapping document)`` of a previewed combine."""
    params = {**analysis.request.model_dump(mode='json'), 'preview_sha': preview_sha}
    return params, mapping_document(analysis.mapping, sum(s.images for s in analysis.stats))


def mapping_document(mapping: CombineMapping, images_total: int) -> dict[str, Any]:
    """The run's ``class_mapping`` document: the previewed plan a resume reads back."""
    return {
        'target_classes': mapping.target_classes,
        'per_source': {
            slug: {name: {'kind': t.kind, 'class_name': t.class_name} for name, t in table.items()}
            for slug, table in mapping.per_source.items()
        },
        'images_total': images_total,
    }


def load_plan(
    params: Mapping[str, Any],
    document: Mapping[str, Any],
    selection: SendSelection | None = None,
) -> Plan:
    raw = dict(params)
    raw.pop('preview_sha', None)
    request = CombineRequest.model_validate(raw)
    mapping = CombineMapping(
        target_classes=list(document['target_classes']),
        per_source={
            slug: {
                name: MapTarget(kind=row['kind'], class_name=row.get('class_name'))
                for name, row in table.items()
            }
            for slug, table in document['per_source'].items()
        },
    )
    return Plan(request, mapping, int(document.get('images_total') or 0), selection)


async def build_target_registry(target: ProjectRecord, names: list[str]) -> dict[str, int]:
    """Create the target's classes in order (a name already there keeps its
    id, so a resume is a no-op) and return ``name -> class_id``."""
    ids: dict[str, int] = {}
    with bind_project(target):
        registry = get_class_registry()
        for name in names:
            ids[name], _created = await registry.ensure_class(name)
    return ids


def page_size() -> int:
    """Photos per page (``OP_COMBINE_PAGE_SIZE``): the unit a resume redoes."""
    return env_int('OP_COMBINE_PAGE_SIZE', 200, minimum=1)


def check_lease(ctx: JobContext) -> None:
    if ctx.lost():
        raise LeaseLostError(str(ctx.job_id))


async def _open_operations(
    target: ProjectRecord, sources: list[ProjectRecord], job_id: uuid.UUID
) -> tuple[uuid.UUID, ...]:
    """One operation per source (D8); one that exists (a resume) is kept as it is."""
    assert target.id is not None
    ops = tuple(record_copy.source_op_id(job_id, n) for n in range(len(sources)))
    async with async_session_factory()() as session, project_tx(session, target.id):
        for n, (op_id, source) in enumerate(zip(ops, sources, strict=True)):
            if await get_label_operation(session, target.id, op_id) is None:
                await open_operation(
                    session,
                    target.id,
                    kind=record_copy.OPERATION_KIND,
                    created_by='combine',
                    params={'job_id': str(job_id), 'source': source.slug, 'index': n},
                    op_id=op_id,
                )
    return ops


async def _close_operation(
    target: ProjectRecord, op_id: uuid.UUID, job_id: uuid.UUID, source: ProjectRecord, claims: int
) -> None:
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        await save_label_operation(
            session,
            target.id,
            op_id,
            status='written',
            params={
                'job_id': str(job_id),
                'source': source.slug,
                'claims': claims,
                'finished_at': now_iso(),
            },
        )


async def run_combine(
    ctx: JobContext,
    *,
    plan: Plan,
    sources: list[ProjectRecord],
    target: ProjectRecord,
    settle: Callable[[bool], Awaitable[None]],
    location_policy: str,
) -> dict[str, Any] | None:
    """Run (or resume) one combine; the result is ``{report, next_steps}``.

    ``location_policy`` is the target's: a copied photo keeps a position only as far as it allows.
    ``settle(ok)`` moves the target out of ``building`` and runs before the job ends. A failure
    settles the target as failed and re-raises, so the wrapper records the job as ``failed``
    with the error; a cancelled run settles it failed as well (cancel is terminal) and returns
    ``None``. A run that lost its lease writes nothing more.
    """
    try:
        with bind_project(target):
            return await _run(ctx, plan, sources, target, settle, location_policy)
    except LeaseLostError:
        logger.warning('combine_lease_lost', job_id=str(ctx.job_id))
        return None
    except SettleError:
        raise
    except Exception:
        check_lease(ctx)
        await _settle_quietly(settle, False)
        raise


async def _run(
    ctx: JobContext,
    plan: Plan,
    sources: list[ProjectRecord],
    target: ProjectRecord,
    settle: Callable[[bool], Awaitable[None]],
    location_policy: str,
) -> dict[str, Any] | None:
    job_id = ctx.job_id
    await ctx.progress(0, plan.images_total, 'registry')
    ids = await build_target_registry(target, plan.mapping.target_classes)
    ops = await _open_operations(target, sources, job_id)
    page_ctx = record_copy.PageContext(
        target=target,
        job_id=job_id,
        sources=tuple(sources),
        op_ids=ops,
        mapping=plan.mapping,
        target_ids=ids,
        source_registries=await _source_registries(sources),
        vector_plan={},
        location_policy=location_policy,
        proposed_analyser=await _proposed_analyser(target, job_id),
        dedup_iou=plan.request.dedup_iou,
        holdout=plan.request.holdout,
        texts_admitted=await _target_admits_texts(target),
        region_parents=await region_seed.region_parents(),
        keep=None if plan.selection is None else plan.selection.keep,
    )
    plans = [await plan_space_copy(s, target) for s in sources]
    cancelled, counts = await _copy_all(ctx, plan, page_ctx, plans)
    if cancelled:
        await _settle_quietly(settle, False)
        return None
    return await _finish(ctx, plan, page_ctx, settle, counts)


async def _source_registries(sources: list[ProjectRecord]) -> dict[str, RegistrySnapshot]:
    found: dict[str, RegistrySnapshot] = {}
    for source in sources:
        assert source.id is not None
        async with async_session_factory()() as session, project_tx(session, source.id):
            found[source.slug] = await load_registry(session, source.id)
    return found


async def _proposed_analyser(target: ProjectRecord, job_id: uuid.UUID) -> int:
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        return await record_copy.proposed_analyser_id(session, job_id)


async def _target_admits_texts(target: ProjectRecord) -> bool:
    """The target's mode of plate text, read once for the whole job."""
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        return await texts_admitted(session, target.id)


async def _settle_quietly(settle: Callable[[bool], Awaitable[None]], ok: bool) -> None:
    try:
        await settle(ok)
    except Exception as exc:
        logger.error('combine_settle_failed', error=str(exc), exc_info=True)


def _ints(raw: Mapping[str, Any] | None) -> dict[int, int]:
    return {int(k): int(v) for k, v in (raw or {}).items()}


async def _copy_all(
    ctx: JobContext, plan: Plan, page_ctx: record_copy.PageContext, plans: list[Any]
) -> tuple[bool, Counter[str]]:
    """Every unfinished page of every source: ``(cancelled, counters)``."""
    cursor: Mapping[str, Any] = ctx.resume_from or {}
    last = _ints(cursor.get('last'))
    written = _ints(cursor.get('claims'))
    chunk = int(cursor.get('chunk', 0))
    if placing := cursor.get('placing'):  # the page a job that stopped was copying
        await source_hold.settle_placed(page_ctx.target, placing['source'], placing['photos'])
    report: Counter[str] = Counter(
        {k: v for k, v in (cursor.get('counts') or {}).items() if isinstance(v, int)}
    )
    for index, (source, record) in enumerate(
        zip(plan.request.sources, page_ctx.sources, strict=True)
    ):
        source_ctx = dataclasses.replace(page_ctx, vector_plan=plans[index])
        include = source.include.label_states
        after = last.get(index, 0)
        while True:
            check_lease(ctx)
            if ctx.cancelled():
                return True, report
            page = await read_page(
                record,
                after=after,
                limit=page_size(),
                include=include,
                with_vectors=bool(plans[index]),
                selection=plan.selection,
            )
            after = page.last_key
            before = {
                'chunk': chunk,
                'last': {str(k): v for k, v in last.items()},
                'claims': {str(k): v for k, v in written.items()},
                'counts': dict(report),
            }
            if page.n_left_out_by_rules:
                report[LEFT_OUT_BY_RULES] += page.n_left_out_by_rules
            if page.photos:
                photos = [[p.storage_key, p.content_sha256.hex()] for p in page.photos]
                placing = {'source': record.slug, 'photos': photos}
                await ctx.checkpoint({**before, 'placing': placing})
                check_lease(ctx)  # nothing is placed that the job's row does not name
                result = await record_copy.copy_page(source_ctx, index, page)
                report.update(result.counts)
                written[index] = written.get(index, 0) + result.claims
            last[index] = after
            chunk += 1
            await ctx.checkpoint(
                {
                    'chunk': chunk,
                    'last': {str(k): v for k, v in last.items()},
                    'claims': {str(k): v for k, v in written.items()},
                    'counts': dict(report),
                }
            )
            seen = (
                report['images_copied']
                + report['images_duplicate']
                + report['images_failed']
                + report[LEFT_OUT_BY_RULES]
            )
            await ctx.progress(seen, plan.images_total, 'images', dict(report))
            if page.exhausted:
                break
        await _close_operation(
            page_ctx.target, page_ctx.op_ids[index], page_ctx.job_id, record, written.get(index, 0)
        )
    return False, report


async def _finish(
    ctx: JobContext,
    plan: Plan,
    page_ctx: record_copy.PageContext,
    settle: Callable[[bool], Awaitable[None]],
    counts: Counter[str],
) -> dict[str, Any]:
    check_lease(ctx)
    seen = counts['images_copied'] + counts['images_duplicate'] + counts['images_failed']
    await ctx.progress(seen, plan.images_total, 'holdout', dict(counts), force=True)
    mode = plan.request.holdout
    extra: dict[str, Any] = {}
    if mode == 'preserve_union':
        extra = await holdout.record_union(page_ctx.target, page_ctx.op_ids, ctx.job_id)
    elif mode == 'recompute':
        extra = await holdout.recompute(page_ctx.target, ctx.job_id)
    check_lease(ctx)  # the holdout step is long; a takeover may have landed in it
    try:
        await settle(True)
    except Exception as exc:
        raise SettleError(f'could not finish the target: {exc}') from exc
    return {'report': {**counts, **extra}, 'next_steps': [recluster_items()]}


__all__ = [
    'LEFT_OUT_BY_RULES',
    'LeaseLostError',
    'Plan',
    'SettleError',
    'build_target_registry',
    'check_lease',
    'load_plan',
    'mapping_document',
    'plan_documents',
    'run_combine',
]
