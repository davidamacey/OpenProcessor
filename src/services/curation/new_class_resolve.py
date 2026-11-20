"""New-class flags and proposals on the record: ``POST /crops/flag_new_class`` and the write half of
``POST /review/new_class_proposals/resolve``.

A flag is one ``needs_new_class`` claim per item, written as one ``flag_new_class`` operation. A resolve
is one operation of ``class_set`` claims (via ``resolve``): up to ``OP_BATCH_SYNC_MAX`` ids are written
by the request itself (:func:`resolve_items`); a larger one is a ``review_resolve_batch`` job that runs
:func:`run_resolve_job` over the ids in ``job_items``, a page of
:data:`~src.services.record.human.CHUNK` per transaction (:func:`~src.services.record.human.write_page`).
The proposal is re-checked on the folded item under its lock (:func:`is_open_proposal`), so an item that
someone resolved, dismissed or excluded in the meantime is skipped, never overwritten. The ids a term
matches are read from the record (:func:`pending_proposal_ids`).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.queries.item_filter import item_filter_sql, visibility_clauses
from src.db.repos import job_items
from src.db.repos.item_reads import resolve_scope
from src.db.repos.records import new_label_operation_id, save_label_operation
from src.db.repos.selection_reads import proposal_crop_ids
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.ingest_class_sources import HUMAN_CLASS_SOURCE
from src.domain.item_filter import ItemFilter
from src.services.curation.new_class_terms import PROPOSAL_TAB
from src.services.jobs.service import start_job
from src.services.record.human import CHUNK, Act, open_operation, run_act, write_page
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.domain.fold_state import ItemState
    from src.services.record.human import Builder, BuilderFor, Seen
    from src.tasks.runtime.context import JobContext

KIND = 'review_resolve_batch'
RESOLVE_WRITER = 'human:resolve_new_class'
FLAG_WRITER = 'human:flag_new_class'


async def pending_proposal_ids(
    session: AsyncSession, project_id: uuid.UUID, label: str, *, limit: int
) -> list[str]:
    """Up to ``limit`` crop ids of the new-class queue (never the hold-out, an excluded or a
    dismissed item) whose open proposal is ``label``, read from the record in one statement."""
    f = ItemFilter(review_tab=PROPOSAL_TAB)
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        where = item_filter_sql(
            f, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
        )
        return await proposal_crop_ids(session, project_id, where, label, limit=limit)


@dataclass
class ResolveOutcome:
    """What a resolve did, per crop id: ``skipped`` holds the ids that were no longer an open
    proposal for the label or no longer name an item."""

    updated_ids: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FlagResult:
    flagged: list[str]
    """Wire ids of the items flagged."""
    missing: list[str]
    """Wire ids that no longer name an item."""


def flag_builder(note: str | None, op_id: str) -> Builder:
    """Flagging an already flagged item writes again, so the note and the time are the newest."""

    def build(seen: Seen) -> Act:
        return Act(claims=claim_builders.flag_new_class(seen.view, note=note, op_id=op_id))

    return build


async def flag_items(crop_ids: Sequence[str], *, note: str | None) -> FlagResult:
    """Queue the items for a curator to give them a class that does not exist yet."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return flag_builder(note, op_id)

    done = await run_act(
        current_project_id(),
        crop_ids,
        kind='flag_new_class',
        created_by=FLAG_WRITER,
        params={'selected': len(crop_ids), 'note': note},
        build_for=build_for,
    )
    return FlagResult(list(done.written), list(done.missing))


def is_open_proposal(state: ItemState, label: str) -> bool:
    """The rule of the review queue's selection, on a folded item: the VLM proposed exactly
    ``label``, nobody has decided the item (a person's label, an exclusion, a dismissal, the
    frozen holdout) and it has no class yet."""
    return (
        state.needs_new_class
        and state.vlm_suggestion_name == label
        and not state.class_validated
        and not state.excluded
        and not state.holdout
        and state.review_dismissed_at is None
        and state.class_id is None
    )


def resolve_builder(params: dict[str, Any], op_id: str) -> Builder:
    """The act of a resolve: the open proposals of ``params['label']`` get the class."""
    classified = {
        'class_id': params['class_id'],
        'class_name': params['class_name'],
        'class_source': HUMAN_CLASS_SOURCE,
    }

    def build(seen: Seen) -> Act:
        if not is_open_proposal(seen.state, params['label']):
            return Act()
        claims = claim_builders.resolve_new_class(
            seen.view,
            class_name=params['class_name'],
            class_id_hint=params['class_id'],
            label_source=params['label_source'],
            op_id=op_id,
        )
        return Act(claims=claims, classified=classified)

    return build


def _resolve_builder_for(params: dict[str, Any]) -> BuilderFor:
    async def make(_session: AsyncSession, op_id: str) -> Builder:
        return resolve_builder(params, op_id)

    return make


def _operation_params(params: dict[str, Any], total: int) -> dict[str, Any]:
    return {
        'selected': total,
        'label': params['label'],
        'class_id': params['class_id'],
        'class_name': params['class_name'],
        'created': params['created'],
    }


async def resolve_items(crop_ids: Sequence[str], params: dict[str, Any]) -> ResolveOutcome:
    """Label every crop in ``crop_ids`` that is still an open proposal for ``params['label']``, as
    one ``resolve`` operation. A crop that is gone or no longer pending this proposal is ``skipped``."""
    if not crop_ids:
        return ResolveOutcome()
    done = await run_act(
        current_project_id(),
        crop_ids,
        kind='resolve',
        created_by=RESOLVE_WRITER,
        params=_operation_params(params, len(crop_ids)),
        build_for=_resolve_builder_for(params),
    )
    return ResolveOutcome(list(done.written), [*done.skipped, *done.missing])


def response_body(params: dict[str, Any], matched: int, outcome: ResolveOutcome) -> dict[str, Any]:
    """The job result (and the part of the 200 body the write decides): counts and id lists."""
    return {
        'class_id': params['class_id'],
        'class_name': params['class_name'],
        'created': params['created'],
        'label': params['label'],
        'matched': matched,
        'updated': len(outcome.updated_ids),
        'updated_ids': outcome.updated_ids,
        'skipped': outcome.skipped,
    }


async def queue_resolve_job(
    session: AsyncSession, project: uuid.UUID, params: dict[str, Any], crop_ids: list[str]
) -> JobRow:
    """Queue :data:`KIND` over ``crop_ids`` (kept in ``job_items``), with the operation's row opened in
    the same transaction; 409 ``job_busy`` while one is active."""
    async with session.begin():
        op_id = await new_label_operation_id(session)

    async def rows(inner: AsyncSession, job: JobRow) -> None:
        await open_operation(
            inner,
            project,
            kind='resolve',
            created_by=RESOLVE_WRITER,
            params=_operation_params(params, len(crop_ids)),
            op_id=op_id,
            job_id=job.id,
        )
        await job_items.add_items(inner, job.id, crop_ids)

    started = await start_job(
        session,
        KIND,
        project,
        params={**params, 'op_id': str(op_id), 'total': len(crop_ids)},
        requested_by='api',
        with_rows=rows,
    )
    return started.job


async def run_resolve_job(ctx: JobContext) -> dict[str, Any]:
    """The ``review_resolve_batch`` job body: the ids in ``job_items``, one chunk per page.

    The checkpoint holds the position and the outcome so far, so a resume continues at the page
    where it stopped; a page already written reads as no longer pending and cannot be written twice.
    """
    params = dict(ctx.params)
    project = current_project_id()
    op_id = params['op_id']
    total = int(params['total'])
    cursor = ctx.resume_from or {}
    done = int(cursor.get('done', 0))
    out = ResolveOutcome(
        updated_ids=list(cursor.get('updated_ids', [])), skipped=list(cursor.get('skipped', []))
    )
    build_for = _resolve_builder_for(params)
    while done < total and not ctx.cancelled():
        async with ctx.session() as session:
            page = await job_items.read_items(session, ctx.job_id, start=done, limit=CHUNK)
        if not page:
            break
        written = await write_page(project, op_id, build_for, page)
        out.updated_ids += written.written
        out.skipped += [*written.skipped, *written.missing]
        done += len(page)
        await ctx.checkpoint({'done': done, 'updated_ids': out.updated_ids, 'skipped': out.skipped})
        await ctx.progress(done, total, 'writing', {'updated': len(out.updated_ids)})
    if done >= total:
        async with async_session_factory()() as session, project_tx(session, project):
            await save_label_operation(
                session,
                project,
                uuid.UUID(op_id),
                status='written',
                params={
                    **_operation_params(params, total),
                    'count': len(out.updated_ids),
                    'finished_at': now_iso(),
                },
            )
    return {**response_body(params, total, out), 'complete': done >= total}
