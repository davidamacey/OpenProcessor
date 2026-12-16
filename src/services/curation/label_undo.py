"""Undo of a person's decisions, the other recorded per-item acts (discard, review and
suggestion dismissals) and the item's class history, all on the claim log.

Every act is one operation: its ``label_operations`` row first, its claims in one transaction per
chunk (:func:`~src.services.record.human.run_act`). A step-back undo withdraws every live claim of
the item's newest operation of the kind asked for, so a discard (a clear and a dismissal) or a
region edit comes back whole; nothing is ever updated, and a withdraw is never withdrawn (a redo is
a new operation). Failures are typed so the router maps each to its response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.repos import job_items
from src.db.repos.claims import load_claims_for_items
from src.db.repos.item_records import load_item_records
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.records import kinds_of_operations
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import STEP_BACK_OPERATION_KINDS, LiveOperation
from src.domain.claim_kinds import KINDS, ClaimKind, Layer
from src.domain.label_ops import live_claims_of
from src.domain.wire_ids import to_uuid
from src.services.curation import project_features
from src.services.curation.crop_listing import crop_records_by_ids
from src.services.curation.wire import serialize_records
from src.services.jobs.service import start_job
from src.services.record.human import (
    HUMAN_DISCARD_WRITER,
    HUMAN_UNLABEL_WRITER,
    PROBE_DISMISS_WRITER,
    REVIEW_DISMISS_WRITER,
    REVIEW_UNDISMISS_WRITER,
    UNDO_WRITER,
    VLM_DISMISS_WRITER,
    Act,
    ActResult,
    run_act,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.domain.claims import Claim
    from src.services.record.human import Builder, Seen
    from src.tasks.runtime.context import JobContext

REGION_CLAIM_KINDS = frozenset(
    k for k, info in KINDS.items() if info.layer in (Layer.BOX, Layer.REGION)
)
"""What a region undo steps back over: the claims of the box and region layers."""


REGION_UNDO_KIND = 'region_undo_batch'
UNDO_JOB_PAGE = 1000
OUTCOMES = ('undone', 'nothing_to_undo', 'not_found')


class CropNotFoundError(LookupError):
    """The item does not exist."""

    def __init__(self, crop_id: str) -> None:
        super().__init__(crop_id)
        self.crop_id = crop_id


class NothingToUndoError(Exception):
    """The item has no live decision of the kind asked for."""


class NoVlmSuggestionError(Exception):
    """The item has no VLM class suggestion to dismiss."""


class NoProbeDisagreementError(Exception):
    """The probe does not disagree with the item's label, so there is nothing to dismiss."""


@dataclass(frozen=True)
class StepBack:
    undone: list[str]
    nothing_to_undo: list[str]
    not_found: list[str]


async def items_by_ids(ids: Sequence[str]) -> list[dict[str, Any]]:
    """The wire items for the ids that exist, in the order asked."""
    if not ids:
        return []
    async with async_session_factory()() as session:
        records = await crop_records_by_ids(
            session, current_project_id(), [to_uuid(i) for i in ids]
        )
    return serialize_records(records, probe_floor=await project_features.probe_floor())


async def item_by_id(crop_id: str) -> dict[str, Any]:
    """The wire item, or :class:`CropNotFoundError`."""
    items = await items_by_ids([crop_id])
    if not items:
        raise CropNotFoundError(crop_id)
    return items[0]


def live_operations(claims: Sequence[Claim]) -> dict[str, list[Claim]]:
    """The item's live claims by operation, in the order the operations began."""
    by_op: dict[str, list[Claim]] = {}
    for claim in sorted(claims, key=lambda c: c.claim_id):
        if claim.op_id is not None:
            by_op.setdefault(claim.op_id, [])
    return {op: live for op in by_op if (live := live_claims_of(claims, op))}


def newest_operation_with(
    claims: Sequence[Claim], kinds: frozenset[ClaimKind]
) -> tuple[str, list[Claim]] | None:
    """The item's newest operation that still holds a live claim of ``kinds``, with all its live
    claims (what a step-back withdraws whole); ``None`` when there is none."""
    live = live_operations(claims)
    picked = [op for op, held in live.items() if any(c.kind in kinds for c in held)]
    return (picked[-1], live[picked[-1]]) if picked else None


def newest_region_write(
    claims: Sequence[Claim], kinds: frozenset[ClaimKind]
) -> tuple[str, list[Claim]] | None:
    """The item's newest operation holding a live claim of ``kinds``, unless it also holds a
    geometry claim: that is a move (or a drawn item) whose dropped boxes are only part of it, and
    the geometry undo is the one that takes it back with the checks it makes. ``None`` is then
    "nothing to undo", never a step back over an older operation behind the move."""
    newest = newest_operation_with(claims, kinds)
    if newest is None or any(KINDS[c.kind].layer is Layer.GEOMETRY for c in newest[1]):
        return None
    return newest


async def step_back(
    crop_ids: Sequence[str], *, require_history: bool, kinds: frozenset[ClaimKind] | None = None
) -> StepBack:
    """Withdraw the newest live operation of each item, as one operation of its own.

    ``kinds=None`` is the class step-back: it steps back over a label, batch label, move, resolve
    or discard (not a bulk accept) and, with no ``require_history``, clears the class when there is
    none. With ``kinds`` it steps back over the newest operation holding a live claim of those
    kinds (a region write, a suggestion dismissal), except one that also moved the item."""
    project = current_project_id()
    nothing: set[str] = set()

    async def build_for(session: AsyncSession, op_id: str) -> Builder:
        ops: dict[str, tuple[str, str]] = {}
        if kinds is None:
            ops = await kinds_of_operations(session, project, await _all_op_ids(session, crop_ids))

        def build(seen: Seen) -> Act:
            if kinds is not None:
                newest = newest_region_write(seen.inputs.claims, kinds)
                if newest is None:
                    nothing.add(seen.view.crop_id)
                    return Act()
                chosen = LiveOperation(newest[0], '', tuple(c.claim_id for c in newest[1]))
                return Act(claims=claim_builders.withdraw_operation(seen.view, chosen, op_id=op_id))
            live = live_operations(seen.inputs.claims)
            history = [
                LiveOperation(o, ops.get(o, ('', ''))[0], tuple(c.claim_id for c in cs))
                for o, cs in live.items()
            ]
            if require_history and not any(h.kind in STEP_BACK_OPERATION_KINDS for h in history):
                nothing.add(seen.view.crop_id)
                return Act()
            return Act(
                claims=claim_builders.unlabel(seen.view, history, hidden=seen.hidden(), op_id=op_id)
            )

        return build

    result = await run_act(
        project,
        crop_ids,
        kind='unlabel' if kinds is None else 'undo',
        created_by=HUMAN_UNLABEL_WRITER if kinds is None else UNDO_WRITER,
        params={'selected': len(crop_ids)},
        build_for=build_for,
        ranked=True,
    )
    return StepBack(list(result.written), list(result.skipped), list(result.missing))


async def queue_region_undo_job(
    session: AsyncSession, project: uuid.UUID, crop_ids: list[str]
) -> JobRow:
    """Queue :data:`REGION_UNDO_KIND` over ``crop_ids`` (kept in ``job_items``); 409 ``job_busy``
    while one is active."""

    async def rows(inner: AsyncSession, job: JobRow) -> None:
        await job_items.add_items(inner, job.id, crop_ids)

    started = await start_job(
        session,
        REGION_UNDO_KIND,
        project,
        params={'total': len(crop_ids)},
        requested_by='api',
        with_rows=rows,
    )
    return started.job


async def run_region_undo_job(ctx: JobContext) -> dict[str, Any]:
    """The ``region_undo_batch`` job body: the region step-back of the ids in ``job_items``, one
    page of 1,000 (one chunk of :func:`step_back`) at a time.

    The checkpoint holds the position and the outcome so far. A step-back is not idempotent (it
    withdraws one more operation), so the kind never auto-resumes; the page is the unit a manual
    resume redoes."""
    total = int(ctx.params['total'])
    cursor = ctx.resume_from or {}
    done = int(cursor.get('done', 0))
    by: dict[str, list[str]] = {name: list(cursor.get(name, [])) for name in OUTCOMES}
    while done < total and not ctx.cancelled():
        async with ctx.session() as session:
            page = await job_items.read_items(session, ctx.job_id, start=done, limit=UNDO_JOB_PAGE)
        if not page:
            break
        result = await step_back(page, require_history=True, kinds=REGION_CLAIM_KINDS)
        by['undone'] += result.undone
        by['nothing_to_undo'] += result.nothing_to_undo
        by['not_found'] += result.not_found
        done += len(page)
        await ctx.checkpoint({'done': done, **by})
        await ctx.progress(done, total, 'undoing', {'undone': len(by['undone'])})
    return {
        'undone': len(by['undone']),
        **{k: by[k] for k in OUTCOMES[1:]},
        'complete': done >= total,
    }


async def _all_op_ids(session: AsyncSession, crop_ids: Sequence[str]) -> list[str]:
    """The operations that hold a live claim on the items: what the class step-back reads kinds of."""
    keys = await item_keys_by_crop_id(session, current_project_id(), crop_ids)
    claims = await load_claims_for_items(session, keys.values())
    return sorted({c.op_id for cs in claims.values() for c in cs if c.op_id is not None})


async def discard_many(
    crop_ids: Sequence[str], *, clear_class: bool, dismiss_from_review: bool
) -> ActResult:
    """Discard each item as one operation, so its undo brings the class and the review state back
    together. ``missing`` are the ids that no longer name an item."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        def build(seen: Seen) -> Act:
            return Act(
                claims=claim_builders.discard(
                    seen.view,
                    clear_class_too=clear_class,
                    dismiss_from_review=dismiss_from_review,
                    hidden=seen.hidden(),
                    op_id=op_id,
                )
            )

        return build

    return await run_act(
        current_project_id(),
        crop_ids,
        kind='discard',
        created_by=HUMAN_DISCARD_WRITER,
        params={'selected': len(crop_ids)},
        build_for=build_for,
    )


async def _single(crop_id: str, *, kind: str, writer: str, build_for: Any) -> ActResult:
    result = await run_act(
        current_project_id(),
        [crop_id],
        kind=kind,
        created_by=writer,
        params={'selected': 1},
        build_for=build_for,
    )
    if result.missing:
        raise CropNotFoundError(crop_id)
    return result


async def dismiss_vlm_suggestion(crop_id: str) -> None:
    """Record the rejection of the item's VLM class suggestion. Raises
    :class:`NoVlmSuggestionError` when there is none."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        def build(seen: Seen) -> Act:
            state = seen.state
            if state.vlm_suggestion_name is None:
                return Act()
            return Act(
                claims=claim_builders.vlm_dismiss(
                    seen.view,
                    class_name=state.vlm_suggestion_name,
                    class_id_hint=state.vlm_suggestion_class_id,
                    op_id=op_id,
                )
            )

        return build

    result = await _single(
        crop_id, kind='vlm_dismiss', writer=VLM_DISMISS_WRITER, build_for=build_for
    )
    if result.skipped:
        raise NoVlmSuggestionError


async def dismiss_probe_disagreement(crop_id: str) -> None:
    """Keep the person's label against the model's disagreement: the item leaves the Disagreements
    queue until a new probe run scores it again. Raises :class:`NoProbeDisagreementError` when the
    probe does not disagree."""
    project = current_project_id()

    async def build_for(session: AsyncSession, op_id: str) -> Builder:
        keys = await item_keys_by_crop_id(session, project, [crop_id])
        records = await load_item_records(session, list(keys.values()))
        probe = records[0].probe if records else None
        disagrees = (
            bool(records)
            and serialize_records(records, probe_floor=await project_features.probe_floor())[0][
                'probe_disagreement'
            ]
            is True
        )

        def build(seen: Seen) -> Act:
            if probe is None or probe.class_name is None or not disagrees:
                return Act()
            return Act(
                claims=claim_builders.probe_dismiss(
                    seen.view,
                    class_name=probe.class_name,
                    probe_analyser_id=probe.analyser_id,
                    op_id=op_id,
                )
            )

        return build

    result = await _single(
        crop_id, kind='probe_dismiss', writer=PROBE_DISMISS_WRITER, build_for=build_for
    )
    if result.skipped:
        raise NoProbeDisagreementError


async def review_undismiss(crop_id: str) -> None:
    """Clear the item's review dismissal (the class is untouched)."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return lambda seen: Act(claims=claim_builders.review_undismiss(seen.view, op_id=op_id))

    await _single(
        crop_id, kind='review_undismiss', writer=REVIEW_UNDISMISS_WRITER, build_for=build_for
    )


async def review_dismiss(crop_id: str) -> None:
    """Hide the item from every review queue (the class and region state stay)."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return lambda seen: Act(claims=claim_builders.review_dismiss(seen.view, op_id=op_id))

    await _single(crop_id, kind='dismiss', writer=REVIEW_DISMISS_WRITER, build_for=build_for)


_CLASS_HISTORY_KINDS = frozenset(
    {
        ClaimKind.CLASS_SET,
        ClaimKind.CLASS_CLEARED,
        ClaimKind.CLASS_MOVED,
        ClaimKind.REVIEW_DISMISSED,
    }
)


async def crop_history(crop_id: str) -> list[dict[str, Any]]:
    """The item's class decisions, oldest first: one entry per claim of the class layer and per
    review dismissal, withdrawn ones included, with ``withdrawn`` set. Keys the claim does not
    carry are ``null``."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, [crop_id])
        if not keys:
            raise CropNotFoundError(crop_id)
        claims = (await load_claims_for_items(session, keys.values()))[keys[crop_id]]
        ops = await kinds_of_operations(
            session, project, sorted({c.op_id for c in claims if c.op_id is not None})
        )
    withdrawn = {c.withdraws_claim_id for c in claims if c.kind is ClaimKind.WITHDRAW}
    entries: list[dict[str, Any]] = []
    for claim in claims:
        if claim.kind not in _CLASS_HISTORY_KINDS:
            continue
        payload = claim.payload
        entries.append(
            {
                'class_id': getattr(payload, 'class_id_hint', None),
                'class_name': getattr(payload, 'class_name', None),
                'label_source': getattr(payload, 'label_source', None),
                'class_validated': claim.kind is ClaimKind.CLASS_SET,
                'class_labeled_at': claim.at.isoformat(),
                'op_id': claim.op_id,
                'writer': ops.get(claim.op_id or '', ('', claim.actor))[1],
                'at': claim.at.isoformat(),
                'kind': claim.kind.value,
                'withdrawn': claim.claim_id in withdrawn,
            }
        )
    return entries
