"""The review queues of an assist loop: what a person is shown and what their decisions do.

The loop labels clusters by a statistical gate; a person then checks the labels in two queues
(research plan 09e section 7.3):

* ``verify``: each label with the class the machine gave it, accepted, corrected or rejected;
* ``blind_audit``: a seeded sample of the labels with no class shown, so the person's own answer
  measures the loop's precision.

A decision that names a class (accept, correct) is a person's label: all of a batch's classes are
written as one recorded label operation (kind ``assist_loop_review``), so the lock rule holds, the
label outranks every machine opinion and ``POST /label_ops/{op_id}/undo`` takes the batch back. An
item whose class a person, a validated import or the holdout already owns is refused with
``item_locked`` under the item lock and left as it is. A decision repeated for the same item and
queue answers the stored one and writes nothing. SQL is in the repositories; this module orders the
steps. A crash between the label write and the review rows leaves a label with no review row: the
retry then finds the item locked (it is the person's now) and says so, which is visible and safe.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id, project_api_base
from src.db import session as db
from src.db.repos import assist_loop_record as rows, assist_loop_reviews as reviews, photo_reads
from src.domain import assist_loop_events as ev, assist_loop_review as rules, claim_builders
from src.domain.assist_loop_metrics import ACTIVE_CAP_MS
from src.domain.fold_locks import is_locked_class
from src.domain.ingest_class_sources import HUMAN_CLASS_SOURCE
from src.domain.wire_ids import to_uuid
from src.schemas.curation.assist_loop import (
    ReviewAnswer,
    ReviewDecisionBody,
    ReviewDecisionIn,
    ReviewDecisionResult,
    ReviewItem,
    ReviewPage,
    ReviewQueueSizes,
    ReviewStatus,
)
from src.services.curation.class_registry_names import registry_item_class
from src.services.curation.image_facts import crop_thumbnail_url
from src.services.curation.label_ops.record import write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.list_cursor import (
    CursorError,
    cursor_carry,
    decode_cursor,
    encode_cursor,
)
from src.services.events import publish as events
from src.services.record.human import Act


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

    from src.domain.assist_loop_review import ReviewQueue
    from src.services.record.human import Builder, BuilderFor, Seen

VERIFY_SORT = 'assist_loop_review_verify'
BLIND_SORT = 'assist_loop_review_blind_audit'
WRITER = 'human:assist_loop_review'
"""``created_by`` of the label operation: a person's decision, so the lock rule treats it as one."""


async def _read[T](session: AsyncSession, fn: Callable[[Session], T]) -> T:
    async with db.project_tx(session, current_project_id()):
        return await session.run_sync(fn)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _refused(cursor: str) -> CursorError:
    return CursorError(f'cursor is not one this queue served: {cursor[:12]}')


# ------------------------------------------------------------------------------ the queues


def _verify_after(
    cursor: str | None,
) -> tuple[rows.PriorityAfter | None, rows.RandomAfter | None, int]:
    if cursor is None:
        return None, None, 0
    try:
        p, r = decode_cursor(cursor, sort_id=VERIFY_SORT)
        credit = int((cursor_carry(cursor, sort_id=VERIFY_SORT) or {})['credit'])
        return (
            None if p is None else rows.PriorityAfter(*p),
            None if r is None else rows.RandomAfter(*r),
            credit,
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise _refused(cursor) from exc


def _blind_after(cursor: str | None) -> tuple[rows.RandomAfter | None, int | None]:
    if cursor is None:
        return None, None
    try:
        (after,) = decode_cursor(cursor, sort_id=BLIND_SORT)
        sample = int((cursor_carry(cursor, sort_id=BLIND_SORT) or {})['sample'])
        return rows.RandomAfter(*after), sample
    except (TypeError, ValueError, KeyError) as exc:
        raise _refused(cursor) from exc


async def _items(
    session: AsyncSession,
    labels: Sequence[tuple[str, rows.MachineLabel | None]],
    served_at: str,
) -> list[ReviewItem]:
    """The page's items, each with its served thumbnail (one read for the whole page)."""
    ids = [item_id for item_id, _ in labels]
    async with db.project_tx(session, current_project_id()):
        pictures = await photo_reads.crop_pictures(session, current_project_id(), ids)
    prefix = project_api_base()
    out: list[ReviewItem] = []
    for item_id, label in labels:
        pic = pictures.get(item_id)
        out.append(
            ReviewItem(
                crop_id=item_id,
                thumbnail_url=None
                if pic is None
                else crop_thumbnail_url(prefix, item_id, pic.cache_key, pic.revision),
                proposed_class_name=None if label is None else label.machine_class,
                source=None if label is None else label.source,
                served_at=served_at,
            )
        )
    return out


async def _sizes(session: AsyncSession, run: rows.RunRow, sample: int) -> ReviewQueueSizes:
    verify, blind = await _read(
        session,
        lambda s: rows.pending_sizes(
            s,
            run.id,
            run.project_id,
            flag_salt=rules.flag_salt(run.seed),
            blind_salt=rules.order_salt(run.seed, 'blind_audit'),
            sample=sample,
        ),
    )
    return ReviewQueueSizes(verify=verify, blind_audit=blind)


async def _sample_size(session: AsyncSession, run: rows.RunRow) -> int:
    count = await _read(session, lambda s: rows.machine_count(s, run.id, run.project_id))
    return rules.blind_sample_size(count)


async def verify_page(
    session: AsyncSession, run: rows.RunRow, *, cursor: str | None, limit: int
) -> ReviewPage:
    after_p, after_r, credit = _verify_after(cursor)
    sample = await _sample_size(session, run)
    priority, random = await _read(
        session,
        lambda s: rows.verify_rows(
            s,
            run.id,
            run.project_id,
            flag_salt=rules.flag_salt(run.seed),
            order_salt=rules.order_salt(run.seed, 'verify'),
            blind_salt=rules.order_salt(run.seed, 'blind_audit'),
            sample=sample,
            cut=rules.RANDOM_CUT,
            limit=limit + 1,
            random_limit=limit + 1,
            after_priority=after_p,
            after_random=after_r,
        ),
    )
    mixed = rules.mix_page(priority, random, limit, credit)
    used_p, used_r = mixed.used_priority, mixed.used_random
    more = used_p < len(priority) or used_r < len(random)
    next_cursor = None
    if more:
        last_p = after_p if used_p == 0 else _priority_key(priority[used_p - 1])
        last_r = (
            after_r
            if used_r == 0
            else rows.RandomAfter(random[used_r - 1].sort_key, random[used_r - 1].item_id)
        )
        next_cursor = encode_cursor(
            VERIFY_SORT,
            [
                None if last_p is None else list(_astuple(last_p)),
                None if last_r is None else [last_r.sort_key, last_r.item_id],
            ],
            carry={'credit': mixed.credit},
        )
    served = _now().isoformat()
    items = await _items(session, [(row.item_id, row) for _, row in mixed.rows], served)
    sizes = await _sizes(session, run, await _sample_size(session, run)) if cursor is None else None
    return ReviewPage(queue='verify', items=items, next_cursor=next_cursor, pending=sizes)


def _priority_key(label: rows.MachineLabel) -> rows.PriorityAfter:
    """The keyset of a priority row: the same order the statement sorts by."""
    return rows.PriorityAfter(
        -label.class_size, label.machine_class, -label.node_size, label.agreement, label.item_id
    )


def _astuple(after: rows.PriorityAfter) -> tuple[Any, ...]:
    return (
        after.class_size_neg,
        after.machine_class,
        after.node_size_neg,
        after.agreement,
        after.item_id,
    )


async def blind_page(
    session: AsyncSession, run: rows.RunRow, *, cursor: str | None, limit: int
) -> ReviewPage:
    after, carried = _blind_after(cursor)
    sample = carried if carried is not None else await _sample_size(session, run)
    found = await _read(
        session,
        lambda s: rows.blind_rows(
            s,
            run.id,
            run.project_id,
            salt=rules.order_salt(run.seed, 'blind_audit'),
            sample=sample,
            limit=limit + 1,
            after=after,
        ),
    )
    page = found[:limit]
    next_cursor = (
        encode_cursor(BLIND_SORT, [[page[-1].sort_key, page[-1].item_id]], carry={'sample': sample})
        if len(found) > limit
        else None
    )
    items = await _items(session, [(r.item_id, None) for r in page], _now().isoformat())
    sizes = await _sizes(session, run, sample) if cursor is None else None
    return ReviewPage(queue='blind_audit', items=items, next_cursor=next_cursor, pending=sizes)


# ---------------------------------------------------------------------------- the decisions


def _review_builder(targets: Mapping[str, tuple[int, str] | None], locked: set[str]) -> BuilderFor:
    """The act of each decided item, built under its item lock: the person's class (none for a reject
    or a skip), unless the class is a person's, a validated import's or the holdout's (the lock rule
    on the folded item), or the item is excluded; those are counted in ``locked`` and left alone."""

    async def make(_session: AsyncSession, op_id: str) -> Builder:
        def build(seen: Seen) -> Act:
            if seen.view.crop_id not in targets:
                return Act()
            target = targets[seen.view.crop_id]
            state = seen.state
            if state.excluded or is_locked_class(
                class_source=state.class_source,
                class_validated=state.class_validated,
                holdout=state.holdout,
            ):
                locked.add(seen.view.crop_id)
                return Act()
            if target is None:
                return Act()
            class_id, class_name = target
            return Act(
                claims=claim_builders.label(
                    seen.view,
                    class_name=class_name,
                    class_id_hint=class_id,
                    label_source='human',
                    via='batch',
                    op_id=op_id,
                ),
                classified={
                    'class_id': class_id,
                    'class_name': class_name,
                    'class_source': HUMAN_CLASS_SOURCE,
                },
            )

        return build

    return make


def _result(d: ReviewDecisionIn, status: ReviewStatus, **fields: Any) -> ReviewDecisionResult:
    return ReviewDecisionResult(item_id=d.item_id, queue=d.queue, status=status, **fields)


async def _resolve_classes(
    names: set[str],
) -> dict[str, tuple[int, str] | None]:
    """The registry's id and spelling of each distinct class name (class identity is the name)."""
    return {name: await registry_item_class(name) for name in names}


def _wanted_name(d: ReviewDecisionIn, machine_class: str) -> str | None:
    """The class a decision labels the item with, or ``None`` when it labels nothing."""
    if d.decision in ('reject', 'skip'):
        return None
    return d.class_name or machine_class


async def decide(session: AsyncSession, run: rows.RunRow, body: ReviewDecisionBody) -> ReviewAnswer:
    project = run.project_id
    ids = [d.item_id for d in body.decisions]
    facts = await _read(
        session,
        lambda s: rows.machine_facts(s, run.id, project, [to_uuid(i) for i in ids]),
    )
    already = await _read(session, lambda s: reviews.stored(s, run.id, ids))
    registry = await _resolve_classes(
        {
            n
            for d in body.decisions
            if (fact := facts.get(d.item_id)) and (n := _wanted_name(d, fact[1]))
        }
    )

    results: dict[tuple[str, ReviewQueue], ReviewDecisionResult] = {}
    todo: list[tuple[ReviewDecisionIn, tuple[str, str], tuple[int, str] | None]] = []
    for d in body.decisions:
        key = (d.item_id, d.queue)
        fact = facts.get(d.item_id)
        if key in already:
            kept = already[key]
            results[key] = _result(
                d, 'repeated', decision=_echo(d, kept.decision), class_name=kept.human_class_name
            )
        elif fact is None:
            results[key] = _result(d, 'refused', reason='not_a_label_of_this_loop')
        else:
            wanted = _wanted_name(d, fact[1])
            target = None if wanted is None else registry[wanted]
            if wanted is not None and target is None:
                results[key] = _result(d, 'refused', reason='class_not_in_registry')
            else:
                todo.append((d, fact, target))

    op_id, written, locked = await _write_labels(todo)
    served_now = _now()
    new: list[reviews.NewReview] = []
    meta: dict[tuple[str, ReviewQueue], tuple[str, str | None]] = {}
    for d, fact, target in todo:
        if d.item_id in locked:
            results[(d.item_id, d.queue)] = _result(d, 'refused', reason='item_locked')
            continue
        if target is not None and d.item_id not in written:
            # deleted while the person decided: no item, no label, no review row
            results[(d.item_id, d.queue)] = _result(d, 'refused', reason='not_a_label_of_this_loop')
            continue
        human = None if target is None else target[1]
        stored_decision = _stored_decision(d, human, fact[1])
        new.append(
            reviews.NewReview(
                item_id=d.item_id,
                queue=d.queue,
                machine_source=fact[0],
                machine_class_name=fact[1],
                shown_class_name=fact[1] if d.queue == 'verify' else None,
                decision=stored_decision,
                human_class_name=human,
                served_at=min(d.served_at, served_now),
                active_ms=d.active_ms,
                label_op_id=None if human is None or op_id is None else uuid.UUID(op_id),
            )
        )
        meta[(d.item_id, d.queue)] = (stored_decision, human)
    inserted = await _record(session, run, new)
    by_key = {(d.item_id, d.queue): d for d in body.decisions}
    for key, (stored_decision, human) in meta.items():
        status: ReviewStatus = 'recorded' if key in inserted else 'repeated'
        results[key] = _result(
            by_key[key], status, decision=_echo(by_key[key], stored_decision), class_name=human
        )

    ordered = [results[(d.item_id, d.queue)] for d in body.decisions]
    answer = ReviewAnswer(
        results=ordered,
        op_id=op_id if any(r.status == 'recorded' and r.class_name for r in ordered) else None,
        recorded=sum(r.status == 'recorded' for r in ordered),
        repeated=sum(r.status == 'repeated' for r in ordered),
        refused=sum(r.status == 'refused' for r in ordered),
    )
    if answer.recorded:
        await _announce(session, run)
    return answer


def _echo(d: ReviewDecisionIn, stored: str) -> str:
    """What the answer says: the stored decision, except in the blind audit, where it is the person's
    own (the stored ``accept`` or ``correct`` would tell them whether the machine was right)."""
    return d.decision if d.queue == 'blind_audit' else stored


def _stored_decision(d: ReviewDecisionIn, human: str | None, machine: str) -> str:
    """What the row says: a class that is the machine's is an ``accept`` whichever way the person
    arrived at it (the blind audit's agreement is this), any other class a ``correct``."""
    if human is None:
        return d.decision
    return 'accept' if rules.same_class(human, machine) else 'correct'


async def _write_labels(
    todo: Sequence[tuple[ReviewDecisionIn, tuple[str, str], tuple[int, str] | None]],
) -> tuple[str | None, set[str], set[str]]:
    """One label operation for every item with a class; a reject or a skip reads the same locked
    state under its item lock: ``(op id, ids written, ids refused as locked)``."""
    targets = {d.item_id: target for d, _, target in todo}
    if not targets:
        return None, set(), set()
    with_class = sum(t is not None for t in targets.values())
    locked: set[str] = set()
    out = await write_recorded(
        sorted(targets),
        op=NewLabelOp(
            kind='assist_loop_review',
            writer=WRITER,
            class_name=None,
            class_id=None,
            label_source='human',
            target='crop_ids',
            selected=with_class,
        ),
        build_for=_review_builder(targets, locked),
        job_id=None,
    )
    return out['op_id'], set(out['updated_ids']), locked


async def _record(
    session: AsyncSession, run: rows.RunRow, new: Sequence[reviews.NewReview]
) -> set[tuple[str, str]]:
    actor = db.current_actor()
    user_key = actor.user_key if actor is not None and actor.kind == 'user' else None
    return await _read(
        session,
        lambda s: reviews.insert_reviews(
            s, run.id, new, reviewer='api', reviewer_user_key=user_key
        ),
    )


async def _announce(session: AsyncSession, run: rows.RunRow) -> None:
    """One ``assist_loop.review_queue`` event per batch of decisions: the batch is the throttle."""
    sizes = await _sizes(session, run, await _sample_size(session, run))
    await events.apublish(
        ev.REVIEW_QUEUE, ev.review_queue_payload(str(run.id), sizes.verify, sizes.blind_audit)
    )


async def metric_sums(session: AsyncSession, run: rows.RunRow) -> Any:
    return await _read(session, lambda s: reviews.metric_sums(s, run.id, cap_ms=ACTIVE_CAP_MS))


__all__ = ['blind_page', 'decide', 'metric_sums', 'verify_page']
