"""Every statement on ``assist_loop_reviews``: the decisions people make on an assist loop's labels.

A row is one person's decision on one label in one queue (``verify`` or ``blind_audit``); at most one
per ``(run, item, queue)`` (``uq_assist_loop_reviews_item_queue``). Functions take the caller's sync
session inside its project transaction and never commit. The queues themselves (which labels wait) are
read from the loop's record in :mod:`src.db.repos.assist_loop_record`.

Docs: ``INSERT ... ON CONFLICT`` (https://www.postgresql.org/docs/18/sql-insert.html) and ``unnest``
with several arrays (https://www.postgresql.org/docs/18/functions-array.html).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, INTEGER, TEXT, TIMESTAMP, UUID as PG_UUID

from src.domain.assist_loop_metrics import ReviewSums


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class NewReview:
    item_id: str
    queue: str
    machine_source: str
    machine_class_name: str | None
    shown_class_name: str | None
    decision: str
    human_class_name: str | None
    served_at: dt.datetime
    active_ms: int | None
    label_op_id: uuid.UUID | None


@dataclass(frozen=True)
class StoredReview:
    item_id: str
    queue: str
    decision: str
    human_class_name: str | None
    label_op_id: uuid.UUID | None


_STORED = text(
    'SELECT item_id, queue, decision, human_class_name, label_op_id FROM assist_loop_reviews '
    'WHERE run_id = :run AND item_id = ANY(:ids)'
).bindparams(bindparam('ids', type_=ARRAY(TEXT)))

_INSERT = text(
    'INSERT INTO assist_loop_reviews (run_id, item_id, queue, machine_source, machine_class_name, '
    'shown_class_name, decision, human_class_name, served_at, active_ms, batch_size, label_op_id, '
    'reviewer, reviewer_user_key) '
    'SELECT :run, t.item_id, t.queue, t.machine_source, t.machine_class_name, t.shown_class_name, '
    't.decision, t.human_class_name, t.served_at, t.active_ms, :batch, t.label_op_id, :reviewer, '
    ':user_key FROM unnest(:item_ids, :queues, :sources, :machine_classes, :shown_classes, '
    ':decisions, :human_classes, :served, :active, :ops) AS t(item_id, queue, machine_source, '
    'machine_class_name, shown_class_name, decision, human_class_name, served_at, active_ms, '
    'label_op_id) ON CONFLICT ON CONSTRAINT uq_assist_loop_reviews_item_queue DO NOTHING '
    'RETURNING item_id, queue'
).bindparams(
    bindparam('item_ids', type_=ARRAY(TEXT)),
    bindparam('queues', type_=ARRAY(TEXT)),
    bindparam('sources', type_=ARRAY(TEXT)),
    bindparam('machine_classes', type_=ARRAY(TEXT)),
    bindparam('shown_classes', type_=ARRAY(TEXT)),
    bindparam('decisions', type_=ARRAY(TEXT)),
    bindparam('human_classes', type_=ARRAY(TEXT)),
    bindparam('served', type_=ARRAY(TIMESTAMP(timezone=True))),
    bindparam('active', type_=ARRAY(INTEGER)),
    bindparam('ops', type_=ARRAY(PG_UUID(as_uuid=True))),
)

# A decision counts its measured active time, or the time from serving to deciding when the client
# sent none (the time of one page, shared by the decisions of its batch), and at most ``:cap`` (a
# person who walked away did not review that long). Agreement of a blind-audit answer is its stored decision: the service stores ``accept`` exactly when the
# class the person named is the machine's.
_SUMS = text(
    'SELECT count(*) AS reviewed, '
    'coalesce(sum(LEAST(COALESCE(active_ms, '
    "(extract(epoch FROM GREATEST(decided_at - served_at, interval '0')) * 1000 "
    '/ GREATEST(COALESCE(batch_size, 1), 1))::bigint), '
    ':cap)), 0)::bigint AS counted_ms, '
    "count(*) FILTER (WHERE queue = 'blind_audit' AND decision IN ('accept', 'correct', 'reject')) "
    'AS blind_answered, '
    "count(*) FILTER (WHERE queue = 'blind_audit' AND decision = 'accept') AS blind_agreed "
    'FROM assist_loop_reviews WHERE run_id = :run'
)


def stored(
    session: Session, run_id: uuid.UUID, item_ids: Sequence[str]
) -> dict[tuple[str, str], StoredReview]:
    """The decisions already on record for ``item_ids``, by ``(item id, queue)`` (one statement,
    ``uq_assist_loop_reviews_item_queue``)."""
    rows = session.execute(_STORED, {'run': run_id, 'ids': list(item_ids)}).all()
    return {(r.item_id, r.queue): StoredReview(*r) for r in rows}


def insert_reviews(
    session: Session,
    run_id: uuid.UUID,
    reviews: Sequence[NewReview],
    *,
    reviewer: str,
    reviewer_user_key: int | None,
) -> set[tuple[str, str]]:
    """Write the decisions in one statement; a ``(item, queue)`` that already has one keeps it.
    Returns the ``(item id, queue)`` pairs this call inserted."""
    if not reviews:
        return set()
    rows = session.execute(
        _INSERT,
        {
            'run': run_id,
            'batch': len(reviews),
            'reviewer': reviewer,
            'user_key': reviewer_user_key,
            'item_ids': [r.item_id for r in reviews],
            'queues': [r.queue for r in reviews],
            'sources': [r.machine_source for r in reviews],
            'machine_classes': [r.machine_class_name for r in reviews],
            'shown_classes': [r.shown_class_name for r in reviews],
            'decisions': [r.decision for r in reviews],
            'human_classes': [r.human_class_name for r in reviews],
            'served': [r.served_at for r in reviews],
            'active': [r.active_ms for r in reviews],
            'ops': [r.label_op_id for r in reviews],
        },
    ).all()
    return {(r.item_id, r.queue) for r in rows}


def metric_sums(session: Session, run_id: uuid.UUID, *, cap_ms: int) -> ReviewSums:
    """What the run's decisions add up to, in one statement."""
    row = session.execute(_SUMS, {'run': run_id, 'cap': cap_ms}).one()
    return ReviewSums(
        reviewed_items=int(row.reviewed),
        counted_ms=int(row.counted_ms),
        blind_answered=int(row.blind_answered),
        blind_agreed=int(row.blind_agreed),
    )


__all__ = ['NewReview', 'StoredReview', 'insert_reviews', 'metric_sums', 'stored']
