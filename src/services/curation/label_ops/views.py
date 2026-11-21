"""What the list route serves: each record with the number of items whose class it still
decides, in the wire shape."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.repos.records import class_op_counts
from src.db.session import async_session_factory, project_tx
from src.domain.label_ops import FLAG_ACT_KINDS, LABEL_OP_ID_RE
from src.services.curation.label_ops.store import (
    LABEL_OPS_KEEP,
    SINGLE_LABEL_OPS_KEEP,
    LabelOpRecord,
    ServedStatus,
    list_ops,
    served_status,
)
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Iterable

_COUNT_CHUNK = 50
"""Operations counted per statement."""


async def current_counts(records: Iterable[LabelOpRecord]) -> dict[str, int]:
    """Items whose class an operation still decides: one grouped count per chunk, on the folded
    state (``ix_item_state_class_op``). An exclude or restore decides no class: it counts the items
    it wrote, until an undo pass has run."""
    recs = list(records)
    counts: dict[str, int] = {
        r.op_id: 0 if r.undo_passes else (r.count or 0) for r in recs if r.kind in FLAG_ACT_KINDS
    }
    recs = [r for r in recs if r.kind not in FLAG_ACT_KINDS]
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        for start in range(0, len(recs), _COUNT_CHUNK):
            chunk = recs[start : start + _COUNT_CHUNK]
            found = await class_op_counts(session, [r.op_id for r in chunk])
            counts.update({r.op_id: found.get(r.op_id, 0) for r in chunk})
    return counts


def label_op_wire(record: LabelOpRecord, current: int, status: ServedStatus) -> dict[str, Any]:
    """The one storage-to-wire mapping of an operation (:class:`LabelOp`); ``status`` is
    :func:`~src.services.curation.label_ops.store.served_status`."""
    return {
        'op_id': record.op_id,
        'kind': record.kind,
        'at': record.at,
        'finished_at': record.finished_at,
        'class_name': record.class_name,
        'target_cluster_uid': record.target_cluster_uid,
        'label_source': record.label_source,
        'reason': record.reason,
        'target': record.target,
        'selected': record.selected,
        'count': record.count,
        'current': current,
        'status': status,
        'undone': bool(record.undo_passes),
        'undoable': status not in ('writing', 'undoing', 'undone') and current > 0,
        'last_undo': record.undo_passes[-1] if record.undo_passes else None,
    }


async def list_label_ops(*, limit: int, undoable_only: bool, after: str | None) -> dict[str, Any]:
    """Newest first by ``op_id``, older than ``after`` (exclusive). With
    ``undoable_only`` the next ``limit`` undoable operations. ``next_after`` is
    the page's last ``op_id`` only when a further operation exists."""
    if after is not None and not LABEL_OP_ID_RE.fullmatch(after):
        raise rejection(422, 'invalid_request', f'{after!r} is not a label operation id')
    if not undoable_only:
        window = await list_ops(limit=limit + 1, after=after)
        page = window[:limit]
        counts = await current_counts(page)
        return _list_body(
            [label_op_wire(r, counts[r.op_id], await served_status(r)) for r in page],
            limit,
            page[-1].op_id if len(window) > limit else None,
        )
    served: list[dict[str, Any]] = []
    cursor = after
    while len(served) <= limit:
        chunk = await list_ops(limit=_COUNT_CHUNK, after=cursor)
        if not chunk:
            break
        cursor = chunk[-1].op_id
        counts = await current_counts(chunk)
        for record in chunk:
            wire = label_op_wire(record, counts[record.op_id], await served_status(record))
            if wire['undoable'] and len(served) <= limit:
                served.append(wire)
    page_items = served[:limit]
    return _list_body(page_items, limit, page_items[-1]['op_id'] if len(served) > limit else None)


def _list_body(items: list[dict[str, Any]], limit: int, next_after: str | None) -> dict[str, Any]:
    return {
        'items': items,
        'limit': limit,
        'retention': LABEL_OPS_KEEP,
        'single_retention': SINGLE_LABEL_OPS_KEEP,
        'next_after': next_after,
    }
