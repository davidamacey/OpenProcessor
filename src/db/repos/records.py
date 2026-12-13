"""Holdout freezes, label-operation records and project markers.

Three small record families that used to be files under the project's state directory:

- ``holdout_freezes``: the audit trail of every freeze, one row current per project. Membership
  stays the items' ``test_holdout`` flag; the row records who froze how many.
- ``label_operations``: the record of an act (its kind, status and parameters); what the act wrote
  is its claims and machine opinions, found by the operation's id.
- ``project_state``: small per-project markers (``region_drain``, ``region_dependency_health``)
  written with optimistic concurrency on ``revision``.

Every function takes a caller-owned session and never commits; the caller's ``project_tx`` (or
``deployment_tx`` for the ``load_*`` functions of the 0.6.0 upgrade) owns the transaction.
Queries filter on the project even though row-level security already does, so a wrong scope
returns nothing instead of another project's rows.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, and_, bindparam, delete, func, select, text, update
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, insert as pg_insert

from src.db.models import HoldoutFreeze, LabelOperation, Project, ProjectState
from src.db.models.config import PROJECT_STATE_KEYS
from src.db.models.datasets import LABEL_OPERATION_STATUSES
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected
from src.domain.library_operations import LIBRARY_OPERATION_KINDS
from src.domain.storage_keys import make_key
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable, Collection, Mapping, Sequence

    from sqlalchemy import ColumnElement, Delete
    from sqlalchemy.ext.asyncio import AsyncSession


LABEL_OPERATION_KINDS = (
    'label',
    'batch_label',
    'move',
    'resolve',
    'accept_machine',
    'adopt_detector',
    'unlabel',
    'discard',
    'exclude',
    'unexclude',
    'dismiss',
    'review_undismiss',
    'vlm_dismiss',
    'probe_dismiss',
    'flag_new_class',
    'geometry',
    'draw',
    'audit_start',
    'region_edit',
    'region_verdict',
    'holdout_freeze',
    'assist_loop_propagate',
    'assist_loop_review',
    'import',
    'combine',
    'undo',
    *LIBRARY_OPERATION_KINDS,
)
"""The kinds of ``label_operations.kind`` (a free-text column; this tuple is the one vocabulary)."""

_PROJECT_STATE_RETRIES = 8


class RecordRevisionConflict(Exception):  # noqa: N818  # named for the condition, like the 409 it becomes
    """A write named a ``revision`` that is no longer current."""


class RecordNotFoundError(LookupError):
    """The record a write named does not exist in this scope."""


# --- holdout freezes --------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldoutFreezeRow:
    id: uuid.UUID
    project_id: uuid.UUID
    is_current: bool
    source: str
    item_count: int
    seed: int | None
    snapshot_storage_key: str | None
    frozen_at: dt.datetime
    frozen_by: str


@dataclass(frozen=True)
class HoldoutFreezeLoad:
    """One 0.6.0 freeze, ids and times kept. The history is oldest first; one may be current."""

    id: uuid.UUID
    is_current: bool
    source: str
    item_count: int
    frozen_at: dt.datetime
    frozen_by: str
    seed: int | None = None
    snapshot_storage_key: str | None = None


def _freeze_row(row: HoldoutFreeze) -> HoldoutFreezeRow:
    return HoldoutFreezeRow(
        id=row.id,
        project_id=row.project_id,
        is_current=row.is_current,
        source=row.source,
        item_count=row.item_count,
        seed=row.seed,
        snapshot_storage_key=make_key(*row.snapshot_storage_key.split('/'))
        if row.snapshot_storage_key is not None
        else None,
        frozen_at=row.frozen_at,
        frozen_by=row.frozen_by,
    )


async def freeze_holdout(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    source: str,
    item_count: int,
    frozen_by: str,
    seed: int | None = None,
    snapshot_storage_key: str | None = None,
    make_current: bool = True,
) -> HoldoutFreezeRow:
    """Record a freeze. A current one demotes the previous current row in the same transaction.

    Concurrent freezes of one project queue on the project row, so each sees the other's commit
    and the partial unique index ``uq_holdout_current`` never fires: both land in the history and
    exactly one stays current. ``make_current=False`` records a freeze that is not the project's
    standing split (an import's), leaving the current row alone.
    """
    if item_count < 0:
        msg = 'item_count must not be negative'
        raise ValueError(msg)
    locked = (
        await session.execute(
            select(Project.id).where(Project.id == project_id).with_for_update(key_share=True)
        )
    ).scalar_one_or_none()
    if locked is None:
        msg = f'no project {project_id}'
        raise RecordNotFoundError(msg)
    if make_current:
        await session.execute(
            update(HoldoutFreeze)
            .where(HoldoutFreeze.project_id == project_id, HoldoutFreeze.is_current)
            .values(is_current=False)
        )
    row = HoldoutFreeze(
        project_id=project_id,
        is_current=make_current,
        source=source,
        item_count=item_count,
        seed=seed,
        snapshot_storage_key=(
            make_key(*snapshot_storage_key.split('/')) if snapshot_storage_key is not None else None
        ),
        frozen_by=frozen_by,
    )
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return _freeze_row(row)


async def current_holdout_freeze(
    session: AsyncSession, project_id: uuid.UUID
) -> HoldoutFreezeRow | None:
    row = (
        await session.execute(
            select(HoldoutFreeze).where(
                HoldoutFreeze.project_id == project_id, HoldoutFreeze.is_current
            )
        )
    ).scalar_one_or_none()
    return None if row is None else _freeze_row(row)


async def list_holdout_freezes(
    session: AsyncSession, project_id: uuid.UUID, *, limit: int = 50
) -> list[HoldoutFreezeRow]:
    """The history, newest first (ids are time-ordered uuidv7)."""
    rows = (
        (
            await session.execute(
                select(HoldoutFreeze)
                .where(HoldoutFreeze.project_id == project_id)
                .order_by(HoldoutFreeze.id.desc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return [_freeze_row(r) for r in rows]


async def forget_holdout_freeze(
    session: AsyncSession, project_id: uuid.UUID, freeze_id: uuid.UUID
) -> bool:
    """Delete a freeze that is not current (an undone import's); the current one is refused."""
    result = await session.execute(
        delete(HoldoutFreeze).where(
            HoldoutFreeze.project_id == project_id,
            HoldoutFreeze.id == freeze_id,
            HoldoutFreeze.is_current.is_(False),
        )
    )
    return bool(rows_affected(result))


async def load_holdout_freezes(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[HoldoutFreezeLoad]
) -> None:
    """The 0.6.0 upgrade's write: ids and times kept, an existing id or a second current raises."""
    if sum(1 for r in rows if r.is_current) > 1:
        msg = 'a project has at most one current holdout freeze'
        raise ValueError(msg)
    session.add_all(
        HoldoutFreeze(
            id=r.id,
            project_id=project_id,
            is_current=r.is_current,
            source=r.source,
            item_count=r.item_count,
            seed=r.seed,
            snapshot_storage_key=(
                make_key(*r.snapshot_storage_key.split('/'))
                if r.snapshot_storage_key is not None
                else None
            ),
            frozen_at=r.frozen_at,
            frozen_by=r.frozen_by,
        )
        for r in rows
    )
    await session.flush()


# --- label operations -------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelOperationRow:
    id: uuid.UUID
    project_id: uuid.UUID
    kind: str
    status: str
    params: Any
    member_count: int
    job_id: uuid.UUID | None
    created_at: dt.datetime
    created_by: str
    undone_at: dt.datetime | None


def _check_kind(kind: str) -> None:
    if kind not in LABEL_OPERATION_KINDS:
        msg = f'unknown label operation kind {kind!r}'
        raise ValueError(msg)


def _check_status(status: str) -> None:
    if status not in LABEL_OPERATION_STATUSES:
        msg = f'unknown label operation status {status!r}'
        raise ValueError(msg)


def _op_row(row: LabelOperation) -> LabelOperationRow:
    return LabelOperationRow(
        id=row.id,
        project_id=row.project_id,
        kind=row.kind,
        status=row.status,
        params=row.params,
        member_count=row.member_count,
        job_id=row.job_id,
        created_at=row.created_at,
        created_by=row.created_by,
        undone_at=row.undone_at,
    )


async def new_label_operation_id(session: AsyncSession) -> uuid.UUID:
    """A time-ordered id, taken before the row exists because the items carry it as their tag."""
    return (await session.execute(select(func.uuidv7(type_=PG_UUID(as_uuid=True))))).scalar_one()


async def create_label_operation(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    kind: str,
    created_by: str,
    params: Any,
    op_id: uuid.UUID | None = None,
    job_id: uuid.UUID | None = None,
    dataset_import_id: uuid.UUID | None = None,
) -> LabelOperationRow:
    """The record, status ``writing``, written before any item is. A dataset import's operation
    names the import (``dataset_import_id``): its undo finds the claims by it."""
    _check_kind(kind)
    row = LabelOperation(
        project_id=project_id,
        kind=kind,
        status='writing',
        params=params,
        job_id=job_id,
        created_by=created_by,
        dataset_import_id=dataset_import_id,
    )
    if op_id is not None:
        row.id = op_id
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return _op_row(row)


async def get_label_operation(
    session: AsyncSession, project_id: uuid.UUID, op_id: uuid.UUID
) -> LabelOperationRow | None:
    row = (
        await session.execute(
            select(LabelOperation).where(
                LabelOperation.project_id == project_id, LabelOperation.id == op_id
            )
        )
    ).scalar_one_or_none()
    return None if row is None else _op_row(row)


async def lock_label_operation_status(
    session: AsyncSession, project_id: uuid.UUID, op_id: uuid.UUID
) -> str | None:
    """The operation's status, read under a row lock held to the end of the transaction, so two
    undos of one operation take turns (the second reads what the first left). None: no such row."""
    return (
        await session.execute(
            select(LabelOperation.status)
            .where(LabelOperation.project_id == project_id, LabelOperation.id == op_id)
            .with_for_update()
        )
    ).scalar_one_or_none()


async def list_label_operations(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    limit: int,
    after: uuid.UUID | None = None,
    kinds: Sequence[str] | None = None,
) -> list[LabelOperationRow]:
    """Newest first, older than ``after`` (exclusive), of the given ``kinds`` when named."""
    query = select(LabelOperation).where(LabelOperation.project_id == project_id)
    if kinds is not None:
        query = query.where(LabelOperation.kind.in_(kinds))
    if after is not None:
        query = query.where(LabelOperation.id < after)
    rows = (await session.execute(query.order_by(LabelOperation.id.desc()).limit(limit))).scalars()
    return [_op_row(r) for r in rows]


async def save_label_operation(
    session: AsyncSession,
    project_id: uuid.UUID,
    op_id: uuid.UUID,
    *,
    status: str,
    params: Any,
    undone_at: dt.datetime | None = None,
) -> None:
    """Replace status and params (the record is one writer's at a time: the operation's lease)."""
    _check_status(status)
    values: dict[str, Any] = {'status': status, 'params': params}
    if undone_at is not None:
        values['undone_at'] = undone_at
    result = await session.execute(
        update(LabelOperation)
        .where(LabelOperation.project_id == project_id, LabelOperation.id == op_id)
        .values(**values)
    )
    if rows_affected(result) != 1:
        msg = f'no label operation {op_id}'
        raise RecordNotFoundError(msg)


_PROPAGATED_BY_WRITER = text(
    """
    SELECT i.crop_id
    FROM items i
    JOIN class_opinions o ON o.item_key = i.item_key AND o.source = 'assist_propagated'
    JOIN label_operations lo ON lo.id = o.op_id
    WHERE i.project_id = :project AND i.crop_id = ANY(:ids) AND lo.created_by = :writer
    """
).bindparams(bindparam('ids', type_=ARRAY(PG_UUID(as_uuid=True))))
_OPINION_KEYS = text(
    'SELECT item_key FROM class_opinions WHERE op_id = :op AND item_key > :after '
    'ORDER BY item_key LIMIT :n'
)
_DELETE_OPINIONS = text(
    'DELETE FROM class_opinions WHERE op_id = :op AND item_key = ANY(:keys) RETURNING item_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_CLASS_OP_COUNTS = text(
    'SELECT class_op_id, count(*) AS n FROM item_state '
    'WHERE class_op_id = ANY(:ops) GROUP BY class_op_id'
).bindparams(bindparam('ops', type_=ARRAY(PG_UUID(as_uuid=True))))


async def crop_ids_propagated_by(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str], writer: str
) -> set[str]:
    """Of ``crop_ids``, the items that carry an ``assist_propagated`` opinion of an operation
    ``writer`` made: what a resumed loop has already written (reads ``uq_items_crop``, then
    ``class_opinions`` by item)."""
    rows = await session.execute(
        _PROPAGATED_BY_WRITER,
        {'project': project_id, 'ids': [to_uuid(c) for c in crop_ids], 'writer': writer},
    )
    return {to_wire(r.crop_id) for r in rows}


async def opinion_keys_of_operation(
    session: AsyncSession, op_id: uuid.UUID, *, after: int = 0, limit: int
) -> list[int]:
    """The next page of items holding opinion rows of the operation, by item key (undo walk;
    ``ix_class_opinions_op``)."""
    rows = await session.execute(_OPINION_KEYS, {'op': op_id, 'after': after, 'n': limit})
    return [r.item_key for r in rows]


async def delete_operation_opinions(
    session: AsyncSession, op_id: uuid.UUID, item_keys: Sequence[int]
) -> list[int]:
    """Delete the operation's opinion rows on ``item_keys``; the keys that had one."""
    rows = await session.execute(_DELETE_OPINIONS, {'op': op_id, 'keys': list(item_keys)})
    return [r.item_key for r in rows]


async def kinds_of_operations(
    session: AsyncSession, project_id: uuid.UUID, op_ids: Sequence[str]
) -> dict[str, tuple[str, str]]:
    """The ``(kind, created_by)`` of each operation that still has a row (a pruned single act has
    none); by primary key."""
    rows = await session.execute(
        select(LabelOperation.id, LabelOperation.kind, LabelOperation.created_by).where(
            LabelOperation.project_id == project_id,
            any_of(LabelOperation.id, [uuid.UUID(o) for o in op_ids]),
        )
    )
    return {str(r.id): (r.kind, r.created_by) for r in rows}


async def class_op_counts(session: AsyncSession, op_ids: Sequence[str]) -> dict[str, int]:
    """Items whose current class is decided by each operation (``ix_item_state_class_op``)."""
    rows = await session.execute(_CLASS_OP_COUNTS, {'ops': [uuid.UUID(o) for o in op_ids]})
    return {str(r.class_op_id): int(r.n) for r in rows}


def prune_group_statement(
    project_id: uuid.UUID, *, keep: int, group: ColumnElement[bool]
) -> Delete:
    """The delete of the operations of a retention ``group`` beyond the newest ``keep`` (the id is
    time-ordered): the group is ranked by a window and the ones ranked past the count go, except one
    still writing or undoing, which counts toward the ``keep`` and is never deleted."""
    ranked = (
        select(
            LabelOperation.id,
            func.row_number().over(order_by=LabelOperation.id.desc()).label('place'),
        )
        .where(LabelOperation.project_id == project_id, group)
        .subquery()
    )
    old = select(ranked.c.id).where(ranked.c.place > keep)
    return delete(LabelOperation).where(
        LabelOperation.id.in_(old), LabelOperation.status.notin_(('writing', 'undoing'))
    )


async def _prune_group(
    session: AsyncSession, project_id: uuid.UUID, *, keep: int, group: ColumnElement[bool]
) -> int:
    result = await session.execute(prune_group_statement(project_id, keep=keep, group=group))
    return rows_affected(result)


async def prune_label_operations(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    keep: int,
    single_keep: int,
    single_writers: Collection[str],
    kinds: Collection[str] | None = None,
    exclude_kinds: Collection[str] | None = None,
    machine_caps: Mapping[str, int] | None = None,
) -> int:
    """Delete the oldest operations beyond the caps; one writing or undoing is never deleted.

    The operations written by ``single_writers`` (one item each, a person's act) are capped at
    ``single_keep``, those whose ``created_by`` starts with a prefix of ``machine_caps`` (a rule's
    run, an import batch) at that prefix's cap, and every other operation at ``keep``, so a run of
    single acts or a machine writer never evicts a person's bulk operation. ``kinds`` restricts the
    rows counted and pruned to those kinds and ``exclude_kinds`` leaves those kinds out: a family of
    operations is capped by its own count and never pushes another family out."""
    scope = [LabelOperation.kind.in_(kinds)] if kinds is not None else []
    if exclude_kinds is not None:
        scope.append(LabelOperation.kind.notin_(exclude_kinds))
    single = LabelOperation.created_by.in_(single_writers)
    machines = {
        prefix: LabelOperation.created_by.startswith(prefix, autoescape=True)
        for prefix in machine_caps or {}
    }
    person = and_(~single, *(~m for m in machines.values()), *scope)
    pruned = await _prune_group(session, project_id, keep=keep, group=person)
    pruned += await _prune_group(session, project_id, keep=single_keep, group=and_(single, *scope))
    for prefix, machine in machines.items():
        cap = (machine_caps or {})[prefix]
        pruned += await _prune_group(session, project_id, keep=cap, group=and_(machine, *scope))
    return pruned


# --- project state ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectStateRow:
    key: str
    value: Any
    revision: int
    updated_at: dt.datetime


def _check_key(key: str) -> None:
    if key not in PROJECT_STATE_KEYS:
        msg = f'unknown project state key {key!r}'
        raise ValueError(msg)


async def get_project_state(
    session: AsyncSession, project_id: uuid.UUID, key: str
) -> ProjectStateRow | None:
    _check_key(key)
    row = (
        await session.execute(
            select(ProjectState).where(
                ProjectState.project_id == project_id, ProjectState.key == key
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    return ProjectStateRow(
        key=row.key, value=row.value, revision=row.revision, updated_at=row.updated_at
    )


async def put_project_state(
    session: AsyncSession,
    project_id: uuid.UUID,
    key: str,
    value: Any,
    *,
    expected_revision: int,
) -> int:
    """Write the marker if its revision is ``expected_revision`` (0: it must not exist yet).

    Returns the new revision. A stale revision raises :class:`RecordRevisionConflict`; the check
    and the write are one statement, so two writers cannot both win.
    """
    _check_key(key)
    if expected_revision == 0:
        inserted = await session.execute(
            pg_insert(ProjectState)
            .values(project_id=project_id, key=key, value=value, revision=1)
            .on_conflict_do_nothing(index_elements=['project_id', 'key'])
            .returning(ProjectState.revision)
        )
        if inserted.scalar_one_or_none() is None:
            msg = f'{key} already exists'
            raise RecordRevisionConflict(msg)
        return 1
    updated = await session.execute(
        update(ProjectState)
        .where(
            ProjectState.project_id == project_id,
            ProjectState.key == key,
            ProjectState.revision == expected_revision,
        )
        .values(value=value, revision=ProjectState.revision + 1, updated_at=func.now())
        .returning(ProjectState.revision)
    )
    revision = updated.scalar_one_or_none()
    if revision is None:
        msg = f'{key} is not at revision {expected_revision}'
        raise RecordRevisionConflict(msg)
    return revision


async def modify_project_state(
    session: AsyncSession,
    project_id: uuid.UUID,
    key: str,
    change: Callable[[Any | None], Any],
) -> Any:
    """Read, change and write a marker, retrying when another writer got in between.

    ``change`` receives the current value (``None`` when absent) and returns the new one; it runs
    again on a retry, so it must be pure. Each attempt is its own statement pair under the
    caller's transaction (READ COMMITTED), so a retry sees the other writer's commit.
    """
    for _ in range(_PROJECT_STATE_RETRIES):
        current = await get_project_state(session, project_id, key)
        value = change(None if current is None else current.value)
        try:
            await put_project_state(
                session,
                project_id,
                key,
                value,
                expected_revision=0 if current is None else current.revision,
            )
        except RecordRevisionConflict:
            continue
        return value
    msg = f'{key} kept changing; gave up after {_PROJECT_STATE_RETRIES} attempts'
    raise RecordRevisionConflict(msg)


async def load_project_state(
    session: AsyncSession, project_id: uuid.UUID, key: str, body: Any, *, revision: int
) -> None:
    """The 0.6.0 upgrade's write: the marker at the given revision; an existing one raises."""
    _check_key(key)
    if revision < 1:
        msg = 'revision starts at 1'
        raise ValueError(msg)
    session.add(ProjectState(project_id=project_id, key=key, value=body, revision=revision))
    await session.flush()


__all__ = [
    'LABEL_OPERATION_KINDS',
    'HoldoutFreezeLoad',
    'HoldoutFreezeRow',
    'LabelOperationRow',
    'ProjectStateRow',
    'RecordNotFoundError',
    'RecordRevisionConflict',
    'class_op_counts',
    'create_label_operation',
    'crop_ids_propagated_by',
    'current_holdout_freeze',
    'delete_operation_opinions',
    'forget_holdout_freeze',
    'freeze_holdout',
    'get_label_operation',
    'get_project_state',
    'kinds_of_operations',
    'list_holdout_freezes',
    'list_label_operations',
    'load_holdout_freezes',
    'load_project_state',
    'lock_label_operation_status',
    'modify_project_state',
    'new_label_operation_id',
    'opinion_keys_of_operation',
    'prune_label_operations',
    'put_project_state',
    'save_label_operation',
]
