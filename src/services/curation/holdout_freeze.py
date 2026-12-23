"""The curated test-holdout freeze (``POST /test_holdout/freeze``) and the holdout stats.

The cohort is read from the record (validated items, whoever validated them, in item-key pages; an item with no
class is a stratum of its own) and
selected by :func:`~src.services.curation.holdout.select_test_holdout` (the single canonical
algorithm); the near-duplicates of the selection join it (``leak_closure``). One transaction
then writes the ``holdout_freezes`` row, the operation of the act (its id is the freeze's id,
status ``writing``) and the move rows; the selected set is the snapshot the row names, so it is
never selected again. The ``holdout_frozen`` claims follow in chunks (``human.write_act``), and
the operation is ``written`` at the end.

A crash leaves the operation ``writing``: the next POST continues that freeze over its stored
set, and a chunk written before appends nothing twice. The request that continues holds the
freeze row (``hold_freeze``); a second request at the same time is refused at once
(:class:`FreezeInProgressError`, 409). Correctness rests on those database locks, never on an
in-process one.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_id
from src.config.storage import storage_root_paths
from src.db.repos.class_counts import class_count_rows
from src.db.repos.export_reads import export_cohort
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.near_dup_holdout import (
    FreezeBusyError,
    cohort_page,
    hold_freeze,
    holdout_total,
    photo_reach,
    queue_on_project,
)
from src.db.repos.records import current_holdout_freeze, freeze_holdout, get_label_operation
from src.db.session import project_tx
from src.services.curation.dataset_thresholds import MIN_TEST_CROPS_PER_CLASS
from src.services.curation.export_choice import resolve_export_choice
from src.services.curation.holdout import (
    MIN_TEST_PER_CLASS,
    compute_holdout_sha,
    select_test_holdout,
    write_freeze_snapshot,
)
from src.services.near_duplicates.holdout import (
    FREEZE_OP_KIND,
    FREEZE_WRITER,
    freeze_builder,
    leak_closure,
    record_closure,
)
from src.services.record.human import open_operation, write_act


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.records import HoldoutFreezeRow
    from src.services.near_duplicates.holdout import Closure


SELECTION = 'sha1_per_class'


class HoldoutExistsError(Exception):
    """A holdout is already frozen and ``force`` was not given."""


class FreezeInProgressError(Exception):
    """Another request is writing this project's freeze right now."""


class EmptyHoldoutCohortError(Exception):
    """The selection froze nothing; a freeze that freezes nothing is never a success."""

    def __init__(self, cohort_size: int, n_classes: int) -> None:
        super().__init__(
            f'zero crops selected from a cohort of {cohort_size} across '
            f'{n_classes} classes; refusing to freeze nothing'
        )


@dataclass(frozen=True)
class FreezeResult:
    n_frozen: int
    moved_by_near_dup: int
    n_classes_covered: int
    test_holdout_sha: str
    per_class_counts: dict[str, int]
    percent: float
    min_per_class: int


@dataclass(frozen=True)
class _Plan:
    """A selection, made before the freeze row exists."""

    held_ids: list[str]
    snapshot_key: str
    closure: Closure


@dataclass(frozen=True)
class FreezePreview:
    """What a freeze would hold out, and the photos an export would then file under ``test``."""

    n_frozen: int
    moved_by_near_dup: int
    n_photos_moved: int
    n_photos_total: int
    percent: float
    min_per_class: int


@dataclass(frozen=True)
class _Choice:
    chosen: list[str]
    per_class: dict[str, int]
    closure: Closure


async def _writing_freeze(session: AsyncSession, project_id: uuid.UUID) -> HoldoutFreezeRow | None:
    """The current freeze when its operation is still ``writing`` (a crashed or running freeze)."""
    freeze = await current_holdout_freeze(session, project_id)
    if freeze is None:
        return None
    op = await get_label_operation(session, project_id, freeze.id)
    return freeze if op is not None and op.status == 'writing' else None


async def _cohort(session: AsyncSession, project_id: uuid.UUID) -> dict[int, list[str]]:
    by_class: dict[int, list[str]] = {}
    after = 0
    while page := await cohort_page(session, project_id, after=after):
        for row in page:
            by_class.setdefault(row.class_id, []).append(row.crop_id)
        after = page[-1].item_key
    return by_class


async def _choose(
    session: AsyncSession, project_id: uuid.UUID, *, percent: float, force: bool
) -> _Choice:
    """The selection and its near-duplicates; writes nothing."""
    async with project_tx(session, project_id):
        if not force and await holdout_total(session, project_id) > 0:
            raise HoldoutExistsError
        by_class = await _cohort(session, project_id)
    chosen, per_class = select_test_holdout(by_class, fraction=percent / 100.0)
    if not chosen:
        raise EmptyHoldoutCohortError(sum(len(v) for v in by_class.values()), len(by_class))
    async with project_tx(session, project_id):
        closure = await leak_closure(session, project_id, chosen)
    return _Choice(chosen, per_class, closure)


async def _select(
    session: AsyncSession, project_id: uuid.UUID, *, percent: float, force: bool
) -> _Plan:
    choice = await _choose(session, project_id, percent=percent, force=force)
    closure = choice.closure
    held_ids = sorted({*choice.chosen, *closure.moved_ids})
    cohort_spec = {
        'cohort': 'class_validated',
        'selection': SELECTION,
        'percent': percent,
        'fraction': percent / 100.0,
        'force': force,
        'selected': len(choice.chosen),
        'moved_by_near_dup': len(closure.moves),
    }
    key = await asyncio.to_thread(
        write_freeze_snapshot,
        crop_ids=held_ids,
        sha=compute_holdout_sha(held_ids),
        cohort_spec=cohort_spec,
        per_class_counts=choice.per_class,
    )
    return _Plan(held_ids, key, closure)


async def _open(session: AsyncSession, project_id: uuid.UUID, plan: _Plan) -> uuid.UUID:
    """The freeze row, its operation (same id) and the move rows, in one transaction; or the
    freeze a concurrent request opened meanwhile (queued on the project row, then read)."""
    async with project_tx(session, project_id):
        await queue_on_project(session, project_id)
        running = await _writing_freeze(session, project_id)
        if running is not None:
            return running.id
        freeze = await freeze_holdout(
            session,
            project_id,
            source='manual',
            item_count=len(plan.held_ids),
            frozen_by='api',
            snapshot_storage_key=plan.snapshot_key,
        )
        await open_operation(
            session,
            project_id,
            kind=FREEZE_OP_KIND,
            created_by=FREEZE_WRITER,
            params={'freeze_id': str(freeze.id)},
            op_id=freeze.id,
        )
        await record_closure(session, project_id, freeze.id, plan.closure)
        return freeze.id


def _read_snapshot(key: str) -> dict[str, Any]:
    with build_rooted_store(storage_root_paths()).open_read(key) as handle:
        loaded: dict[str, Any] = json.loads(handle.read())
    return loaded


async def _continue(
    session: AsyncSession, project_id: uuid.UUID, freeze_id: uuid.UUID
) -> FreezeResult:
    """Write the claims of the freeze over its stored set, holding its row for the whole act."""
    async with project_tx(session, project_id):
        try:
            await hold_freeze(session, freeze_id)
        except FreezeBusyError as exc:
            raise FreezeInProgressError from exc
        freeze = await current_holdout_freeze(session, project_id)
        if freeze is None or freeze.id != freeze_id or freeze.snapshot_storage_key is None:
            msg = f'holdout freeze {freeze_id} is no longer current'
            raise FreezeInProgressError(msg)
        snapshot = await asyncio.to_thread(_read_snapshot, freeze.snapshot_storage_key)
        op = await get_label_operation(session, project_id, freeze_id)
        if op is not None and op.status == 'writing':
            await write_act(
                project_id,
                freeze_id,
                snapshot['crop_ids'],
                freeze_builder(project_id, freeze_id),
                params=op.params,
            )
    spec = snapshot['cohort_spec']
    per_class: dict[str, int] = snapshot['per_class_counts']
    return FreezeResult(
        n_frozen=int(snapshot['n_frozen']),
        moved_by_near_dup=int(spec['moved_by_near_dup']),
        n_classes_covered=len(per_class),
        test_holdout_sha=snapshot['test_holdout_sha'],
        per_class_counts=per_class,
        percent=float(spec['percent']),
        min_per_class=MIN_TEST_PER_CLASS,
    )


async def freeze_test_holdout(
    session: AsyncSession, *, percent: float, force: bool
) -> FreezeResult:
    """Freeze a deterministic per-class ``percent`` of the validated items as the test set,
    or continue the freeze a crash left ``writing``.

    Refuses when items are already held out unless ``force``. Raises :class:`HoldoutExistsError`,
    :class:`EmptyHoldoutCohortError` or :class:`FreezeInProgressError`; a database error
    propagates and leaves either nothing or a freeze the next POST continues.
    """
    project_id = current_project_id()
    async with project_tx(session, project_id):
        running = await _writing_freeze(session, project_id)
    if running is None:
        plan = await _select(session, project_id, percent=percent, force=force)
        freeze_id = await _open(session, project_id, plan)
    else:
        freeze_id = running.id
    return await _continue(session, project_id, freeze_id)


async def preview_freeze(session: AsyncSession, *, percent: float, force: bool) -> FreezePreview:
    """What :func:`freeze_test_holdout` would do now, counted in photos too; writes nothing.

    Raises :class:`HoldoutExistsError` and :class:`EmptyHoldoutCohortError` as the freeze does.
    """
    project_id = current_project_id()
    choice = await _choose(session, project_id, percent=percent, force=force)
    moves = choice.closure.moves
    async with project_tx(session, project_id):
        keys = await item_keys_by_crop_id(session, project_id, choice.chosen)
        export = await resolve_export_choice(session, project_id, None)
        cohort = await export_cohort(session, project_id, excluded_detector_ids=export.analyser_ids)
        reach = await photo_reach(session, cohort, {*keys.values(), *(m.item_id for m in moves)})
    return FreezePreview(
        n_frozen=len({*choice.chosen, *choice.closure.moved_ids}),
        moved_by_near_dup=len(moves),
        n_photos_moved=reach.n_photos_moved,
        n_photos_total=reach.n_photos_total,
        percent=percent,
        min_per_class=MIN_TEST_PER_CLASS,
    )


async def holdout_stats(session: AsyncSession) -> dict[str, Any]:
    """Per-class test-set counts from the summary; ``deficient`` marks a class below the
    per-class minimum."""
    project_id = current_project_id()
    async with project_tx(session, project_id):
        total = await holdout_total(session, project_id)
        rows = await class_count_rows(session, project_id)
    return {
        'total': total,
        'by_class': [
            {
                'key': r.class_id,
                'doc_count': r.holdout,
                'deficient': r.holdout < MIN_TEST_CROPS_PER_CLASS,
            }
            for r in sorted(rows, key=lambda r: (-r.holdout, r.class_id))
            if r.holdout
        ],
        'min_test_per_class': MIN_TEST_CROPS_PER_CLASS,
    }
