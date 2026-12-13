"""The target's frozen test split after a combine (owner decision D6, card decision D11).

``preserve_union`` keeps every item that was test in any source as test: the freezes were written
while copying (a carried freeze, or one the page's second pass made), and :func:`record_union`
records them. ``recompute`` picks a new deterministic per-class split over the target's validated
items instead (:func:`recompute`). Both end in the same standing freeze row, with the class counts
by class NAME."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import TYPE_CHECKING, Any

from src.db.params import chunked
from src.db.repos import combine_reads
from src.db.repos.fold_load import load_registry
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.near_dup_holdout import NO_CLASS_STRATUM, cohort_page
from src.db.repos.records import save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_combine import combine_holdout_freeze
from src.domain.fold_class import freeze_machine_class
from src.services.curation.holdout import record_standing_freeze, select_test_holdout
from src.services.projects.combine.record_copy import OPERATION_KIND
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, Act, open_operation, see_items, write_chunk
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config.projects import ProjectRecord
    from src.domain.results import RegistrySnapshot
    from src.services.record.human import Seen

NO_CLASS_NAME = 'unclassed'


def holdout_op_id(job_id: uuid.UUID) -> uuid.UUID:
    """The id of the label operation of the job's own freezes (the recompute; D8)."""
    return uuid.uuid5(job_id, 'holdout')


def _names(registry: RegistrySnapshot) -> dict[int, str]:
    return {c.class_id: c.name for c in registry.classes}


async def _freeze(
    crop_ids: list[str], spec: dict[str, Any], per_class: dict[str, int], job_id: uuid.UUID
) -> uuid.UUID | None:
    """The standing freeze row; the job runs bound to the target, which ``record_standing_freeze``
    reads."""
    if not crop_ids:
        return None
    async with async_session_factory()() as session:
        row = await record_standing_freeze(
            session,
            crop_ids=crop_ids,
            cohort_spec=spec,
            per_class_counts=per_class,
            source=f'combine:{job_id}',
            frozen_by='combine',
        )
    return row.id


async def _counts_by_name(target: ProjectRecord, crop_ids: Sequence[str]) -> dict[str, int]:
    """The frozen items per class NAME, read from the folded state of the target."""
    assert target.id is not None
    counts: Counter[str] = Counter()
    async with async_session_factory()() as session, project_tx(session, target.id):
        keys = sorted((await item_keys_by_crop_id(session, target.id, crop_ids)).values())
        registry = await load_registry(session, target.id)
        context = await fold_context(session, target.id)
        names = _names(registry)
        for chunk in chunked(sorted(set(keys)), 1, cap=CHUNK):
            for seen in (await see_items(session, target.id, chunk, context=context)).values():
                class_id = seen.state.class_id
                counts[
                    names.get(class_id, NO_CLASS_NAME) if class_id is not None else NO_CLASS_NAME
                ] += 1
    return dict(counts)


async def record_union(
    target: ProjectRecord, ops: Sequence[uuid.UUID], job_id: uuid.UUID
) -> dict[str, Any]:
    """Record every item the job's operations froze (R10) as one standing freeze."""
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        ids = await combine_reads.frozen_crop_ids(session, ops)
    by_name = await _counts_by_name(target, ids) if ids else {}
    spec = {'kind': 'combine', 'job_id': str(job_id), 'holdout': 'preserve_union'}
    freeze_id = await _freeze(ids, spec, by_name, job_id)
    return {
        'holdout_items': len(ids),
        'per_class_counts': by_name,
        'freeze_record': str(freeze_id) if freeze_id else None,
    }


async def _cohort(target: ProjectRecord) -> dict[int, list[str]]:
    """Every validated item of the target (a person's, an import's or a carried one), by class id
    (:data:`NO_CLASS_STRATUM` for none): the cohort the new split is drawn from."""
    assert target.id is not None
    by_class: dict[int, list[str]] = {}
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, target.id):
            page = await cohort_page(session, target.id, after=after)
        if not page:
            return by_class
        for row in page:
            by_class.setdefault(row.class_id, []).append(row.crop_id)
        after = page[-1].item_key


def _freezer(job_id: uuid.UUID, op_id: uuid.UUID, registry: RegistrySnapshot, settings: Any) -> Any:
    def build(seen: Seen) -> Act:
        if seen.state.holdout:
            return Act()
        machine = freeze_machine_class(seen.inputs, registry, settings)
        return Act(
            combine_holdout_freeze(
                seen.view, job_id=str(job_id), machine_class=machine, op_id=str(op_id)
            )
        )

    return build


async def recompute(target: ProjectRecord, job_id: uuid.UUID) -> dict[str, Any]:
    """Choose a fresh test split: per class, a deterministic sample of the target's validated
    items (B2: an import's and a carried person's label count alike), frozen as claims of the job's
    holdout operation, then recorded. Items outside it are trained on."""
    assert target.id is not None
    by_class = await _cohort(target)
    chosen, per_class = select_test_holdout(by_class)
    op_id = holdout_op_id(job_id)
    async with async_session_factory()() as session, project_tx(session, target.id):
        registry = await load_registry(session, target.id)
        names = _names(registry)
        await open_operation(
            session,
            target.id,
            kind=OPERATION_KIND,
            created_by='combine',
            params={'job_id': str(job_id), 'holdout': 'recompute'},
            op_id=op_id,
        )
    keys = sorted((await _keys_of(target, chosen)).values())
    for chunk in chunked(sorted(set(keys)), 1, cap=CHUNK):
        async with async_session_factory()() as session, project_tx(session, target.id):
            context = await fold_context(session, target.id)
            build = _freezer(job_id, op_id, registry, context.settings)
            await write_chunk(session, target.id, chunk, build, context=context)
    async with async_session_factory()() as session, project_tx(session, target.id):
        await save_label_operation(
            session,
            target.id,
            op_id,
            status='written',
            params={
                'job_id': str(job_id),
                'holdout': 'recompute',
                'count': len(chosen),
                'finished_at': now_iso(),
            },
        )
    by_name = {
        names.get(int(k), NO_CLASS_NAME) if int(k) != NO_CLASS_STRATUM else NO_CLASS_NAME: v
        for k, v in per_class.items()
    }
    spec = {'kind': 'combine', 'job_id': str(job_id), 'holdout': 'recompute'}
    freeze_id = await _freeze(chosen, spec, by_name, job_id)
    return {
        'holdout_items': len(chosen),
        'per_class_counts': by_name,
        'freeze_record': str(freeze_id) if freeze_id else None,
    }


async def _keys_of(target: ProjectRecord, crop_ids: Sequence[str]) -> dict[str, int]:
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        return await item_keys_by_crop_id(session, target.id, crop_ids)


__all__ = ['holdout_op_id', 'recompute', 'record_union']
