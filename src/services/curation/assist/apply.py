"""Apply a run's proposed class to the scope: the one path from a suggestion to labels.

An explicit user action with a dry-run count first. It is a person's action: the write is one
recorded label operation (``write_recorded``, the writer ``PUT /crops/batch_label`` uses), so each
member gets a ``class_set`` claim under one operation id, the label wins over every opinion in the
fold and ``POST /label_ops/{op_id}/undo`` takes it back. It acts on the scope's *current* members,
refuses when the scope is not the one the run saw (``scope_changed``), and leaves every member whose
class is locked (a person's class, a validated import's, the holdout) alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.services.curation.assist.class_locks import split_by_class_lock
from src.services.curation.assist.proposal_models import AssistApplyRequest, AssistApplyResponse
from src.services.curation.assist.scope_now import current_members, scope_now
from src.services.curation.class_registry_names import registry_item_class
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from opensearchpy import AsyncOpenSearch

    from src.services.curation.assist.models import AssistRunState

SAME_SCOPE_JACCARD = 0.9
"""Overlap below which the scope is not the one the run saw."""
WRITER = 'human:assist_apply'


async def _registry_class(class_name: str) -> tuple[int, str]:
    found = await registry_item_class(class_name)
    if found is not None:
        return found
    raise rejection(
        409,
        'class_not_in_registry',
        f'{class_name!r} is not a class of this project; create it first',
        class_name=class_name,
    )


@dataclass(frozen=True)
class AppliedClass:
    eligible: list[str]
    skipped_locked: int
    updated_ids: list[str]
    op_id: str | None
    """The label operation of the write; ``None`` on a dry run or with nothing to write."""


async def apply_class(
    member_ids: Sequence[str], *, class_id: int, class_name: str, write: bool
) -> AppliedClass:
    """Label the members whose class is not locked as one recorded operation (counting only, with
    ``write=False``). Members that no longer exist count as skipped."""
    eligible, _locked = await split_by_class_lock(member_ids)
    skipped = len(set(member_ids)) - len(eligible)
    if not write or not eligible:
        return AppliedClass(eligible, skipped, [], None)
    spec = {
        'kind': 'label',
        'class_id': class_id,
        'class_name': class_name,
        'label_source': 'human',
        'writer': WRITER,
    }
    out = await write_recorded(
        eligible,
        op=NewLabelOp(
            kind='label',
            writer=WRITER,
            class_name=class_name,
            class_id=class_id,
            label_source='human',
            target='crop_ids',
            selected=len(eligible),
        ),
        build_for=builder_for(spec),
        job_id=None,
    )
    return AppliedClass(eligible, skipped, out['updated_ids'], out['op_id'])


async def apply_proposal(
    opensearch: AsyncOpenSearch,
    run_id: str,
    state: AssistRunState,
    body: AssistApplyRequest,
    *,
    before: list[str] | None,
) -> AssistApplyResponse:
    members = await current_members(opensearch, state.request)
    if members is None:
        raise rejection(
            409,
            'run_has_no_scope',
            'this run has no cluster or sub-cluster scope to apply a class to',
            run_id=run_id,
        )
    class_id, class_name = await _registry_class(body.class_name)
    now = await scope_now(opensearch, state.request, before=before, members=members)
    if now is None:
        raise rejection(409, 'run_has_no_scope', 'this run kept no scope members', run_id=run_id)
    if now.jaccard < SAME_SCOPE_JACCARD and not body.allow_changed_scope:
        raise rejection(
            409,
            'scope_changed',
            f'only {now.jaccard:.0%} of the scope is what the run saw (a re-refine or relabel '
            'moved items); run again, or set allow_changed_scope',
            run_id=run_id,
            scope_now=now.model_dump(),
        )
    applied = await apply_class(
        members, class_id=class_id, class_name=class_name, write=not body.dry_run
    )
    return AssistApplyResponse(
        dry_run=body.dry_run,
        class_name=class_name,
        selected=len(applied.eligible),
        skipped_locked=applied.skipped_locked,
        updated=len(applied.updated_ids),
        updated_ids=applied.updated_ids,
        scope_now=now,
    )


__all__ = ['SAME_SCOPE_JACCARD', 'WRITER', 'AppliedClass', 'apply_class', 'apply_proposal']
