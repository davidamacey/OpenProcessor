"""Exclude and restore: the labeler's Ignore and its Undo, as claims.

Excluding writes an ``excluded`` claim; the fold then drops the item's class validation (an
excluded item is never a training label) and every cluster reader filters the flag, so the item's
placement is left alone. Restoring writes a ``restored`` claim, the one way back (M2): the class
decision the person made before is still in the log, so it stands again, and nothing was copied
aside to remember it. Both are bulk acts of one operation each, in chunks of 1,000, and both
change the item's rank among its photo's items (an excluded item leaves the ranking), so the
chunks lock the whole photo (:func:`~src.services.record.human.lock_scope`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.config.project_context import current_project_id
from src.domain import claim_builders
from src.services.record.human import Act, run_act
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.human import ActResult, Builder, Seen

Target = Literal['crop_ids', 'selection']

EXCLUDE_WRITER = 'human:batch_exclude_crops'
RESTORE_WRITER = 'human:batch_unexclude_crops'


@dataclass(frozen=True)
class ExclusionResult:
    changed: list[str]
    """Wire ids of the items the act wrote a claim for."""
    missing: list[str]
    """Wire ids that no longer name an item (deleted while the person decided)."""
    op_id: str | None
    """The operation to undo (``POST /label_ops/{op_id}/undo``); ``None`` when the act wrote nothing."""


def _result(done: ActResult) -> ExclusionResult:
    return ExclusionResult(
        list(done.written), list(done.missing), str(done.op_id) if done.written else None
    )


def exclude_builder(reason: str, op_id: str) -> Builder:
    """Excluding an excluded item writes again, so the reason and the time are the newest."""

    def build(seen: Seen) -> Act:
        return Act(claims=claim_builders.exclude(seen.view, reason=reason, op_id=op_id))

    return build


def restore_builder(op_id: str) -> Builder:
    """An item that is not excluded has nothing to restore: it is skipped, not written."""

    def build(seen: Seen) -> Act:
        if not seen.state.excluded:
            return Act()
        return Act(claims=claim_builders.restore(seen.view, op_id=op_id))

    return build


def _record_params(
    writer: str, selected: int, target: Target, extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The fields of a readable :class:`~src.services.curation.label_ops.store.LabelOpRecord`, so
    the operation lists in the label history and ``POST /label_ops/{op_id}/undo`` can read it."""
    return {
        'writer': writer,
        'at': now_iso(),
        'target': target,
        'selected': selected,
        **(extra or {}),
    }


async def exclude_items(
    crop_ids: Sequence[str], *, reason: str, target: Target = 'crop_ids'
) -> ExclusionResult:
    """Exclude the items from training and clustering as one operation (undo it by its id)."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return exclude_builder(reason, op_id)

    done = await run_act(
        current_project_id(),
        crop_ids,
        kind='exclude',
        created_by=EXCLUDE_WRITER,
        params=_record_params(EXCLUDE_WRITER, len(crop_ids), target, {'reason': reason}),
        build_for=build_for,
        ranked=True,
    )
    return _result(done)


async def restore_items(crop_ids: Sequence[str], *, target: Target = 'crop_ids') -> ExclusionResult:
    """Reverse an exclusion as one operation; items that are not excluded are left alone."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return restore_builder(op_id)

    done = await run_act(
        current_project_id(),
        crop_ids,
        kind='unexclude',
        created_by=RESTORE_WRITER,
        params=_record_params(RESTORE_WRITER, len(crop_ids), target),
        build_for=build_for,
        ranked=True,
    )
    return _result(done)
