"""The ``class_merge`` job: relabel the items of a merged class by re-folding them (15a section 7).

A class is a row of the registry, and an item's class is the fold of its claims. Merging therefore
adds no claim: the job writes ``merged_into`` on the source class (the registry row, lock rank 2)
and then walks the items whose state still names the source in keyset chunks of index X2, handing
each chunk to :func:`src.services.record.apply.apply` with no new input. The fold resolves
``merged_into`` and ``store_states`` writes the changed rows with their summary deltas, so the
``_now`` counts stay equal to the ``GROUP BY`` of ``item_state``. A chunk is one transaction; a
chunk that runs twice folds the same inputs to the same state and writes nothing the second time,
so a job that was killed and delivered again resumes by reading the items still on the source.

Nothing here copies a class id or a class name into a search index.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.ingest_profiles import ingest_primary_name
from src.config.project_context import current_project_id
from src.db.repos.classes import ClassItemCounts, class_item_chunk, class_item_counts
from src.db.session import project_tx
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.classes.registry import get_class_registry
from src.services.detection.profile_registry import get_active_region_profile
from src.services.detection.region_text import active_confusables
from src.services.record.apply import FoldContext, apply


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.fold_load import BoxReading
    from src.domain.results import MachineText
    from src.tasks.runtime.context import JobContext

CHUNK_ITEMS = 1000
"""Items folded per transaction: the size of every bulk writer of the record."""
MAX_PASSES = 3
"""A fold that began before the registry commit may still store the source id once; a second pass
over the source's items finds it. A source that is not empty after this many passes fails the job."""


class ClassMergeError(RuntimeError):
    """The merge cannot run or did not finish; the job fails with this message."""


async def class_counts(session: AsyncSession, class_id: int) -> ClassItemCounts:
    """The bound project's item counts of one class (holdout, to relabel, validated), read from
    the summary in a short transaction: the merge dry run and the deprecate guard call it."""
    project = current_project_id()
    async with project_tx(session, project):
        return await class_item_counts(session, project, class_id)


def _no_text_consensus(_readings: Sequence[BoxReading]) -> MachineText | None:
    """The reading consensus is not in the fold yet (``fold_load`` says its wiring lane moves it):
    an item with box readings fails the merge instead of being folded with a wrong text."""
    raise ClassMergeError('an item with box readings cannot be re-folded: the consensus is unwired')


def fold_context() -> FoldContext:
    """The deployment values of the fold, read as the writers of the record read them."""
    profile = get_active_region_profile()
    human = (
        {}
        if profile is None
        else {
            'human_detector_name': profile.human_detector_name,
            'human_detector_version': profile.human_detector_version,
        }
    )
    settings = FoldSettings(
        ingest_primary_name(),
        DEFAULT_PRECEDENCE,
        confusables=tuple(active_confusables().items()),
        **human,
    )
    return FoldContext(settings, _no_text_consensus)


async def _prepare_registry(
    ctx: JobContext, project: uuid.UUID, source_id: int, target_id: int
) -> int:
    """Refuse a source with frozen holdout items, then write ``merged_into`` once (both are
    idempotent, so a delivery that follows a kill continues). Returns the items to relabel."""
    async with ctx.session() as session:
        counts = await class_item_counts(session, project, source_id)
    if counts.holdout:
        raise ClassMergeError(
            f'cannot merge class {source_id}: {counts.holdout} frozen test_holdout item(s) '
            'would be relabeled'
        )
    registry = get_class_registry()
    doc = await registry.snapshot()
    source = doc.get(source_id)
    if source is None or doc.get(target_id) is None:
        raise ClassMergeError(f'class {source_id} or {target_id} is not in the registry')
    if source.merged_into != target_id:
        await registry.merge_class(source_id, target_id)
    return counts.relabel


async def _relabel_pass(
    ctx: JobContext, project: uuid.UUID, source_id: int, context: FoldContext
) -> tuple[int, bool]:
    """Fold every item still on ``source_id``, human-validated ones last. Returns the items
    folded and whether a cancel stopped the pass."""
    folded = 0
    for validated in (False, True):
        after: tuple[dt.datetime, uuid.UUID] | None = None
        while True:
            if ctx.cancelled():
                return folded, True
            async with ctx.session() as session:
                page = await class_item_chunk(
                    session, project, source_id, validated=validated, after=after, limit=CHUNK_ITEMS
                )
                if not page:
                    break
                outcome = await apply(
                    session, project, item_keys=[key for key, _, _ in page], context=context
                )
            folded += len(outcome.locked)
            _, updated_at, crop_id = page[-1]
            after = (updated_at, crop_id)
            await ctx.progress(folded, None, 'relabel')
            if len(page) < CHUNK_ITEMS:
                break
    return folded, False


async def run_class_merge(ctx: JobContext, context: FoldContext) -> dict[str, Any]:
    """The job body: ``{source_id, target_id, relabelled, cancelled}``.

    ``ctx.params`` carries ``source_id`` and ``target_id``. The exclusive group of the job kind
    keeps one merge per project running, and the registry lock orders it against a rename.
    """
    project = ctx.project_id
    if project is None:
        raise ClassMergeError('a class merge runs inside a project')
    source_id = int(ctx.params['source_id'])
    target_id = int(ctx.params['target_id'])
    expected = await _prepare_registry(ctx, project, source_id, target_id)
    await ctx.progress(0, expected, 'relabel')
    relabelled = 0
    for _ in range(MAX_PASSES):
        folded, cancelled = await _relabel_pass(ctx, project, source_id, context)
        relabelled += folded
        if cancelled:
            return _result(source_id, target_id, relabelled, cancelled=True)
        async with ctx.session() as session:
            left = (await class_item_counts(session, project, source_id)).total
        if not left:
            await ctx.progress(relabelled, relabelled, 'relabel', force=True)
            return _result(source_id, target_id, relabelled, cancelled=False)
    raise ClassMergeError(f'class {source_id} still has {left} item(s) after {MAX_PASSES} passes')


def _result(source_id: int, target_id: int, relabelled: int, *, cancelled: bool) -> dict[str, Any]:
    return {
        'source_id': source_id,
        'target_id': target_id,
        'relabelled': relabelled,
        'cancelled': cancelled,
    }
