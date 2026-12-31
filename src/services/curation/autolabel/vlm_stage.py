"""The VLM stage of an auto-label run: label the unvalidated items in chunks and write the
answers with a concurrent human edit always winning."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.services.curation.assist.chunk import suggested_name
from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.autolabel.progress import PauseRequestedError
from src.services.curation.autolabel.run_params import labeler_resolution_args
from src.services.curation.autolabel.run_state import Run, start_stage
from src.services.curation.autolabel.run_vlm import job_endpoint, require_item_attributes
from src.services.curation.autolabel.selection import SelectionCursor, count_unvalidated_remaining
from src.services.curation.vlm_batch import fail_on_rejection
from src.services.curation.vlm_class_batch import (
    ChunkResult,
    VlmContext,
    chunk_crops,
    class_context,
    opinions_from_predictions,
)
from src.services.curation.vlm_record_write import (
    read_crops,
    write_assist_answers,
    write_vlm_opinions,
)
from src.services.curation.vlm_rows import assist_answer_row
from src.services.labeling.run_labeler import get_vlm_labeler, resolve_pack
from src.services.labeling.vlm_factory import assert_may_connect
from src.services.labeling.vlm_models import VlmRequestRejectedError
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from src.db.queries.item_filter import FilterSql

logger = get_logger(__name__)


async def _build_vlm_context(
    *,
    prompt_pack: str | None,
    prompt_pack_revision: int | None,
    prompt_pack_omitted: bool,
    vlm: str | None,
    acknowledge_external: bool,
    vlm_endpoint: str | None,
    vlm_endpoint_revision: int | None,
    vlm_resolved: bool,
    attributes: bool = False,
) -> tuple[VlmContext, RunMeta | None]:
    # When the request omitted ``prompt_pack`` the labeler resolves against ``None``/``None``
    # -- always "whatever is active right now" -- never the echoed name/revision, which can
    # go stale between request time and here.
    labeler_pack, labeler_revision = labeler_resolution_args(
        prompt_pack, prompt_pack_revision, prompt_pack_omitted=prompt_pack_omitted
    )
    pack = resolve_pack(labeler_pack, labeler_revision)
    if attributes:
        require_item_attributes(pack)
    endpoint = await job_endpoint(
        vlm=vlm,
        acknowledge_external=acknowledge_external,
        pack=pack,
        pinned_name=vlm_endpoint,
        pinned_revision=vlm_endpoint_revision,
        resolved=vlm_resolved,
    )
    if endpoint is not None:
        await assert_may_connect(endpoint)
    labeler = get_vlm_labeler(
        labeler_pack, labeler_revision, endpoint=endpoint, usage_source='autolabel'
    )
    ctx = await class_context(labeler, revision=labeler_revision)
    if not attributes:
        return ctx, None
    identity = labeler.identity
    meta = RunMeta(
        run_id=str(uuid.uuid4()),
        created_at=now_iso(),
        vlm_endpoint=identity.endpoint_ref,
        vlm_model=identity.model,
        prompt_pack=pack.name,
        prompt_pack_revision=labeler_revision,
    )
    return ctx, meta


async def _label_chunk(ctx: VlmContext, ids: list[str], meta: RunMeta | None) -> ChunkResult:
    crops_by_id = await read_crops(ids)
    crops = await chunk_crops(crops_by_id, ctx)
    unreadable = len(ids) - len(crops)
    # No item classes yet (a fresh project, or only the region class): nothing to label as.
    if not crops or not ctx.class_names:
        return ChunkResult(0, 0, [], unreadable=unreadable)
    if meta is None:
        preds = await ctx.labeler.label_or_propose_batch(
            crops, ctx.class_names, class_catalog=ctx.class_catalog
        )
    else:
        preds = await ctx.labeler.assist_batch(
            crops, ctx.class_names, class_catalog=ctx.class_catalog
        )
    updates_by_id, proposals = opinions_from_predictions(preds, ctx)
    if updates_by_id:
        await write_vlm_opinions(ctx, updates_by_id, crops_by_id)
    if meta is not None:
        await write_assist_answers(
            meta,
            {
                p.img_id: assist_answer_row(
                    meta,
                    class_name=suggested_name(updates_by_id.get(p.img_id), p),
                    class_confidence=p.confidence,
                    attributes=p.attributes,
                )
                for p in preds
                if p.failure is None
            },
            crops_by_id,
        )
    failed = sum(1 for p in preds if getattr(p, 'failure', None) == 'request_failed')
    return ChunkResult(len(preds), len(updates_by_id), proposals, failed, unreadable)


async def _label_all(
    run: Run,
    ctx: VlmContext,
    cursor: SelectionCursor,
    *,
    total: int,
    batch_size: int,
    concurrency: int,
    meta: RunMeta | None,
) -> ChunkResult:
    """Label the selection in chunks, a page read per chunk. The VLM is the dominant cost at scale
    (often hours), so progress is reported per chunk and an operator cancel is checked between
    chunks."""
    start_stage(run, 'vlm', total=total)
    results: list[ChunkResult] = []
    stop: type[BaseException] | None = None
    refusal: VlmRequestRejectedError | None = None

    async def worker() -> None:
        # A bounded set of workers pulls chunks, so a million-crop sweep is never a million
        # tasks. A cancel or pause stops the taking of new chunks; chunks in flight finish.
        nonlocal stop, refusal
        while refusal is None:
            if run.progress is not None:
                if run.progress.cancelled:
                    stop = asyncio.CancelledError
                    return
                if run.progress.paused:
                    stop = PauseRequestedError
                    return
            chunk = await cursor.take(batch_size)
            if not chunk:
                return
            try:
                results.append(await _label_chunk(ctx, chunk, meta))
            except VlmRequestRejectedError as exc:
                # Not out of the group from here: that would cancel the chunks in flight and
                # drop the answers they are about to be paid for.
                refusal = exc
                return
            if run.progress is not None:
                run.progress.advance(len(chunk))

    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, max(1, total))):
            group.create_task(worker())
    if refusal is not None:
        raise refusal
    if stop is not None:
        raise stop
    return ChunkResult(
        sum(r.predicted for r in results),
        sum(r.updated for r in results),
        [p for r in results for p in r.proposals],
        sum(r.failed for r in results),
        sum(r.unreadable for r in results),
    )


@dataclass(frozen=True)
class VlmStageResult:
    """What the VLM stage reports back to the run."""

    stage: dict[str, Any]
    remaining: int


async def run_vlm_stage(
    run: Run,
    *,
    cursor: SelectionCursor,
    scope: FilterSql,
    selected: int,
    batch_size: int,
    concurrency: int,
    context_args: dict[str, Any],
    attributes: bool = False,
) -> VlmStageResult:
    ctx, meta = await _build_vlm_context(attributes=attributes, **context_args)
    async with fail_on_rejection(ctx.labeler):
        labeled = await _label_all(
            run,
            ctx,
            cursor,
            total=selected,
            batch_size=batch_size,
            concurrency=concurrency,
            meta=meta,
        )
    if cursor.taken and ctx.class_names and labeled.failed + labeled.unreadable >= cursor.taken:
        # Every selected crop failed: a "completed" run with predicted 0 would read as
        # "nothing to do". Fail closed with the counts.
        msg = (
            f'the VLM stage labeled nothing: {labeled.failed} request(s) failed and '
            f'{labeled.unreadable} crop image(s) could not be read, of {cursor.taken} '
            'selected. Check that the VLM endpoint is reachable and the source images are '
            'mounted in the worker.'
        )
        raise RuntimeError(msg)
    start_stage(run, 'finalize')
    remaining = await count_unvalidated_remaining(scope)
    # How often the synonym/fuzzy force-fit was skipped: low-confidence replies fall through
    # to ``vlm_unmatched`` with the raw label kept for downstream clustering.
    logger.info(
        'pipeline_force_fit_bypass',
        attempted=ctx.force_fit_bypass['attempted'],
        low_conf_skipped=ctx.force_fit_bypass['low_conf_skipped'],
    )
    stage = {
        'predicted': labeled.predicted,
        'updated': labeled.updated,
        'failed': labeled.failed,
        'unreadable': labeled.unreadable,
        'new_class_proposals': labeled.proposals[:50],
        'new_class_proposals_total': len(labeled.proposals),
        'force_fit_bypass': dict(ctx.force_fit_bypass),
    }
    return VlmStageResult(stage, remaining)
