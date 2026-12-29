"""The re-read job (``region_text_reread``): read the text of the accepted boxes of a library again
with the profile's reader.

A text read, not a re-verification. For the items of the filter it cuts each accepted stored box out
of its photo, reads it with the profile's OCR reader and writes the reading as an ``ocr`` row of
``box_texts``, then refolds the item. That includes the boxes of an item whose region set a person
or an import validated: a machine reading is a write to the box's text aspect only. It never writes
a claim, a ``region_boxes`` row, a region result, a box's geometry, class or state, or a ledger
status, and it never calls the VLM or the region worker. A reading a person or an import typed is
never replaced (the box is skipped), and the fold ranks it above any machine reading anyway.

A box with no stored row (a person's drawing, a validated import's box) has nowhere to keep a machine
reading; it is counted as ``claim_only``. Import plate boxes as ``suggestion`` and accept them to
have them read.

The job reads pages of items in key order. For each page, with no transaction open, it reads the
boxes one after another (the engine has its own back-pressure); then in one transaction it locks the
items, checks that each box is still the one it read, and writes the readings through
:func:`~src.services.record.apply.apply` (the plate-text gate sits inside it, so a library whose
mode is ``off`` stores nothing). The engine being down or busy fails the job, which retries: a run
that finished with no reading because the engine was down would be a fail-open. A reading with no
valid text writes no row, so an older ``ocr`` row of the box stays.

The job is pausable and runs in slices. Its checkpoint holds the last item key, the run id and the
running counts; a resumed delivery adds to the same ``region_text_runs`` row, which is closed with the
counts only when the last page is done. Counts and codes only; no reading is logged or put in a job
row (the filter never carries text: the route refuses the text fields). Counts of the run:
``items`` (covered), ``boxes_read`` (the reader answered: ``confident`` + ``partial`` + ``none``),
``typed_skipped``, ``claim_only``, ``changed_skipped`` (the box moved or was typed while the job
read it), ``unreadable`` (its cut could not be made).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.app.resources import job_frame_engine_pool, job_model_pool
from src.config.engine_client import queue_class_scope
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.items import lock_items
from src.db.repos.region_text import finish_run, open_run
from src.db.repos.region_text_reread import (
    ReadableBox,
    ReadableItem,
    ReadPage,
    boxes_unchanged,
    readable_boxes_page,
)
from src.db.repos.results import ResultWrite
from src.domain.item_filter import ItemFilter
from src.services.curation.derived_files import DerivedPhoto
from src.services.curation.item_cuts import ItemCuts
from src.services.curation.item_selection import filter_where
from src.services.curation.plate_text_mode import project_mode, region_text_marked, text_admitted
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.cascade_detect.sanity import source_norm_to_crop_norm
from src.services.detection.region_text import ocr_reader
from src.services.detection.region_text_read import (
    read_region_text,
    reading_rows,
    resolve_text_fields,
    text_region_box,
)
from src.services.detection.region_text_rules import RegionTextRules, region_text_rules
from src.services.jobs.bound import bound_job_project
from src.services.models import residency
from src.services.models.job_pool import model_pool_for_job
from src.services.record.apply import apply
from src.services.record.context import active_region_profile, fold_context
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile
    from src.db.queries.item_filter import FilterSql
    from src.tasks.runtime.context import JobContext

TEXT_FIELDS = ('region_text', 'item_text')
"""Filter fields that hold a reading; a job row never carries one."""

STAGE = 'reading text'
ENGINE_CLIENT = 'frame_engine'
"""The name the job's engine pool is registered under by its task module."""

COUNT_NAMES = (
    'items',
    'boxes_read',
    'confident',
    'partial',
    'none',
    'typed_skipped',
    'claim_only',
    'changed_skipped',
    'unreadable',
)


def filter_has_text(item_filter: ItemFilter) -> bool:
    """Whether the filter would put a reading into the job's parameters."""
    return any(getattr(item_filter, f) for f in TEXT_FIELDS)


@dataclass(frozen=True)
class _Plan:
    """What the profile and the filter ask of one run."""

    profile: DetectionProfile
    rules: RegionTextRules
    where: FilterSql
    reader: str
    version: str
    off: frozenset[str]
    """The models turned off when the job began."""


@dataclass(frozen=True)
class Read:
    """One box's reading: its rows (none when the reading has no valid text; two for a ``pair``
    profile whose two readers read) and its tier."""

    box: ReadableBox
    rows: list[dict[str, Any]]
    tier: str | None


def _empty_counts() -> dict[str, int]:
    return dict.fromkeys(COUNT_NAMES, 0)


def _add(counts: dict[str, int], **more: int) -> None:
    for name, n in more.items():
        counts[name] += n


async def _plan_of(ctx: JobContext, project: uuid.UUID, item_filter: ItemFilter) -> _Plan | None:
    """The run's plan, or ``None`` when nothing may be read: no profile, a profile that reads no
    text, or an plate-text mode that stores none."""
    async with ctx.session() as session:
        profile = await active_region_profile(session, project)
        mode = await project_mode(session, project)
        if profile is None or not profile.reads_text:
            return None
        if not text_admitted(mode, marked=await region_text_marked(session, project)):
            return None
        where = await filter_where(session, project, item_filter)
    reader = ocr_reader(profile)
    return _Plan(
        profile,
        region_text_rules(profile),
        where,
        reader.name,
        reader.version,
        off=await residency.turned_off(),
    )


async def _open_or_resume(
    ctx: JobContext, project: uuid.UUID, plan: _Plan
) -> tuple[uuid.UUID, int, dict[str, int]]:
    """``(run id, last item key done, counts so far)``: the checkpoint's, or a new run recorded in a
    checkpoint at once, so a delivery that fails before its first page does not open a second run."""
    saved: dict[str, Any] = dict(ctx.resume_from or {})
    if saved.get('run_id'):
        counts = {**_empty_counts(), **saved.get('counts', {})}
        return uuid.UUID(saved['run_id']), int(saved.get('after', 0)), counts
    async with ctx.session() as session:
        run_id = await open_run(
            session,
            project,
            trigger='reread',
            reader=plan.reader,
            reader_version=plan.version,
            created_by='job',
            job_id=ctx.job_id,
            params={},
        )
    counts = _empty_counts()
    await ctx.checkpoint({'run_id': str(run_id), 'after': 0, 'counts': counts})
    return run_id, 0, counts


async def read_item(
    item: ReadableItem,
    profile: DetectionProfile,
    rules: RegionTextRules,
    ocr: PaddleOcrTextRecognizer,
    run_id: uuid.UUID,
    *,
    off: frozenset[str] = frozenset(),
) -> list[Read]:
    """Read every box of one item from cuts of its photo. A stored box is in the photo's frame and
    the reader takes the item crop's, so each box is mapped into it first. All the cuts of the item
    are asked in one engine call. The library's plate pass reads its boxes through this too."""
    cuts = ItemCuts(
        DerivedPhoto(item.image_id, item.storage_key, storage_key=item.storage_key), item.bbox
    )
    regions = [source_norm_to_crop_norm(b.bbox, item.bbox) for b in item.boxes]
    await cuts.load([text_region_box(profile, r) for r in regions])
    reads = []
    for box, region in zip(item.boxes, regions, strict=True):
        reading = await read_region_text(ocr, cuts, region, profile, off=off)
        if reading is None:
            reads.append(Read(box, [], None))
            continue
        fields = resolve_text_fields(profile, reading, rules=rules)
        if not fields.get('text'):
            reads.append(Read(box, [], 'none'))
            continue
        reads.append(Read(box, reading_rows(profile, fields, run_id), fields['text_tier']))
    return reads


async def _read_page(
    page: ReadPage, plan: _Plan, ocr: PaddleOcrTextRecognizer, run_id: uuid.UUID
) -> list[Read]:
    """The readings of a page's items, one item after the other, no transaction open."""
    reads: list[Read] = []
    for item in page.items:
        reads += await read_item(item, plan.profile, plan.rules, ocr, run_id, off=plan.off)
    return reads


async def write_reads(
    session: AsyncSession, project: uuid.UUID, reads: list[Read], counts: dict[str, int]
) -> None:
    """Write readings in the caller's transaction: lock the items, keep the boxes that are still what
    was read, and store those readings. A box that moved or was typed meanwhile counts
    ``changed_skipped``."""
    if not reads:
        return
    keys = sorted({r.box.item_key for r in reads})
    await lock_items(session, keys)
    still = await boxes_unchanged(session, [r.box for r in reads])
    kept = [r for r in reads if (r.box.item_key, r.box.box_id) in still]
    _add(counts, changed_skipped=len(reads) - len(kept))
    for r in kept:
        if r.tier is None:
            _add(counts, unreadable=1)
        else:
            _add(counts, boxes_read=1, **{r.tier: 1})
    rows = await _rows(session, [(r.box, row) for r in kept for row in r.rows])
    if rows:
        await apply(
            session,
            project,
            results=[ResultWrite('box_texts', rows)],
            item_keys=sorted({r['item_key'] for r in rows}),
            context=await fold_context(session, project),
        )


async def _rows(
    session: AsyncSession, readings: list[tuple[ReadableBox, dict[str, Any]]]
) -> list[dict[str, Any]]:
    """The ``box_texts`` rows to write, each with the key of its ``text_reader`` analyser."""
    analysers: dict[tuple[str, str], int] = {}
    rows = []
    for box, reading in readings:
        row = dict(reading)
        _, name, version = row.pop('analyser')
        if (name, version) not in analysers:
            analysers[name, version] = await get_or_create_analyser(
                session, kind='text_reader', name=name, version=version, params={}
            )
        rows.append(
            {
                'item_key': box.item_key,
                'box_id': box.box_id,
                'analyser_id': analysers[name, version],
                **row,
            }
        )
    return rows


async def run_reread_job(ctx: JobContext) -> JobResult | Yield | Paused | dict[str, int]:
    """``region_text_reread``: read the filter's accepted stored boxes, page by page, and close the
    run when the last page is done (see the module doc)."""
    async with bound_job_project(ctx) as project:
        item_filter = ItemFilter.model_validate(ctx.params.get('filter') or {})
        if filter_has_text(item_filter):
            return {'skipped': 1}
        plan = await _plan_of(ctx, project, item_filter)
        if plan is None:
            return {'skipped': 1}
        run_id, after, counts = await _open_or_resume(ctx, project, plan)
        engine = await ctx.client(ENGINE_CLIENT)
        with (
            job_frame_engine_pool(engine),
            job_model_pool(await model_pool_for_job(ctx)),
            queue_class_scope('backfill'),  # stored boxes, read again
        ):
            outcome = await _read_pages(ctx, project, plan, run_id, after, counts)
        if outcome is not None:
            return outcome
        async with ctx.session() as session:
            await finish_run(session, project, run_id, counts)
    return counts


async def _read_pages(
    ctx: JobContext,
    project: uuid.UUID,
    plan: _Plan,
    run_id: uuid.UUID,
    after: int,
    counts: dict[str, int],
) -> JobResult | Yield | Paused | None:
    """The page loop. ``None``: the last page is done; otherwise how the delivery ends early (a
    cancel, a pause, the end of the slice), the checkpoint holding where to go on."""
    ocr = PaddleOcrTextRecognizer(plan.profile)
    while True:
        if ctx.cancelled():
            return JobResult({'cancelled': True, **counts})
        if ctx.paused():
            return Paused()
        async with ctx.session() as session:
            page = await readable_boxes_page(session, project, plan.where, after=after)
        if page.last_key is None:
            return None
        reads = await _read_page(page, plan, ocr, run_id)
        _add(counts, items=page.seen, typed_skipped=page.typed_skipped, claim_only=page.claim_only)
        async with ctx.session() as session:
            await write_reads(session, project, reads, counts)
        after = page.last_key
        await ctx.checkpoint({'run_id': str(run_id), 'after': after, 'counts': counts})
        await ctx.progress(counts['items'], None, STAGE, counts)
        if ctx.slice_due():
            return Yield()
