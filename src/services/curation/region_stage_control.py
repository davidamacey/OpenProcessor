"""Pause, resume and report the region stage of one project.

The pause is the file ``region_stage_paused.flag`` in the project's state
directory (the mechanism the pipeline pause already uses, read by the same
workers): the region worker fetches nothing for the project and hands back
items it already holds before their segmenter call, so every item stays
``pending_detection``. Nothing is written to an item and nothing is lost;
resuming just removes the file. Other stages (VLM labelling, ingest) keep
running. Items the crop gate skipped sit in ``no_region_box`` with
``region_gate_skip`` set; the state carries the reprocess request that re-runs
exactly those.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel

from scripts.curation._project_worker_utils import REGION_STAGE_PAUSED_FLAG_NAME
from src.config import RegionStatus, get_curation_config
from src.config.project_context import current_project, current_project_id
from src.db.queries.item_filter import item_filter_sql
from src.db.queries.totals import count_items
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.region_drain import pending_region_counts
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

GATE_COUNT_CAP = 1_000_000
GATE_COUNT_BUDGET_MS = 2_000


class RegionStageCounts(BaseModel):
    pending_detection: int
    pending_verification: int
    #: Items the gate skipped (``region_gate_skip`` set): never looked at.
    gate_skipped: int


class RegionStageState(BaseModel):
    project: str
    paused: bool
    paused_since: str | None = None
    #: The whole-pipeline pause is on too (it also holds this stage).
    pipeline_paused: bool
    counts: RegionStageCounts
    #: Body for the reprocess route that re-runs the gate-skipped items
    #: (a dry run: set ``dry_run`` false to apply).
    rerun_skipped: ReprocessRequest


def _flag(name: str) -> Path:
    return get_curation_config().project_state_dir / name


def set_region_stage_paused(paused: bool) -> None:
    flag = _flag(REGION_STAGE_PAUSED_FLAG_NAME)
    if paused:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()
    else:
        flag.unlink(missing_ok=True)


def is_region_stage_paused() -> bool:
    """Whether the bound project's region stage is paused."""
    return _flag(REGION_STAGE_PAUSED_FLAG_NAME).exists()


@contextmanager
def region_stage_held(ours: bool | None = None) -> Iterator[bool]:
    """Hold the bound project's region stage for the block and let it go after, also on an error.

    A pause the owner set before stays set: only a pause this block made is lifted. ``ours`` is what
    an earlier run of the same block recorded (``True``: it made the flag, so a run that resumes after
    a crash still lifts it); ``None`` decides from the flag as found. Yields whether this block owns
    the pause, for the caller to record."""
    was_paused = is_region_stage_paused()
    owns = (not was_paused) if ours is None else ours
    if not was_paused:
        set_region_stage_paused(True)
    try:
        yield owns
    finally:
        if owns:
            set_region_stage_paused(False)


def rerun_skipped_request() -> ReprocessRequest:
    return ReprocessRequest(
        targets=ReprocessTargets(
            filter=ReprocessFilter(
                region_status=[RegionStatus.NO_REGION_BOX.value], region_gate_skipped=True
            )
        ),
        scopes=['region'],
        dry_run=True,
    )


class GateSkippedCountError(RuntimeError):
    """The gate-skipped count ran over its budget: no number is served in its place."""


async def gate_skipped_items(session: AsyncSession, project_id: uuid.UUID) -> int:
    f = ItemFilter(region_gate_skipped=True)
    where = item_filter_sql(f, await resolve_scope(session, project_id, f))
    async with project_tx(session, project_id):
        total = await count_items(
            session, project_id, where, cap=GATE_COUNT_CAP, budget_ms=GATE_COUNT_BUDGET_MS
        )
    if total.unknown:
        raise GateSkippedCountError(f'the gate-skipped count took over {GATE_COUNT_BUDGET_MS} ms')
    return total.n


async def region_stage_state(session: AsyncSession) -> RegionStageState:
    """The stage's flag, its waiting work (the items the worker would fetch, by region status) and
    the gate-skipped items, read from the record.

    Raises:
        GateSkippedCountError: the gate-skipped count ran over its budget.
    """
    cfg = get_curation_config()
    project_id = current_project_id()
    pending_detection, pending_verification = await pending_region_counts(session)
    flag = _flag(REGION_STAGE_PAUSED_FLAG_NAME)
    since = datetime.fromtimestamp(flag.stat().st_mtime, UTC).isoformat() if flag.exists() else None
    return RegionStageState(
        project=cfg.project_slug,
        paused=since is not None,
        paused_since=since,
        pipeline_paused=current_project().record.paused_at is not None,
        counts=RegionStageCounts(
            pending_detection=pending_detection,
            pending_verification=pending_verification,
            gate_skipped=await gate_skipped_items(session, project_id),
        ),
        rerun_skipped=rerun_skipped_request(),
    )


__all__ = [
    'GateSkippedCountError',
    'RegionStageCounts',
    'RegionStageState',
    'gate_skipped_items',
    'is_region_stage_paused',
    'region_stage_held',
    'region_stage_state',
    'rerun_skipped_request',
    'set_region_stage_paused',
]
