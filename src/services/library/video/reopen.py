"""The nightly pass that opens the videos a refusal of their analysis left waiting, once the cause is gone.

A video whose analysis cannot run its task set is refused, not retried: the ledger row of ``video_analysis`` is
``failed`` with a code (``video_choice_invalid``, ``model_missing``, ``video_engine_lacks_tasks``,
``video_tasks_rejected``, ``would_drop_outputs``) and leaves the dispatcher's walk. An automatic re-analysis that
would have dropped stored outputs left a ``video_reanalysis`` row ``skipped``. This pass reads both kinds by the
partial index of the refusals, a keyset page at a time and one statement per page, resolves each distinct stored
choice of a page once against the model facts and the engines' ``Status``, and

* sets the ``video_analysis`` row ``pending`` when the choice can run now (the dispatcher queues it again);
* deletes a ``video_reanalysis`` skip row when the re-analysis no longer loses anything (the outdated read or the
  backfill finds the video again).

At most :data:`REOPEN_PER_NIGHT` rows are looked at in a night. A night starts where the last one stopped (a cursor
in the library's ``project_state`` row, per kind) and wraps round to the start, so rows that stay refused cannot hold back the rows
after them. A refusal the engine made of a video's tasks (``video_tasks_rejected``) is opened again only when what it
was made under changed: the choice, the detectors the server offers or the engines' task versions
(``library_videos.refusal_basis``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

from src.clients import video_engine as engine_client
from src.config.env import EnvError
from src.config.video_engine import VideoEngineSettings, analysis_enabled
from src.core.logging import get_logger
from src.db.repos import settings as settings_repo, video_reanalysis_reads as reads
from src.db.repos.analysers import LedgerEntry, forget_ledger, record_ledger
from src.db.repos.config import RevisionConflictError
from src.services.curation import video_processing_facts
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.library.video import analyse_choice as choice_rules
from src.services.library.video.register import ANALYSER_KIND, video_analyser


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

REOPEN_PAGE: Final = 100
CURSOR_KEY: Final = 'video_reopen_cursor'
"""The library's ``project_state`` key: one value per kind of refusal, the ``photo_key`` the last night stopped at."""
TASKS_REJECTED: Final = 'video_tasks_rejected'
REOPEN_PER_NIGHT: Final = 1_000


async def _inputs(ctx: JobContext, project: uuid.UUID) -> choice_rules.ChoiceInputs | None:
    """The library's video choice and the model facts, or ``None`` when they cannot be read now (nothing is
    opened: the cause of every refusal is not known)."""
    try:
        async with ctx.session() as session:
            return await choice_rules.choice_inputs(session, project)
    except (
        StoredChoiceInvalidError,
        IngestProfileUnresolvedError,
        video_processing_facts.ModelUnreadableError,
    ):
        return None


def _key(row: reads.VideoChoiceRow) -> str:
    return json.dumps(
        [
            row.requested_choice,
            row.analysed_choice,
            row.analysed_stages,
            row.sample_every_s,
            row.confirmed_losses,
            row.reason,
            row.refusal_basis,
            choice_rules.starts_from_zero(row),
        ],
        sort_keys=True,
    )


def _engine_can_run(
    statuses: Sequence[engine_client.ReplicaStatus], plan: choice_rules.RunChoice
) -> bool:
    """Whether a ready engine runs the plan's task set (the same rule the job picks a replica by)."""
    stated = not choice_rules.runs_fixed_set(plan)
    return any(s.runs_tasks(stated=stated) for s in statuses)


async def reopen_choice_refusals(
    ctx: JobContext,
    project: uuid.UUID,
    *,
    should_stop: Callable[[], bool],
) -> int:
    """Open up to :data:`REOPEN_PER_NIGHT` refused videos whose cause is gone; the number opened. ``should_stop``:
    the run's time limit or a cancel."""
    if not analysis_enabled():
        return 0
    inputs = await _inputs(ctx, project)
    if inputs is None:
        return 0
    try:
        urls = VideoEngineSettings.from_env().urls
    except EnvError as exc:
        logger.warning('video_refusals_not_reopened', project=str(project), error=str(exc))
        return 0  # the engines cannot be asked: the dispatch tick says why
    engines = engine_client.VideoEngineClient(urls)
    try:
        replicas = await engines.statuses()
        opened = 0
        for kind in (reads.ANALYSIS_KIND, reads.SKIPPED_KIND):
            opened += await _reopen_kind(ctx, project, kind, inputs, replicas, should_stop)
    finally:
        await engines.close()
    if opened:
        logger.info('video_refusals_reopened', project=str(project), videos=opened)
    return opened


async def _load_cursor(ctx: JobContext, project: uuid.UUID, kind: str) -> int:
    """Where last night's pass of ``kind`` stopped (a ``photo_key``; 0: from the start)."""
    async with ctx.session() as session:
        row = await settings_repo.get_state(session, project, CURSOR_KEY)
    kept = None if row is None else row.value.get(kind)
    return kept if isinstance(kept, int) and kept > 0 else 0


async def _save_cursor(ctx: JobContext, project: uuid.UUID, kind: str, after: int) -> None:
    """Keep where the night stopped in the library's ``project_state`` row. A write that lost a race to another
    writer is dropped: it costs only the rotation."""
    async with ctx.session() as session:
        row = await settings_repo.get_state(session, project, CURSOR_KEY)
        try:
            await settings_repo.put_state(
                session,
                project,
                CURSOR_KEY,
                {**({} if row is None else row.value), kind: after},
                expected_revision=0 if row is None else row.revision,
            )
        except RevisionConflictError:
            logger.warning('video_reopen_cursor_unwritten', project=str(project), kind=kind)


async def _reopen_kind(
    ctx: JobContext,
    project: uuid.UUID,
    kind: str,
    inputs: choice_rules.ChoiceInputs,
    replicas: Sequence[engine_client.ReplicaStatus],
    should_stop: Callable[[], bool],
) -> int:
    """One kind's night: from where the last night stopped to the end, then from the start up to that place, so a
    refusal that stays refused cannot hold the rows after it back night after night."""
    start = await _load_cursor(ctx, project, kind)
    segments = [(start, None), *([(0, start)] if start else [])]
    seen = 0
    opened = 0
    stopped_at = 0
    verdicts: dict[str, bool] = {}
    for lo, hi in segments:
        after = lo
        while seen < REOPEN_PER_NIGHT and not should_stop():
            async with ctx.session() as session:
                page = await reads.reopenable(session, project, kind, after, REOPEN_PAGE)
            if hi is not None:
                page = [row for row in page if row.photo_key <= hi]
            if not page:
                stopped_at = 0  # this stretch is read to its end
                break
            gone: list[int] = []
            for row in page:
                key = _key(row)
                if key not in verdicts:
                    verdicts[key] = _cause_is_gone(inputs, replicas, row, kind)
                if verdicts[key]:
                    gone.append(row.photo_key)
            if gone:
                async with ctx.session() as session:
                    await _open(session, project, kind, gone)
            opened += len(gone)
            seen += len(page)
            after = stopped_at = page[-1].photo_key
        else:
            break  # the night's budget or the run's time is spent: the next night goes on from here
    await _save_cursor(ctx, project, kind, stopped_at)
    return opened


def _cause_is_gone(
    inputs: choice_rules.ChoiceInputs,
    replicas: Sequence[engine_client.ReplicaStatus],
    row: reads.VideoChoiceRow,
    kind: str,
) -> bool:
    plan = choice_rules.plan_for(inputs, row)
    if isinstance(plan, choice_rules.Refusal):
        return False
    if kind == reads.SKIPPED_KIND:
        return True
    if row.reason == TASKS_REJECTED and row.refusal_basis == _basis(plan, replicas):
        return False  # the engine refused these tasks under what is still there: asking again changes nothing
    return _engine_can_run(replicas, plan)


def _basis(plan: choice_rules.RunChoice, replicas: Sequence[engine_client.ReplicaStatus]) -> str:
    """What the engine's refusal of ``plan`` would be made under now (the job's :func:`_refusal_basis`)."""
    return f'{plan.basis}:{engine_client.engine_fingerprint(replicas)}'


async def _open(session: AsyncSession, project: uuid.UUID, kind: str, keys: Sequence[int]) -> None:
    if kind == reads.SKIPPED_KIND:
        await forget_ledger(session, project, keys, reads.SKIPPED_KIND)
        return
    analyser = await video_analyser(session)
    await record_ledger(
        session, project, [LedgerEntry(k, ANALYSER_KIND, analyser, 'pending') for k in keys]
    )
