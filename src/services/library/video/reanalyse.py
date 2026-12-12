"""``POST {L}/videos/analyse``: analyse the chosen videos again, with the tasks asked for, never dropping a stored
output unasked.

The route does not touch what a video stores. It flags the chosen videos (``reanalyse_from_zero``), sets their
ledger row ``pending`` and, when the request carries a ``choice``, stores it as each video's own. The analysis job
resolves the run, refuses what it cannot run before anything is deleted, and drops the old frames, faces, text,
vectors and tracks in the transaction of the run's first window (``video_frames.begin_run``). Every re-analysis
runs the stages asked plus every stage already stored (:func:`~src.domain.video_choice.reanalysis_plan`), so a
narrower ask loses nothing; what a run would still replace or drop is served first (``preview``) and needs
``confirm_losses`` (409 ``reanalysis_drops_outputs`` otherwise). An automatic pass (the library's backfill by
``missing_stage``, the nightly check of an older method) never confirms: a video with a loss is left alone, its
``video_reanalysis`` ledger row says so, and it costs no scan the next night.

The dispatcher then queues the flagged videos in its order; the answer is the job of the first of them. A video whose
analysis job is running is left alone (it is being analysed now).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.core.exceptions import RequestRejectedError
from src.db.repos import video_frames, video_reanalysis_reads as choice_reads
from src.db.repos.analysers import LedgerEntry, forget_ledger, record_ledger
from src.db.repos.video_dispatch_reads import live_images
from src.db.session import async_session_factory, project_tx
from src.domain import processing_words
from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import VideoChoice, stored_video_form
from src.domain.video_words import NO_VIDEO_WORDS, already_analysing_words, loss_words
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_video import (
    LibraryDefault,
    VideoAnalysePreview,
    VideoAnalyseRequest,
    VideoAnalyseSkipped,
    VideoAnalyseStarted,
    VideoReanalysisLoss,
)
from src.services.curation import processing_store, video_processing_facts
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.jobs.service import start_job
from src.services.library import annotations as photo_acts, query
from src.services.library.video import analyse_choice as choice_rules
from src.services.library.video.register import ANALYSER_KIND, video_analyser


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.video_choice import LossKind, VideoStage

KIND: Final = 'library_video_analyse'
LABEL: Final = 'Video analysis'
MAX_VIDEOS: Final = 1_000
"""At most this many videos per request; a larger selection is refused (422) rather than queued whole."""
DROPS_OUTPUTS: Final = 'reanalysis_drops_outputs'


@dataclass
class Opening:
    """What a request opens and what it leaves alone."""

    opened: list[choice_reads.VideoChoiceRow] = field(default_factory=list)
    skipped: list[choice_reads.VideoChoiceRow] = field(default_factory=list)
    losses: Counter[tuple[LossKind, VideoStage]] = field(default_factory=Counter)
    """``(kind, stage)`` of each loss, with the number of videos it touches."""
    more: bool = False
    """A backfill read :data:`MAX_VIDEOS` videos and more of the library lack the stage."""
    confirmed: dict[int, list[tuple[LossKind, VideoStage]]] = field(default_factory=dict)
    """For each opened video that has losses (confirmed by the request), the losses the job may run with."""


async def flag_for_analysis(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    confirmed: Mapping[int, Sequence[Sequence[str]]] | None = None,
) -> None:
    """Flag videos so their next analysis starts from zero and set their ledger row ``pending`` (inside
    ``project_tx``). Nothing stored is dropped: the first window of that run does it."""
    await video_frames.flag_for_reanalysis(session, keys, confirmed=confirmed)
    analyser = await video_analyser(session)
    await record_ledger(
        session, project, [LedgerEntry(k, ANALYSER_KIND, analyser, 'pending') for k in keys]
    )
    await forget_ledger(session, project, keys, choice_reads.SKIPPED_KIND)


async def record_skipped(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> None:
    """Record that an automatic pass left these videos alone because opening them would drop stored outputs."""
    if not keys:
        return
    analyser = await video_analyser(session)
    await record_ledger(
        session,
        project,
        [
            LedgerEntry(k, choice_reads.SKIPPED_KIND, analyser, 'skipped', choice_reads.WOULD_DROP)
            for k in keys
        ],
    )


def plan_opening(
    inputs: choice_rules.ChoiceInputs,
    videos: Sequence[choice_reads.VideoChoiceRow],
    *,
    asked: VideoChoice | None,
    confirm: bool,
) -> Opening:
    """Which of ``videos`` a re-analysis opens: all of them when the losses are confirmed, else those that lose
    nothing. ``asked`` is the choice of the request (``None``: each video's own or the library's).

    A video whose stored choice is not a choice is opened: the job refuses it as ``video_choice_invalid`` and the
    refusal is served.
    """
    opening = Opening()
    for video in videos:
        try:
            _run, losses = choice_rules.losses_of(
                inputs, video, asked or choice_rules.asked_choice(inputs, video)
            )
        except ChoiceError:
            opening.opened.append(video)
            continue
        if losses:
            opening.losses.update((loss.kind, loss.stage) for loss in losses)
        if confirm or not losses:
            opening.opened.append(video)
            if losses:
                opening.confirmed[video.photo_key] = [(loss.kind, loss.stage) for loss in losses]
        else:
            opening.skipped.append(video)
    return opening


def loss_rows(losses: Counter[tuple[LossKind, VideoStage]]) -> list[VideoReanalysisLoss]:
    """The served rows of the losses, each with its sentence."""
    return [
        VideoReanalysisLoss(
            kind=kind,
            stage=stage,
            sentence=loss_words(kind, processing_words.VIDEO.stage_labels[stage], videos),
            videos=videos,
        )
        for (kind, stage), videos in sorted(losses.items(), key=lambda item: item[0][::-1])
    ]


async def _inputs(session: AsyncSession, project: uuid.UUID) -> choice_rules.ChoiceInputs:
    try:
        return await choice_rules.choice_inputs(session, project)
    except processing_store.StoredChoiceInvalidError as err:
        raise processing_store.refused(err.error, 409, family=processing_words.VIDEO) from err
    except video_processing_facts.ModelUnreadableError as err:
        raise RequestRejectedError(
            409,
            {
                'error': 'model_manifest_unreadable',
                'message': processing_words.MODEL_UNREADABLE.format(model=err.model),
                'model': err.model,
            },
        ) from err
    except IngestProfileUnresolvedError as err:
        raise RequestRejectedError(
            409, {'error': 'detection_profile_unresolved', 'message': str(err)}
        ) from err


def _asked(
    body: VideoAnalyseRequest, inputs: choice_rules.ChoiceInputs
) -> tuple[VideoChoice | None, bool]:
    """The choice the request names (``None``: none, each video keeps its own) and whether it replaces each
    video's own choice (``choice`` given, a library default included)."""
    choice = body.choice
    if choice is None:
        return None, False
    if isinstance(choice, LibraryDefault):
        return inputs.library, True
    try:
        return (
            processing_store.proposed_video_choice(
                choice, faces_allowed=inputs.faces_allowed, facts=inputs.facts
            ),
            True,
        )
    except ChoiceError as err:
        raise processing_store.refused(err, 422, family=processing_words.VIDEO) from err


async def _candidates(
    session: AsyncSession, project: uuid.UUID, body: VideoAnalyseRequest
) -> tuple[list[choice_reads.VideoChoiceRow], bool]:
    """The videos the request names, less those with a live analysis job, and whether a backfill left more of
    the library unread (it reads one page of :data:`MAX_VIDEOS`; what a request flags or skips is gone from the next
    read, so sending it again goes on).

    Raises:
        RequestRejectedError: no video, every video already queued, or a selection of too many (all 422).
    """
    more = False
    if body.selection is not None:
        scope = await photo_acts.selection_scope(session, project, body.selection)
        keys: list[int] = []
        async for chunk in query.resolve_selection(session, scope, body.selection):
            keys += chunk.photo_keys
            if len(keys) > MAX_VIDEOS * 4:
                break
        chosen = await choice_reads.choices_of(session, project, keys)
    else:
        assert body.missing_stage is not None  # the request names exactly one
        page = await choice_reads.videos_missing_stage(
            session, project, body.missing_stage, 0, MAX_VIDEOS + 1
        )
        more = len(page) > MAX_VIDEOS
        chosen = page[:MAX_VIDEOS]
    if not chosen:
        raise RequestRejectedError(422, {'error': 'no_video_to_analyse', 'message': NO_VIDEO_WORDS})
    live = await live_images(session, project)
    videos = [v for v in chosen if to_wire(v.image_id) not in live]
    if not videos:
        raise RequestRejectedError(
            422,
            {'error': 'videos_already_queued', 'message': already_analysing_words(len(chosen))},
        )
    if len(videos) > MAX_VIDEOS:
        raise RequestRejectedError(422, {'error': 'too_many_videos', 'limit': MAX_VIDEOS})
    return videos, more


async def _opening(
    session: AsyncSession, project: uuid.UUID, body: VideoAnalyseRequest
) -> tuple[Opening, VideoChoice | None, bool]:
    inputs = await _inputs(session, project)
    asked, replaces = _asked(body, inputs)
    videos, more = await _candidates(session, project, body)
    opening = plan_opening(inputs, videos, asked=asked, confirm=body.confirm_losses)
    opening.more = more
    return opening, asked, replaces


def _drops(losses: Counter[tuple[LossKind, VideoStage]]) -> RequestRejectedError:
    return RequestRejectedError(
        409,
        {
            'error': DROPS_OUTPUTS,
            'message': 'Analyzing again would replace or drop results already stored.',
            'losses': [row.model_dump() for row in loss_rows(losses)],
        },
    )


async def preview(project: uuid.UUID, body: VideoAnalyseRequest) -> VideoAnalysePreview:
    """What :func:`start` would do, written nowhere."""
    async with async_session_factory()() as session, project_tx(session, project):
        opening, _asked_choice, _replaces = await _opening(session, project, body)
    return VideoAnalysePreview(
        videos=len(opening.opened), losses=loss_rows(opening.losses), more_remain=opening.more
    )


async def start(
    project: uuid.UUID, body: VideoAnalyseRequest
) -> VideoAnalyseStarted | VideoAnalyseSkipped:
    """Flag the request's videos, store the choice it names as each one's own and start the analysis of the first.

    Raises:
        RequestRejectedError: 422 no video, every video already queued, too many, or a choice that breaks the
            rules (``processing_invalid``); 409 ``reanalysis_drops_outputs`` while a run would drop stored
            results and ``confirm_losses`` is false.

    An automatic request (``missing_stage``) whose every video would lose something starts no job: it records them
    and answers :class:`VideoAnalyseSkipped`.
    """
    async with async_session_factory()() as session, project_tx(session, project):
        opening, asked, replaces = await _opening(session, project, body)
        automatic = body.missing_stage is not None
        refused = bool(opening.skipped) and not automatic
        if automatic:
            await record_skipped(session, project, [v.photo_key for v in opening.skipped])
        if opening.opened and not refused:
            keys = [v.photo_key for v in opening.opened]
            await flag_for_analysis(session, project, keys, opening.confirmed)
            if replaces:
                document = (
                    None
                    if asked is None or isinstance(body.choice, LibraryDefault)
                    else stored_video_form(asked)
                )
                await video_frames.set_requested_choice(session, keys, document)
    if refused:
        raise _drops(opening.losses)
    if not opening.opened:
        return VideoAnalyseSkipped(
            videos=0, skipped=loss_rows(opening.losses), more_remain=opening.more
        )
    first = opening.opened[0]
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            KIND,
            project,
            params={'image_id': to_wire(first.image_id), 'priority': 'fresh'},
            requested_by='api',
        )
    ref = JobRefWire(kind=KIND, kind_label=LABEL, id=str(started.job.id), label=LABEL)
    skipped = loss_rows(opening.losses) if opening.skipped else []
    return VideoAnalyseStarted(
        **ref.model_dump(),
        videos=len(opening.opened),
        skipped=skipped,
        more_remain=opening.more,
    )
