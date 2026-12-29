"""The backfill a write of the processing choice offers: for each stage it turned on, the request
that fills the stage for the photos stored while it was off (design section 3.9 of plan 10).

Pure: the stages turned on in, the steps out (photos: :func:`backfill_steps`, videos: :func:`video_backfill_steps`). The payloads are the shape of ``POST .../reprocess``
(:class:`~src.schemas.curation.processing.BackfillReprocess`; a test checks that
:class:`~src.services.curation.reprocess_models.ReprocessRequest` takes each of them), and the two
stages a run fills (duplicate stacks, clusters) name the action and carry the body of its route, so a
client posts what it is served and chooses nothing. Large previews have no step: they
render on first view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import processing_words as words
from src.domain.open_vocab_status import NOT_RUN
from src.domain.processing_choice import STAGES
from src.domain.video_choice import VIDEO_STAGES
from src.schemas.curation.cluster_partitions import ClusterRunRequest
from src.schemas.curation.near_duplicates import NearDupRunRequest
from src.schemas.curation.processing import (
    BackfillEmbed,
    BackfillFilter,
    BackfillReprocess,
    BackfillStep,
    BackfillTargets,
    VideoBackfillRequest,
    VideoBackfillStep,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.domain.processing_choice import ChoiceKind, ProcessingStage
    from src.domain.video_choice import VideoStage

_ACTIONS: dict[ProcessingStage, str] = {
    'near_duplicates': 'near_duplicates_run',
    'clustering': 'cluster_run',
}


def _request(
    filter_: BackfillFilter, scope: str | list[str], embed: BackfillEmbed | None = None
) -> BackfillReprocess:
    return BackfillReprocess(
        targets=BackfillTargets(filter=filter_),
        scopes=[scope] if isinstance(scope, str) else scope,
        embed=embed or BackfillEmbed(),
    )


def _analysis_reprocess_of(stage: ProcessingStage) -> BackfillReprocess | None:
    """The request of a stage that fills a store from the ledger rows of the photos stored without it."""
    match stage:
        case 'pose':
            return _request(
                BackfillFilter(analysis_pending=[stage], analysis_skipped=[stage]), stage
            )
        case 'obb' | 'classify':
            # and every photo stored before the stage existed
            return _request(
                BackfillFilter(
                    analysis_pending=[stage], analysis_skipped=[stage], analysis_absent=[stage]
                ),
                stage,
            )
        case 'faces' | 'ocr':
            return _request(BackfillFilter(analysis_skipped=[stage]), stage)
        case 'expressions':
            # the photos stored while the stage was off, and every photo stored before the stage existed
            return _request(
                BackfillFilter(analysis_skipped=[stage], analysis_absent=[stage]), stage
            )
        case 'signals':
            # the focus map of the photos measured before it existed rides the same request
            return _request(
                BackfillFilter(analysis_skipped=[stage], analysis_absent=['focus']),
                [stage, 'focus'],
            )
        case _:
            return None


def _reprocess_of(stage: ProcessingStage) -> BackfillReprocess | None:
    everything = BackfillFilter(all_images=True)
    match stage:
        case 'detect':
            return _request(everything, 'detect')
        case 'region':
            return _request(BackfillFilter(missing_status=True), 'region')
        case 'embed_crops':
            return _request(everything, 'embed', BackfillEmbed(only_missing=True, parts=['crop']))
        case 'embed_frame':
            return _request(everything, 'embed', BackfillEmbed(parts=['frame']))
        case 'open_vocab':
            return _request(BackfillFilter(open_vocab_status=[NOT_RUN]), 'open_vocab')
        case _:
            return _analysis_reprocess_of(stage)


def _near_duplicates_request(kind: ChoiceKind) -> NearDupRunRequest:
    """A library groups its photos, a workspace its items."""
    return NearDupRunRequest(level='image' if kind == 'library' else 'item', mode='full')


def backfill_steps(turned_on: Iterable[ProcessingStage], kind: ChoiceKind) -> list[BackfillStep]:
    """One step for each stage of ``turned_on`` that has one, in stage order."""
    on = set(turned_on)
    steps: list[BackfillStep] = []
    for stage in STAGES:
        if stage not in on or stage not in words.BACKFILL_SENTENCES:
            continue
        action = _ACTIONS.get(stage)
        steps.append(
            BackfillStep(
                stage=stage,
                sentence=words.BACKFILL_SENTENCES[stage],
                suggested_reprocess=None if action else _reprocess_of(stage),
                action=action,
                near_duplicates_request=(
                    _near_duplicates_request(kind) if action == 'near_duplicates_run' else None
                ),
                cluster_request=(
                    ClusterRunRequest(target='region_box') if action == 'cluster_run' else None
                ),
            )
        )
    return steps


def video_backfill_steps(turned_on: Iterable[VideoStage]) -> list[VideoBackfillStep]:
    """One step for each video stage of ``turned_on`` that has one, in stage order: the request that opens the
    library's analyzed videos that lack the stage (a video with a choice of its own is left alone). The request
    is the body of ``POST .../library/videos/analyse``."""
    on = set(turned_on)
    return [
        VideoBackfillStep(
            stage=stage,
            sentence=words.VIDEO_BACKFILL_SENTENCES[stage],
            action='videos_reanalyse',
            request=VideoBackfillRequest(missing_stage=stage),
        )
        for stage in VIDEO_STAGES
        if stage in on and stage in words.VIDEO_BACKFILL_SENTENCES
    ]
