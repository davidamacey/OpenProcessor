"""The backfill a write of the processing choice offers: for each stage it turned on, the request
that fills the stage for the photos stored while it was off (design section 3.9 of plan 10).

Pure: the stages turned on in, the steps out. The payloads are the shape of ``POST .../reprocess``
(:class:`~src.schemas.curation.processing.BackfillReprocess`; a test checks that
:class:`~src.services.curation.reprocess_models.ReprocessRequest` takes each of them), and the two
stages a run fills (duplicate stacks, clusters) name the action. Large previews have no step: they
render on first view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import processing_words as words
from src.domain.processing_choice import STAGES
from src.schemas.curation.processing import (
    BackfillEmbed,
    BackfillFilter,
    BackfillReprocess,
    BackfillStep,
    BackfillTargets,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.domain.processing_choice import ProcessingStage

_ACTIONS: dict[ProcessingStage, str] = {
    'near_duplicates': 'near_duplicates_run',
    'clustering': 'cluster_run',
}


def _request(
    filter_: BackfillFilter, scope: str, embed: BackfillEmbed | None = None
) -> BackfillReprocess:
    return BackfillReprocess(
        targets=BackfillTargets(filter=filter_),
        scopes=[scope],
        embed=embed or BackfillEmbed(),
    )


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
        case 'faces' | 'ocr' | 'signals':
            return _request(BackfillFilter(analysis_skipped=[stage]), stage)
        case _:
            return None


def backfill_steps(turned_on: Iterable[ProcessingStage]) -> list[BackfillStep]:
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
            )
        )
    return steps
