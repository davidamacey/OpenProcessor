"""The served view of a library's video choice: stage rows, presets, effects, the detectors and the intervals.

:func:`build_video_view` is pure (a choice and the facts around it in, a wire model out), so the rules it serves are
testable without a database. The decisions come from :mod:`src.domain.video_choice` and the words from
:mod:`src.domain.processing_words`; nothing here decides what is allowed. The rows are the ones photos use
(:mod:`src.services.curation.stage_rows`), over the video family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import processing_words as words
from src.domain.display_names import model_display_name
from src.domain.video_choice import SAMPLE_INTERVALS_S, VIDEO, VIDEO_STAGES, unrunnable
from src.schemas.curation.processing import (
    DetectorOption,
    VideoChoiceView,
    VideoFeatureEffect,
    VideoPresetOption,
    VideoStageRow,
    VideoStages,
)
from src.services.curation.stage_rows import feature_effects, preset_options, stage_rows


if TYPE_CHECKING:
    from src.domain.processing_choice import ProcessingStage
    from src.domain.video_choice import VideoChoice, VideoFacts, VideoStage
    from src.schemas.curation.processing import VideoBackfillStep


def video_stage_set(stages: frozenset[VideoStage]) -> VideoStages:
    return VideoStages(**{s: s in stages for s in VIDEO_STAGES})


def not_followed(
    photo_stages: frozenset[ProcessingStage] | None, video_stages: frozenset[VideoStage]
) -> list[str]:
    """The sentences about a video task that runs although the photo task of the same name is off. Faces are
    one switch for both, and ``None`` (the photo choice cannot be read) says nothing."""
    if photo_stages is None:
        return []
    return [
        sentence
        for stage, sentence in words.VIDEO_NOT_FOLLOWED.items()
        if stage in video_stages and stage not in photo_stages
    ]


def build_video_view(
    choice: VideoChoice,
    facts: VideoFacts,
    *,
    revision: int,
    faces_allowed: bool,
    faces_off_sentence: str | None,
    photo_stages: frozenset[ProcessingStage] | None,
    backfill: list[VideoBackfillStep] | None = None,
) -> VideoChoiceView:
    """The view of ``choice``: one row per stage, one option per preset, one effect per feature, the detectors and
    intervals a person may pick, and the ``backfill`` steps of a write. ``faces_off_sentence`` says why faces are
    off (the library's setting or the server's) while ``faces_allowed`` is false."""
    reasons: dict[VideoStage, str] = {
        stage: (
            faces_off_sentence
            if reason == 'faces_disabled' and faces_off_sentence
            else words.refusal(reason, stage, words.VIDEO)
        )
        for stage, reason in unrunnable(
            facts, detector=choice.detector, faces_allowed=faces_allowed
        ).items()
    }
    return VideoChoiceView(
        preset=choice.preset,
        stages=video_stage_set(choice.stages),
        detector=choice.detector,
        classes=list(choice.classes),
        sample_every_s=choice.sample_every_s,
        keep_stills=choice.keep_stills,
        revision=revision,
        stage_rows=stage_rows(VIDEO, words.VIDEO, choice.stages, VideoStageRow, reasons=reasons),
        presets=preset_options(
            VIDEO,
            words.VIDEO,
            VideoPresetOption,
            video_stage_set,
            faces_allowed=faces_allowed,
            refusal=lambda err: words.refusal(err.reason, err.stage, words.VIDEO),
        ),
        effects=feature_effects(VIDEO, words.VIDEO, choice.stages, VideoFeatureEffect),
        detectors=[
            DetectorOption(
                model=model,
                label=model_display_name(model),
                classes=list(classes),
                default=model == facts.default_detector,
            )
            for model, classes in facts.detectors.items()
        ],
        intervals=list(SAMPLE_INTERVALS_S),
        not_followed=not_followed(photo_stages, choice.stages),
        backfill=backfill or [],
    )
