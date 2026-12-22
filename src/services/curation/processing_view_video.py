"""The served view of a library's video choice: stage rows, presets, effects, the detectors and the intervals.

:func:`build_video_view` is pure (a choice and the facts around it in, a wire model out), so the rules it serves are
testable without a database. The decisions come from :mod:`src.domain.video_choice` and the words from
:mod:`src.domain.processing_words`; nothing here decides what is allowed. The rows are the ones photos use
(:mod:`src.services.curation.stage_rows`), over the video family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import processing_words as words, video_words
from src.domain.display_names import model_display_name
from src.domain.video_choice import (
    SAMPLE_INTERVALS_S,
    VIDEO_STAGES,
    engine_tasks,
    family_for,
    is_fixed_set,
    unrunnable,
)
from src.schemas.curation.processing import (
    DetectorOption,
    VideoChoiceView,
    VideoFeatureEffect,
    VideoPresetOption,
    VideoStageRow,
    VideoStages,
    VideoWaiting,
)
from src.services.curation.stage_rows import feature_effects, preset_options, stage_rows


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.clients.video_engine import ReplicaStatus
    from src.domain.processing_choice import ProcessingStage
    from src.domain.stage_choice import Switch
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


def engine_notes(
    choice: VideoChoice, facts: VideoFacts, replicas: Sequence[ReplicaStatus]
) -> dict[VideoStage, str]:
    """The note of each stage that is on when no answering engine runs the whole set the choice states (an engine
    that runs a fixed set runs only the default detector on every class): the videos wait for one. Read from the
    replicas' ``Status``."""
    stated = not is_fixed_set(
        engine_tasks(choice, default_detector=facts.default_detector), facts.default_detector
    )
    if any(r.runs_tasks(stated=stated) for r in replicas):
        return {}
    return {stage: words.VIDEO_ENGINE_NOTE for stage in VIDEO_STAGES if stage in choice.stages}


def waiting_rows(counts: Mapping[str, int]) -> list[VideoWaiting]:
    """The videos refused, by reason, most first."""
    return [
        VideoWaiting(reason=reason, sentence=video_words.waiting_words(reason, n), videos=n)
        for reason, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if n > 0
    ]


def build_video_view(
    choice: VideoChoice,
    facts: VideoFacts,
    *,
    revision: int,
    allowed: frozenset[Switch],
    faces_off_sentence: str | None,
    photo_stages: frozenset[ProcessingStage] | None,
    backfill: Sequence[VideoBackfillStep] = (),
    waiting: Mapping[str, int] | None = None,
    replicas: Sequence[ReplicaStatus] | None = None,
) -> VideoChoiceView:
    """The view of ``choice``: one row per stage, one option per preset, one effect per feature, the detectors and
    intervals a person may pick, the videos waiting on a refusal (``waiting``) and, per stage, a note when no engine in
    ``replicas`` runs the set (``None``: there is no client of the engines, so no note). ``backfill`` is the steps a write offers. ``faces_off_sentence`` says why faces are
    off (the library's setting or the server's) while ``faces`` is not in ``allowed``, the switches a stage may run under."""
    family = family_for(facts)
    reasons: dict[VideoStage, str] = {
        stage: (
            faces_off_sentence
            if reason == 'faces_disabled' and faces_off_sentence
            else words.refusal(reason, stage, words.VIDEO)
        )
        for stage, reason in unrunnable(facts, detector=choice.detector, allowed=allowed).items()
    }
    notes = {} if replicas is None else engine_notes(choice, facts, replicas)
    switch_notes: dict[VideoStage, str] = {'plates': words.PLATES_SWITCH_NOTE}
    return VideoChoiceView(
        preset=choice.preset,
        stages=video_stage_set(choice.stages),
        detector=choice.detector,
        classes=list(choice.classes),
        sample_every_s=choice.sample_every_s,
        keep_stills=choice.keep_stills,
        revision=revision,
        stage_rows=[
            row.model_copy(update={'engine_note': notes.get(row.stage)})
            for row in stage_rows(
                family,
                words.VIDEO,
                choice.stages,
                VideoStageRow,
                reasons=reasons,
                notes=switch_notes,
            )
        ],
        presets=preset_options(
            family,
            words.VIDEO,
            VideoPresetOption,
            video_stage_set,
            allowed=allowed,
            refusal=lambda err: words.refusal(err.reason, err.stage, words.VIDEO),
        ),
        effects=feature_effects(family, words.VIDEO, choice.stages, VideoFeatureEffect),
        detectors=[
            DetectorOption(
                model=model,
                label=model_display_name(model),
                classes=list(classes),
                default=model == facts.default_detector,
            )
            for model, classes in facts.detectors.items()
        ],
        more_not_listed=facts.more_detectors_not_listed,
        intervals=list(SAMPLE_INTERVALS_S),
        not_followed=not_followed(photo_stages, choice.stages),
        waiting=waiting_rows(waiting or {}),
        backfill=list(backfill),
    )
