"""Which tasks one analysis run of a video runs, decided before anything is stored or deleted.

A run that starts from zero (a first analysis, or a video flagged ``reanalyse_from_zero``) resolves its choice
now: the video's own ``requested_choice`` or the library's video choice, run through
:func:`~src.domain.video_choice.reanalysis_plan` with what the video already stores, so a run never drops a
stored output unasked. A run already started (the first window is stored) reads the choice it wrote with that
window (``analysed_choice``, ``analysed_stages``, ``sample_every_s``), so a later job of the same run keeps the
task set even when the library default changed in between.

Every way the choice cannot run is a refusal with a code of the ledger's re-openable list
(:data:`~src.db.models.analysis` ``ix_analysis_ledger_reopen``); the nightly check opens the video again when the
cause is gone. Pure of the engines: the database and the model facts come in through :class:`ChoiceReads`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.config.video_engine import video_object_model
from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import (
    VIDEO_STAGES,
    EngineTasks,
    ReanalysisLoss,
    VideoChoice,
    VideoFacts,
    VideoStage,
    analysed_form,
    analysed_video_choice,
    engine_class_labels,
    engine_tasks,
    is_fixed_set,
    reanalysis_plan,
    stored_video_choice,
    unrunnable,
)
from src.services.curation import video_processing_facts
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.curation.processing_store import (
    StoredChoiceInvalidError,
    read_video_in_tx,
    video_switches,
)
from src.services.curation.video_processing_facts import ModelUnreadableError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.stage_choice import Switch


@dataclass(frozen=True)
class ChoiceInputs:
    """What a run's choice is resolved against: the library's video choice, the switches a stage may run under (the
    deployment's and the library's both on), and what the server can run."""

    library: VideoChoice
    live: frozenset[Switch]
    facts: VideoFacts


async def choice_inputs(session: AsyncSession, project: uuid.UUID) -> ChoiceInputs:
    """The inputs of the bound project, read inside its ``project_tx``.

    Raises:
        StoredChoiceInvalidError: the library's stored video choice breaks the rules.
        IngestProfileUnresolvedError: the project's detection profile names no detector.
        ModelUnreadableError: an offered model's manifest cannot be read.
    """
    facts = await video_processing_facts.gather()
    stored = await read_video_in_tx(session, project, facts)
    return ChoiceInputs(stored.choice, await video_switches(session, project, stored.row), facts)


class ChoiceReads(Protocol):
    async def choice_inputs(self) -> ChoiceInputs:
        """The inputs, read for the bound project.

        Raises:
            StoredChoiceInvalidError: the library's stored video choice breaks the rules.
            IngestProfileUnresolvedError: the project's detection profile names no detector.
            ModelUnreadableError: an offered model's manifest cannot be read.
        """
        ...


@dataclass(frozen=True)
class RunChoice:
    """The tasks of one run: the choice, what the video engine is told, the classes in the detector's own labels
    and the document written with the run's first window."""

    choice: VideoChoice
    tasks: EngineTasks
    labels: tuple[str, ...]
    """``tasks.classes`` in the spelling of the detector's labels: the engine filters on its own names."""
    record: dict[str, Any]
    """The ``analysed_choice`` document of the run."""
    basis: str
    """A hash of the record and the detectors the server offers: what an engine's refusal of these tasks is made under
    (with the engines' task versions); a change of either may let the same tasks through."""


@dataclass(frozen=True)
class Refusal:
    """The run cannot start: the ledger code and nothing else."""

    code: str


class StoredRun(Protocol):
    """What a video stores about its analysis: a row of :class:`~src.db.repos.video_frames.VideoJobFacts` or of
    :class:`~src.db.repos.video_reanalysis_reads.VideoChoiceRow`."""

    @property
    def requested_choice(self) -> Any: ...

    @property
    def analysed_choice(self) -> Any: ...

    @property
    def analysed_stages(self) -> Sequence[str] | None: ...

    @property
    def sample_every_s(self) -> float | None: ...

    @property
    def analysed_to_s(self) -> float | None: ...

    @property
    def reanalyse_from_zero(self) -> bool: ...

    @property
    def confirmed_losses(self) -> Any: ...


def starts_from_zero(video: StoredRun) -> bool:
    """Whether the run starts at 0 s with nothing of its own stored yet: a flagged video, or one with no resume
    point."""
    return video.reanalyse_from_zero or not video.analysed_to_s


def confirmed_of(video: StoredRun) -> frozenset[tuple[str, str]]:
    """The losses the person confirmed when the re-analysis of ``video`` was opened. A document that is not a list of
    pairs confirms nothing."""
    found = video.confirmed_losses
    if not isinstance(found, list):
        return frozenset()
    return frozenset((str(p[0]), str(p[1])) for p in found if isinstance(p, list) and len(p) == 2)


def asked_choice(inputs: ChoiceInputs, video: StoredRun) -> VideoChoice:
    """What a run of ``video`` is asked to do: its own choice, else the library's."""
    if video.requested_choice is None:
        return inputs.library
    return stored_video_choice(
        video.requested_choice, allowed=inputs.live, on=inputs.live, facts=inputs.facts
    )


def stored_stages_of(video: StoredRun) -> frozenset[VideoStage] | None:
    """The stages the video's stored frames were made with, ``None`` for a video not analysed yet."""
    if video.analysed_stages is None:
        return None
    return frozenset(s for s in VIDEO_STAGES if s in video.analysed_stages)


def losses_of(
    inputs: ChoiceInputs, video: StoredRun, asked: VideoChoice
) -> tuple[VideoChoice, tuple[ReanalysisLoss, ...]]:
    """What a re-analysis of ``video`` asked to do ``asked`` runs, and the stored outputs it would still replace
    or drop.

    Raises:
        ChoiceError: a stored document of the video is not a choice.
    """
    return reanalysis_plan(
        asked,
        stored_stages_of(video),
        video.analysed_choice,
        allowed=inputs.live,
        facts=inputs.facts,
    )


def runs_fixed_set(plan: RunChoice) -> bool:
    """Whether the plan is the one set an engine of ``tasks_version`` 0 runs; see
    :func:`~src.domain.video_choice.is_fixed_set`."""
    return is_fixed_set(plan.tasks, video_object_model())


def _run_choice(choice: VideoChoice, facts: VideoFacts) -> RunChoice | Refusal:
    tasks = engine_tasks(choice, default_detector=facts.default_detector)
    labels: tuple[str, ...] = ()
    if tasks.object_model is not None:
        try:
            labels = engine_class_labels(tasks.classes, facts.detectors[tasks.object_model])
        except (ChoiceError, KeyError):
            return Refusal('video_choice_invalid')
    record = analysed_form(choice, tasks)
    offered = {name: list(classes) for name, classes in sorted(facts.detectors.items())}
    basis = hashlib.sha256(json.dumps([record, offered], sort_keys=True).encode()).hexdigest()
    return RunChoice(choice, tasks, labels, record, basis)


def _refusal_of_problems(
    choice: VideoChoice, facts: VideoFacts, *, allowed: frozenset[Switch]
) -> Refusal | None:
    problems = unrunnable(facts, detector=choice.detector, allowed=allowed)
    for stage in choice.stages:
        reason = problems.get(stage)
        if reason in {'model_missing', 'stage_not_built'}:  # not installed, or turned off
            return Refusal('model_missing')
        if reason in {'faces_disabled', 'plates_disabled'}:
            return Refusal('would_drop_outputs')
        if reason is not None:
            return Refusal('video_choice_invalid')
    return None


def plan_for(inputs: ChoiceInputs, video: StoredRun) -> RunChoice | Refusal:
    """The tasks the next run of ``video`` runs, or why it cannot run: a run that starts from zero is asked
    its own or the library's choice and runs it with every stage already stored, and is refused only for a loss
    the person did not confirm; a run already started keeps the choice its first window recorded."""
    try:
        if starts_from_zero(video):
            run, losses = losses_of(inputs, video, asked_choice(inputs, video))
            confirmed = confirmed_of(video)
            if any((loss.kind, loss.stage) not in confirmed for loss in losses):
                # a loss the person did not confirm: the models or the faces ceiling changed since the request
                return Refusal('would_drop_outputs')
        elif video.analysed_stages is None:
            run = stored_video_choice(None, allowed=inputs.live, on=inputs.live, facts=inputs.facts)
        else:
            run = analysed_video_choice(
                video.analysed_stages, video.analysed_choice, video.sample_every_s
            )
    except ChoiceError:
        return Refusal('video_choice_invalid')
    refused = _refusal_of_problems(run, inputs.facts, allowed=inputs.live)
    return refused or _run_choice(run, inputs.facts)


async def resolve_run(reads: ChoiceReads, video: StoredRun) -> RunChoice | Refusal:
    """The tasks of this run, or why it cannot run. Reads nothing but the choice and the model facts; deletes
    nothing."""
    try:
        inputs = await reads.choice_inputs()
    except (StoredChoiceInvalidError, IngestProfileUnresolvedError):
        return Refusal('video_choice_invalid')
    except ModelUnreadableError:
        return Refusal('model_missing')
    return plan_for(inputs, video)
