"""The served view of a project's processing choice: stage rows, presets, effects and linked switches.

:func:`build_view` is pure (a choice and the facts around it in, wire model out), so the rules it
serves are testable without a database. :func:`gather_context` reads the facts that live elsewhere:
the plate-text policy, the VLM policy and the region profile. The decisions come from
:mod:`src.domain.processing_choice` and the words from :mod:`src.domain.processing_words`; nothing
here decides what is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.footprint import staged_ingest
from src.db.session import project_tx
from src.domain import processing_words as words
from src.domain.processing_choice import KIND_ALLOWED, STAGES, ProcessingChoice, family_for
from src.domain.stage_choice import DISABLED_REASON, switch_of
from src.schemas.curation.processing import (
    AlwaysPart,
    BackfillStep,
    FeatureEffect,
    LinkedSwitch,
    PresetOption,
    ProcessingStages,
    ProcessingView,
    StageRow,
)
from src.services.config_store.project_usage import UnreadableRegionProfileError
from src.services.curation.plate_text_mode import project_mode
from src.services.curation.processing_store import (
    StoredChoiceInvalidError,
    video_of_row,
    video_switches,
)
from src.services.curation.stage_rows import feature_effects, preset_options, stage_rows
from src.services.curation.stage_switches import switches
from src.services.curation.vlm_policy import VlmPolicy
from src.services.library.settings import row_values
from src.services.record.context import active_region_profile


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.settings import SettingsRow
    from src.domain.processing_choice import ChoiceKind, ProcessingStage
    from src.domain.stage_choice import Switch


SECTION_PLATE_TEXT = 'plate_text'
SECTION_VLM = 'vlm'
SECTION_VIDEO = 'video'


@dataclass(frozen=True)
class ViewFacts:
    """What the view says that the choice does not hold."""

    revision: int
    allowed: frozenset[Switch]
    """The switches the deployment allows."""
    staged: bool
    plate_text_on: bool
    vlm_on: bool
    region_note: str | None
    video_on: bool | None = None
    """Whether any video task is on (a library); ``None``: the stored video choice cannot be read, or a workspace."""
    off: frozenset[ProcessingStage] = frozenset()
    """The stages a turned-off model takes away."""


def stage_set(stages: frozenset[ProcessingStage]) -> ProcessingStages:
    return ProcessingStages(**{s: s in stages for s in STAGES})


def _unavailable(choice: ProcessingChoice, facts: ViewFacts) -> dict[ProcessingStage, str]:
    """The sentence of each stage this kind of project or this server cannot run."""
    family = family_for(choice.kind, facts.off)
    out: dict[ProcessingStage, str] = {}
    for stage in STAGES:
        if stage not in KIND_ALLOWED[choice.kind]:
            out[stage] = words.refusal('stage_not_supported', stage)
        elif stage in family.off:
            out[stage] = words.refusal('stage_not_built', stage)
        else:
            switch = switch_of(family, stage)
            if switch is not None and switch not in facts.allowed:
                out[stage] = words.refusal(DISABLED_REASON[switch], stage)
    return out


def _notes(choice: ProcessingChoice, facts: ViewFacts) -> dict[ProcessingStage, str]:
    """The sentence about a stage in this project: the region profile's, while the stage is on, and for a library
    where the plate switch is."""
    out: dict[ProcessingStage, str] = {}
    if facts.region_note and 'region' in choice.stages:
        out['region'] = facts.region_note
    if 'plates' in family_for(choice.kind).allowed:
        out['plates'] = words.PLATES_SWITCH_NOTE
    return out


def _linked(choice: ProcessingChoice, facts: ViewFacts) -> list[LinkedSwitch]:
    out = [
        LinkedSwitch(
            key='plate_text',
            on=facts.plate_text_on,
            sentence=words.LINKED_PLATE_TEXT,
            section=SECTION_PLATE_TEXT,
        ),
        LinkedSwitch(key='vlm', on=facts.vlm_on, sentence=words.LINKED_VLM, section=SECTION_VLM),
    ]
    if choice.kind == 'library':
        sentence = {
            None: words.LINKED_VIDEO_UNREADABLE,
            True: words.LINKED_VIDEO_ON,
            False: words.LINKED_VIDEO_OFF,
        }[facts.video_on]
        out.append(
            LinkedSwitch(key='video', on=facts.video_on, sentence=sentence, section=SECTION_VIDEO)
        )
    return out


def build_view(
    choice: ProcessingChoice, facts: ViewFacts, backfill: list[BackfillStep] | None = None
) -> ProcessingView:
    """The view of ``choice``: one row per stage, one option per preset, one effect per feature, and the
    ``backfill`` steps of a write."""
    family = family_for(choice.kind, facts.off)
    return ProcessingView(
        kind=choice.kind,
        preset=choice.preset,
        stages=stage_set(choice.stages),
        revision=facts.revision,
        stage_rows=stage_rows(
            family,
            words.PHOTO,
            choice.stages,
            StageRow,
            reasons=_unavailable(choice, facts),
            notes=_notes(choice, facts),
        ),
        presets=preset_options(
            family,
            words.PHOTO,
            PresetOption,
            stage_set,
            allowed=facts.allowed,
            refusal=lambda err: words.refusal(err.reason, err.stage),
        ),
        effects=feature_effects(family, words.PHOTO, choice.stages, FeatureEffect),
        linked=_linked(choice, facts),
        always=[AlwaysPart(key=k, label=v) for k, v in words.ALWAYS_LABELS.items()],
        staged=facts.staged and choice.kind == 'library',
        backfill=backfill or [],
    )


async def _region_note(session: AsyncSession, project_id: uuid.UUID) -> str | None:
    try:
        profile = await active_region_profile(session, project_id)
    except UnreadableRegionProfileError:
        return words.REGION_PROFILE_UNREADABLE
    return words.NO_REGION_PROFILE if profile is None else None


def _video_on(row: SettingsRow | None, live: frozenset[Switch]) -> bool | None:
    try:
        return bool(video_of_row(row, live).choice.stages)
    except StoredChoiceInvalidError:
        return None


async def gather_context(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, row: SettingsRow | None
) -> ViewFacts:
    """The facts around a choice, read inside the caller's ``project_tx``; ``row`` is the settings
    row the choice was read from (``None`` for a project that has none)."""
    found = await switches(session, project_id, None if kind == 'workspace' else row_values(row))
    vlm = VlmPolicy.model_validate(row.vlm_policy) if row and row.vlm_policy else VlmPolicy()
    return ViewFacts(
        revision=0 if row is None else row.revision,
        allowed=found.allowed,
        off=found.off,
        staged=staged_ingest(),
        plate_text_on=await project_mode(session, project_id) != 'off',
        vlm_on=vlm.scope != 'off',
        region_note=await _region_note(session, project_id),
        video_on=_video_on(row, await video_switches(session, project_id, row)),
    )


async def view_of(
    session: AsyncSession,
    project_id: uuid.UUID,
    choice: ProcessingChoice,
    row: SettingsRow | None,
    backfill: list[BackfillStep] | None = None,
) -> ProcessingView:
    """The served view of ``choice`` for the project, with the facts read in a project transaction."""
    async with project_tx(session, project_id):
        facts = await gather_context(session, project_id, choice.kind, row)
    return build_view(choice, facts, backfill)
