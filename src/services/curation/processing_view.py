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

from src.config.faces import faces_enabled
from src.config.footprint import staged_ingest
from src.db.session import project_tx
from src.domain import processing_words as words
from src.domain.processing_choice import (
    FEATURE_NEEDS,
    KIND_ALLOWED,
    PRESET_STAGES,
    PRESETS,
    STAGE_REQUIRES,
    STAGES,
    ChoiceError,
    ProcessingChoice,
    effects,
    needed_by,
    resolve_choice,
)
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
from src.services.curation.identity_text_mode import project_mode
from src.services.curation.vlm_policy import VlmPolicy
from src.services.record.context import active_region_profile


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.settings import SettingsRow
    from src.domain.processing_choice import PresetName, ProcessingStage


SECTION_IDENTITY_TEXT = 'identity_text'
SECTION_VLM = 'vlm'


@dataclass(frozen=True)
class ViewFacts:
    """What the view says that the choice does not hold."""

    revision: int
    faces_deployment: bool
    staged: bool
    identity_text_on: bool
    vlm_on: bool
    region_note: str | None


def stage_set(stages: frozenset[ProcessingStage]) -> ProcessingStages:
    return ProcessingStages(**{s: s in stages for s in STAGES})


def _stage_row(choice: ProcessingChoice, stage: ProcessingStage, facts: ViewFacts) -> StageRow:
    reason = None
    if stage not in KIND_ALLOWED[choice.kind]:
        reason = words.refusal('stage_not_supported', stage)
    elif stage == 'faces' and not facts.faces_deployment:
        reason = words.refusal('faces_disabled', stage)
    return StageRow(
        stage=stage,
        label=words.STAGE_LABELS[stage],
        description=words.STAGE_DESCRIPTIONS[stage],
        on=stage in choice.stages,
        available=reason is None,
        unavailable_reason=reason,
        needs=list(STAGE_REQUIRES.get(stage, ())),
        needed_by=list(needed_by(stage)),
        note=facts.region_note if stage == 'region' and stage in choice.stages else None,
    )


def _preset_option(choice: ProcessingChoice, name: PresetName, facts: ViewFacts) -> PresetOption:
    chosen = PRESET_STAGES[name][choice.kind]
    reason = None
    if name != 'custom':
        try:
            # the set this server runs for the preset, not the table's: faces off leaves faces out
            chosen = resolve_choice(
                choice.kind, preset=name, faces_enabled=facts.faces_deployment
            ).stages
        except ChoiceError as err:
            reason = words.refusal(err.reason, err.stage)
    return PresetOption(
        name=name,
        label=words.PRESET_LABELS[name],
        description=words.PRESET_DESCRIPTIONS[name],
        stages=None if chosen is None else stage_set(chosen),
        available=reason is None,
        unavailable_reason=reason,
    )


def _linked(choice: ProcessingChoice, facts: ViewFacts) -> list[LinkedSwitch]:
    out = [
        LinkedSwitch(
            key='identity_text',
            on=facts.identity_text_on,
            sentence=words.LINKED_IDENTITY_TEXT,
            section=SECTION_IDENTITY_TEXT,
        ),
        LinkedSwitch(key='vlm', on=facts.vlm_on, sentence=words.LINKED_VLM, section=SECTION_VLM),
    ]
    if choice.kind == 'library':
        out.append(LinkedSwitch(key='video', on=None, sentence=words.LINKED_VIDEO, section=None))
    return out


def build_view(
    choice: ProcessingChoice, facts: ViewFacts, backfill: list[BackfillStep] | None = None
) -> ProcessingView:
    """The view of ``choice``: one row per stage, one option per preset, one effect per feature, and the
    ``backfill`` steps of a write."""
    return ProcessingView(
        kind=choice.kind,
        preset=choice.preset,
        stages=stage_set(choice.stages),
        revision=facts.revision,
        stage_rows=[_stage_row(choice, s, facts) for s in STAGES],
        presets=[_preset_option(choice, p, facts) for p in PRESETS],
        effects=[
            FeatureEffect(
                feature=e.feature,
                label=words.FEATURE_LABELS[e.feature],
                available=e.available,
                sentence=None if e.available else words.FEATURE_OFF_SENTENCES[e.feature],
                needs=list(FEATURE_NEEDS[e.feature]),
            )
            for e in effects(choice)
        ],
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


async def gather_context(
    session: AsyncSession, project_id: uuid.UUID, row: SettingsRow | None
) -> ViewFacts:
    """The facts around a choice, read inside the caller's ``project_tx``; ``row`` is the settings
    row the choice was read from (``None`` for a project that has none)."""
    vlm = VlmPolicy.model_validate(row.vlm_policy) if row and row.vlm_policy else VlmPolicy()
    return ViewFacts(
        revision=0 if row is None else row.revision,
        faces_deployment=faces_enabled(),
        staged=staged_ingest(),
        identity_text_on=await project_mode(session, project_id) != 'off',
        vlm_on=vlm.scope != 'off',
        region_note=await _region_note(session, project_id),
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
        facts = await gather_context(session, project_id, row)
    return build_view(choice, facts, backfill)
