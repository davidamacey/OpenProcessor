"""Wire models of the processing choice: which stages of the photo pipeline a project runs.

The rules are in :mod:`src.domain.processing_choice` and the words in
:mod:`src.domain.processing_words`. The view serves every decision (what each stage needs, what a
missing stage breaks, which presets this project can use), so the frontend renders it and computes no
dependency itself. Every model refuses fields it does not know.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.processing_choice import ChoiceKind, PresetName, ProcessingStage
from src.domain.processing_words import AlwaysKey
from src.domain.staged_analysis import AnalysisScope
from src.schemas.curation.cluster_partitions import ClusterRunRequest
from src.schemas.curation.near_duplicates import NearDupRunRequest


class _Wire(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ProcessingStages(_Wire):
    """Whether each stage runs. Every field is required: a stage set is written whole."""

    detect: bool
    region: bool
    embed_crops: bool
    embed_frame: bool
    faces: bool
    ocr: bool
    near_duplicates: bool
    signals: bool
    clustering: bool
    previews: bool


class StageOverride(_Wire):
    """What one run skips. A run may only narrow the project's choice: `false` skips the stage (and the
    stages that need it), `true` or absent leaves the project's choice alone, and `true` for a stage
    the project has off is refused (422 `processing_invalid`, reason `stage_not_in_choice`)."""

    detect: bool | None = None
    region: bool | None = None
    embed_crops: bool | None = None
    embed_frame: bool | None = None
    faces: bool | None = None
    ocr: bool | None = None
    near_duplicates: bool | None = None
    signals: bool | None = None
    clustering: bool | None = None
    previews: bool | None = None

    def stated(self) -> dict[str, bool]:
        """The stages the run says something about, as the domain's :func:`narrow` takes them."""
        return self.model_dump(exclude_none=True)

    def skipped(self) -> dict[str, bool]:
        """Only the stages the run skips (`false` each): what a source or a run keeps, a `true` being the choice itself."""
        return {stage: False for stage, wanted in self.stated().items() if not wanted}


class ProcessingProposal(_Wire):
    """A choice to preview: exactly one of a named preset and a whole stage set."""

    preset: PresetName | None = Field(
        default=None,
        description='A named preset. `custom` is not a set to pick: send `stages` instead.',
    )
    stages: ProcessingStages | None = Field(
        default=None,
        description=(
            'The whole stage set. A set equal to a preset is stored under that preset name, '
            'any other under `custom`. For a library, `faces` is the library setting of the '
            'same name and is written with it.'
        ),
    )

    @model_validator(mode='after')
    def _one_of_preset_and_stages(self) -> Self:
        if (self.preset is None) == (self.stages is None):
            msg = 'send exactly one of preset and stages'
            raise ValueError(msg)
        return self


class ProcessingUpdate(ProcessingProposal):
    """``PUT`` body: the choice plus the settings revision the caller read."""

    expected_revision: int = Field(
        ge=0, description='The `revision` of the view the caller read; the settings row has one.'
    )


class StageRowOf[S: str](_Wire):
    """One stage of a family, as the page lists it (the photo family is :class:`StageRow`)."""

    stage: S
    label: str
    description: str
    on: bool
    available: bool = Field(description='Whether this kind of project and this server can run it.')
    unavailable_reason: str | None = Field(description='The sentence that says why not.')
    needs: list[S] = Field(description='Stages that must be on for this one.')
    needed_by: list[S] = Field(
        description='Stages that need this one: turning it off turns them off first.'
    )
    note: str | None = Field(description='A sentence about this stage in this project, or null.')


class StageRow(StageRowOf[ProcessingStage]):
    pass


class PresetOptionOf[P: str, T: BaseModel](_Wire):
    """One preset of a family (the photo family is :class:`PresetOption`)."""

    name: P
    label: str
    description: str
    stages: T | None = Field(
        description='The stages the preset sets for this kind; null for `custom`.'
    )
    available: bool
    unavailable_reason: str | None


class PresetOption(PresetOptionOf[PresetName, ProcessingStages]):
    pass


class FeatureEffectOf[S: str](_Wire):
    """What a feature does under a stage set (the photo family is :class:`FeatureEffect`)."""

    feature: str
    label: str
    available: bool = Field(description='Whether the feature works for new photos.')
    sentence: str | None = Field(description='What is lost, shown as a banner; null when it works.')
    needs: list[S]


class FeatureEffect(FeatureEffectOf[ProcessingStage]):
    pass


class LinkedSwitch(_Wire):
    """A switch shown here but stored elsewhere: this route never writes it."""

    key: Literal['plate_text', 'vlm', 'video']
    on: bool | None = Field(description='Null for video, which has no switch on this page.')
    sentence: str
    section: str | None = Field(description='The settings section that changes it, or null.')


class AlwaysPart(_Wire):
    key: AlwaysKey
    label: str


class BackfillFilter(_Wire):
    """The photos a backfill reads: the shape of the reprocess filter, limited to what a backfill needs."""

    all_images: bool = False
    missing_status: bool = False
    analysis_skipped: list[AnalysisScope] = Field(default_factory=list)


class BackfillTargets(_Wire):
    filter: BackfillFilter


class BackfillEmbed(_Wire):
    only_missing: bool = False
    parts: list[Literal['crop', 'frame', 'region']] | None = None


class BackfillReprocess(_Wire):
    """A reprocess request, as `POST /reprocess` takes it: send it back verbatim to run the backfill."""

    targets: BackfillTargets
    scopes: list[Literal['detect', 'region', 'embed', 'faces', 'ocr', 'signals']]
    region_mode: Literal['redetect', 'reverify'] = 'redetect'
    embed: BackfillEmbed = Field(default_factory=BackfillEmbed)
    dry_run: bool = False


class BackfillStepOf[S: str](_Wire):
    """What turning a stage on offers for the photos stored while it was off: a reprocess to run, or
    the action of a run that fills the stage, never both."""

    stage: S
    sentence: str
    suggested_reprocess: BackfillReprocess | None = Field(
        description='The request to `POST .../reprocess`; null for a stage an action fills.'
    )
    action: Literal['near_duplicates_run', 'cluster_run'] | None = Field(
        description=(
            '`near_duplicates_run` is `POST .../near_duplicates/runs`, `cluster_run` is '
            '`POST .../clusters/runs`; null for a stage a reprocess fills.'
        )
    )
    near_duplicates_request: NearDupRunRequest | None = Field(
        description='The body to `POST .../near_duplicates/runs`; set exactly for `near_duplicates_run`.'
    )
    cluster_request: ClusterRunRequest | None = Field(
        description='The body to `POST .../clusters/runs`; set exactly for `cluster_run`.'
    )


class BackfillStep(BackfillStepOf[ProcessingStage]):
    """What turning a stage on offers for the photos stored while it was off: a reprocess to run, or
    the action of a run that fills the stage, never both."""


class ProcessingView(_Wire):
    kind: ChoiceKind
    preset: PresetName
    stages: ProcessingStages
    revision: int = Field(description='The settings row revision to send as `expected_revision`.')
    stage_rows: list[StageRow]
    presets: list[PresetOption]
    effects: list[FeatureEffect]
    linked: list[LinkedSwitch]
    always: list[AlwaysPart]
    staged: bool = Field(
        description='Faces and text wait for the follow-up pass while `OP_STAGED_INGEST` is on.'
    )
    backfill: list[BackfillStep] = Field(
        default_factory=list,
        description=(
            'Filled only in the answer of a write: one step for each stage the write turned on, '
            'to run over the photos stored while it was off. Empty on a read and on a preview.'
        ),
    )
