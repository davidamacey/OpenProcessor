"""Wire models of the processing choice: which stages of the photo pipeline a project runs.

The rules are in :mod:`src.domain.processing_choice` and the words in
:mod:`src.domain.processing_words`. The view serves every decision (what each stage needs, what a
missing stage breaks, which presets this project can use), so the frontend renders it and computes no
dependency itself. Every model refuses fields it does not know.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.domain.processing_choice import ChoiceKind, PresetName, ProcessingStage
from src.domain.processing_words import AlwaysKey
from src.domain.staged_analysis import AbsentScope, AnalysisScope
from src.domain.video_choice import DEFAULT_SAMPLE_EVERY_S, VideoPresetName, VideoStage
from src.schemas.curation.cluster_partitions import ClusterRunRequest
from src.schemas.curation.near_duplicates import NearDupRunRequest


class _Wire(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ProcessingStages(_Wire):
    """Whether each stage runs. Every field is required: a stage set is written whole."""

    detect: bool
    pose: bool
    obb: bool
    open_vocab: bool
    classify: bool
    region: bool
    embed_crops: bool
    embed_frame: bool
    faces: bool
    expressions: bool
    face_traits: bool
    ocr: bool
    plates: bool
    near_duplicates: bool
    signals: bool
    clustering: bool
    previews: bool


class StageOverride(_Wire):
    """What one run skips. A run may only narrow the project's choice: `false` skips the stage (and the
    stages that need it), `true` or absent leaves the project's choice alone, and `true` for a stage
    the project has off is refused (422 `processing_invalid`, reason `stage_not_in_choice`)."""

    detect: bool | None = None
    pose: bool | None = None
    obb: bool | None = None
    open_vocab: bool | None = None
    classify: bool | None = None
    region: bool | None = None
    embed_crops: bool | None = None
    embed_frame: bool | None = None
    faces: bool | None = None
    expressions: bool | None = None
    face_traits: bool | None = None
    ocr: bool | None = None
    plates: bool | None = None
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
            'same name and is written with it; `plates` is the plate mode of the privacy settings, '
            'which this route never writes, so a read answers with the setting as it stands.'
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
    needs_any: list[S] = Field(
        description='Stages of which at least one must be on for this one; empty when it has no such need.'
    )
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
    on: bool | None = Field(
        description='Whether any video task is on for `video`; null when the stored video choice cannot be read.'
    )
    sentence: str
    section: str | None = Field(description='The settings section that changes it, or null.')


class AlwaysPart(_Wire):
    key: AlwaysKey
    label: str


class BackfillFilter(_Wire):
    """The photos a backfill reads: the shape of the reprocess filter, limited to what a backfill needs."""

    all_images: bool = False
    missing_status: bool = False
    analysis_pending: list[AnalysisScope] = Field(default_factory=list)
    analysis_skipped: list[AnalysisScope] = Field(default_factory=list)
    analysis_absent: list[AbsentScope] = Field(default_factory=list)
    open_vocab_status: list[Literal['not_run']] = Field(default_factory=list)


class BackfillTargets(_Wire):
    filter: BackfillFilter


class BackfillEmbed(_Wire):
    only_missing: bool = False
    parts: list[Literal['crop', 'frame', 'region']] | None = None


class BackfillReprocess(_Wire):
    """A reprocess request, as `POST /reprocess` takes it: send it back verbatim to run the backfill."""

    targets: BackfillTargets
    scopes: list[
        Literal[
            'detect',
            'pose',
            'obb',
            'open_vocab',
            'classify',
            'region',
            'embed',
            'faces',
            'expressions',
            'ocr',
            'signals',
            'focus',
        ]
    ]
    region_mode: Literal['redetect', 'reverify'] = 'redetect'
    embed: BackfillEmbed = Field(default_factory=BackfillEmbed)
    dry_run: bool = False


class VideoBackfillRequest(_Wire):
    """The body that opens a library's analyzed videos that lack a stage: the library's video choice, plus what
    each video stores, runs again for them."""

    missing_stage: VideoStage


class BackfillStepOf[S: str](_Wire):
    """One button of a backfill: the stage a write turned on and what the button says (the photo family is
    :class:`BackfillStep`, the video family :class:`VideoBackfillStep`)."""

    stage: S
    sentence: str


class BackfillStep(BackfillStepOf[ProcessingStage]):
    """What turning a stage on offers for the photos stored while it was off: a reprocess to run, or
    the action of a run that fills the stage, never both."""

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


MAX_MODEL_NAME_CHARS = 64
"""A model name is a slug of 1 to 64 characters (``SERVED_NAME_RE`` in ``src/services/models/model_export.py``)."""
MAX_CLASS_NAME_CHARS = 128
"""As a class name in ``src/schemas/curation/images.py``."""
MAX_CLASSES = 5000
"""As the classes of one project in ``src/services/curation/accept_machine.py``."""
ClassName = Annotated[str, StringConstraints(min_length=1, max_length=MAX_CLASS_NAME_CHARS)]


class VideoStages(_Wire):
    """Whether each video stage runs. Every field is required: a stage set is written whole."""

    detect: bool
    faces: bool
    embed_frame: bool
    ocr: bool
    plates: bool
    pose: bool
    open_vocab: bool


class VideoChoiceBody(_Wire):
    """A video choice to preview or store: exactly one of a named preset and a whole stage set, and what the
    detector, the classes and the stills are."""

    preset: VideoPresetName | None = Field(
        default=None,
        description='A named preset. `custom` is not a set to pick: send `stages` instead.',
    )
    stages: VideoStages | None = Field(
        default=None,
        description=(
            'The whole stage set. A set equal to a preset is stored under that preset name, any other '
            'under `custom`. `faces` and `plates` are on only while the library and the server both '
            'allow them (and `plates` while the detector finds a vehicle); neither is ever stored here.'
        ),
    )
    detector: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MODEL_NAME_CHARS,
        description='The object model of `detect`; null: the server default. Ignored while `detect` is off.',
    )
    classes: list[ClassName] = Field(
        default_factory=list,
        max_length=MAX_CLASSES,
        description=(
            'Class names of the detector to keep; empty: every class. This narrows what is stored, '
            'not what the detector runs. Ignored while `detect` is off.'
        ),
    )
    sample_every_s: float = Field(
        default=DEFAULT_SAMPLE_EVERY_S,
        description='Seconds between the sampled frames; one of the served `intervals`.',
    )
    keep_stills: bool | None = Field(
        default=None,
        description=(
            'Keep boxed stills of the videos for labeling. Left out: off, except for the preset '
            '`label_objects`, which keeps them. `false` with `label_objects` is refused '
            '(`missing_dependency` on `keep_stills`).'
        ),
    )

    @model_validator(mode='after')
    def _one_of_preset_and_stages(self) -> Self:
        if (self.preset is None) == (self.stages is None):
            msg = 'send exactly one of preset and stages'
            raise ValueError(msg)
        return self


class VideoChoiceUpdate(VideoChoiceBody):
    """``PUT`` body: the choice plus the settings revision the caller read."""

    expected_revision: int = Field(
        ge=0, description='The `revision` of the view the caller read; the settings row has one.'
    )


class VideoStageRow(StageRowOf[VideoStage]):
    engine_note: str | None = Field(
        default=None,
        description=(
            'Set when this stage is on and no answering video engine runs the whole set, so videos will wait; '
            'null otherwise. Only video rows carry it.'
        ),
    )


class VideoPresetOption(PresetOptionOf[VideoPresetName, VideoStages]):
    pass


class VideoFeatureEffect(FeatureEffectOf[VideoStage]):
    pass


class VideoBackfillStep(BackfillStepOf[VideoStage]):
    """What turning a video stage on offers for the videos analyzed while it was off."""

    action: Literal['videos_reanalyse'] = Field(
        description='`videos_reanalyse` is `POST .../library/videos/analyse`.'
    )
    request: VideoBackfillRequest = Field(
        description='The body to `POST .../library/videos/analyse`.'
    )


class VideoWaiting(_Wire):
    """Videos left waiting because their analysis was refused, and why."""

    reason: str = Field(
        description='The refusal code (`model_missing`, `would_drop_outputs`, ...).'
    )
    sentence: str
    videos: int = Field(ge=1)


class DetectorOption(_Wire):
    """An object detector a video may run."""

    model: str
    label: str
    classes: list[str] = Field(description="The detector's class names.")
    default: bool = Field(
        description='Whether this is the server default (what a null `detector` runs).'
    )


class VideoChoiceView(_Wire):
    """What the library's videos run, with every decision the page needs."""

    preset: VideoPresetName
    stages: VideoStages
    detector: str | None
    classes: list[str]
    sample_every_s: float
    keep_stills: bool
    revision: int = Field(description='The settings row revision to send as `expected_revision`.')
    stage_rows: list[VideoStageRow]
    presets: list[VideoPresetOption]
    effects: list[VideoFeatureEffect]
    detectors: list[DetectorOption]
    more_not_listed: bool = Field(
        default=False,
        description='More detectors are allowed than `detectors` lists: the offer is cut at its bound.',
    )
    intervals: list[float] = Field(
        description='The still intervals, in seconds, a video may be sampled at.'
    )
    not_followed: list[str] = Field(
        description='Sentences about video tasks that run although the photo task of the same name is off.'
    )
    waiting: list[VideoWaiting] = Field(
        default_factory=list,
        description='Videos refused, by reason: each is opened again when its cause is gone.',
    )
    backfill: list[VideoBackfillStep] = Field(
        default_factory=list,
        description=(
            'Filled only in the answer of a write: one step for each stage the write turned on, to run '
            '(`POST .../library/videos/analyse` with its `request`) over the videos analyzed while it was off. '
            'Empty on a read and on a preview.'
        ),
    )
