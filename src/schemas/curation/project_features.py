"""Wire models of ``GET`` and ``PATCH {project}/settings/features``: a project's curation features (plan 25 card E8).

:class:`ProjectFeatures` is the one definition of every feature, its default and its bounds: the answer carries it, the
``PATCH`` takes its fields, and the service stores it in ``project_settings.features``. The defaults are the ones the
environment variables had (``OP_SCORES_ENABLED`` and its siblings), so a project that never saved the screen behaves as
before. A ``PATCH`` changes the fields it sends; a field it leaves out keeps its stored value, and the merged document is
validated whole.
"""

from __future__ import annotations

from typing import Annotated, Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.schemas.curation.accounts import LabelledChoice
from src.schemas.curation.admin_settings import SettingWords


MAX_TERMS: Final = 200
MAX_TERM_LENGTH: Final = 64
DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE: Final = 0.5

ScoresMode = Literal['off', 'shadow', 'on']
Term = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TERM_LENGTH)
]


class ProjectFeatures(BaseModel):
    """The features of one project, with the defaults of a project that never saved them.

    ``probe_actionable_min_confidence`` gates the item wire's ``probe_actionable``: true only when the probe
    disagrees with the item's class and its top-1 posterior is at least this floor. Confidence, not entropy, is the
    signal: a Shannon entropy is bounded by ``log(nc)`` for the checkpoint's class count and would drift as the
    count changes, while the posterior is in ``[0, 1]`` whatever the count. 0.5 means the probe's top class holds a
    majority of the posterior mass.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    scores: ScoresMode = Field('off', description='Item quality scores: off, shadow or on.')
    semantic_search: bool = Field(True, description='Search items by describing them.')
    viz_projection: bool = Field(False, description='The two-dimensional map of the project.')
    select_diverse: bool = Field(False, description='Diverse selection of items.')
    generic_terms: list[Term] = Field(
        default_factory=list,
        max_length=MAX_TERMS,
        description='Proposed class names too general to offer as a new class (whole-name match).',
    )
    non_object_terms: list[Term] = Field(
        default_factory=list,
        max_length=MAX_TERMS,
        description='Proposed class names that are not an object; `x*` and `*x` match by prefix or suffix.',
    )
    probe_actionable_min_confidence: float = Field(
        DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="The probe's least confidence before its class is offered for an item it disagrees with.",
    )


class ProjectFeaturesPatch(BaseModel):
    """``PATCH {project}/settings/features``: a field left out is unchanged. A stale ``expected_revision`` is 409."""

    model_config = ConfigDict(extra='forbid')

    expected_revision: int = Field(
        ge=0, description='The `revision` of the answer this change is made from.'
    )
    scores: ScoresMode | None = Field(None, description='Item quality scores.')
    semantic_search: bool | None = None
    viz_projection: bool | None = None
    select_diverse: bool | None = None
    generic_terms: list[Term] | None = Field(None, max_length=MAX_TERMS)
    non_object_terms: list[Term] | None = Field(None, max_length=MAX_TERMS)
    probe_actionable_min_confidence: float | None = Field(None, ge=0.0, le=1.0)

    @model_validator(mode='after')
    def _no_null(self) -> Self:
        """No feature has a cleared state: a field is set to a value, or left out."""
        empty = sorted(
            n for n in self.model_fields_set - {'expected_revision'} if getattr(self, n) is None
        )
        if empty:
            msg = f'{", ".join(empty)}: cannot be null; send a value or leave the field out'
            raise ValueError(msg)
        return self

    def changes(self) -> dict[str, Any]:
        """The fields the request sent, with their values."""
        return {
            name: getattr(self, name)
            for name in sorted(self.model_fields_set - {'expected_revision'})
        }


class FloatBounds(BaseModel):
    """What a fractional setting accepts and what it is when left out."""

    minimum: float
    maximum: float
    default: float


class ProjectFeaturesOptions(BaseModel):
    """The choices and limits the screen draws, so it holds none of its own."""

    scores: list[LabelledChoice]
    probe_actionable_min_confidence: FloatBounds
    max_terms: int
    max_term_length: int


class ProjectFeaturesAnswer(ProjectFeatures):
    """``GET`` and the answer of a ``PATCH``: the features, the revision to send back, and the words and options."""

    revision: int = Field(
        description='`0` while nothing is stored (every default); send it back as `expected_revision`.'
    )
    stored: bool = Field(
        description='Whether this project has saved its features; false reads every default.'
    )
    settings: list[SettingWords]
    options: ProjectFeaturesOptions
