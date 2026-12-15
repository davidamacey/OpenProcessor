"""Wire models of ``GET /quality/readiness``: the dataset-level "ready to train" checklist."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

from src.domain.display_names import class_display_name


ReadinessSeverity = Literal['ok', 'warn', 'block']
Verdict = Literal['ready', 'warn', 'blocked']


class ReadinessLink(BaseModel):
    """Where the check's work is: a project page and, for the Workspace, its address query."""

    section: str = Field(
        description='The project page: `workspace`, `export`, `quality/audit` or `classes`.'
    )
    query: str | None = Field(
        description='The search string of the page address (for the Workspace: `view`, `queue`, '
        'and the item filter keys it understands); null for none.'
    )
    label: str = Field(description='The act the link leads to, as the words of its button.')


class ReadinessClassRow(BaseModel):
    """One class a check names: how many of what, and for the audit its precision."""

    class_name: str
    count: int = Field(description='What the check counts for this class.')
    precision: float | None = Field(
        default=None, description='Audited precision of the detector for this class, if audited.'
    )
    ci_low: float | None = Field(default=None, description='Wilson 95% interval, lower bound.')
    ci_high: float | None = Field(default=None, description='Wilson 95% interval, upper bound.')

    # A plain method: computed_field wraps it in the property itself, and mypy rejects any decorator above an
    # explicit @property (mypy issue 14461). Read it through model_dump.
    @computed_field(description='The name to show; `class_name` is the id.')
    def display_name(self) -> str:
        return class_display_name(self.class_name)


class ReadinessCheck(BaseModel):
    id: str
    label: str = Field(description='The served name of the check.')
    severity: ReadinessSeverity
    message: str
    count: int | None = Field(description='The number the message is about; null when none.')
    count_capped: bool = Field(
        default=False,
        description='`count` stopped at the counting cap: there are at least that many.',
    )
    link: ReadinessLink | None
    classes: list[ReadinessClassRow] = Field(
        description='The classes the message names (worst first); empty when none.'
    )


class ClassCoverage(BaseModel):
    """Items of one active class by how far a person has checked them."""

    class_name: str
    validated: int = Field(description='Checked by a person or an import.')
    machine_only: int = Field(description='A machine set the class (VLM, classifier), unchecked.')
    detector_only: int = Field(description='Only the detector named the class, unchecked.')
    test: int = Field(description='In the frozen test holdout.')
    photos: int = Field(
        description='Photos holding a checked object of the class that an export would write, '
        'outside the frozen test set (every object of a photo shares one split); at least this '
        'many when the count stopped at the counting cap.'
    )

    # A plain method: computed_field wraps it in the property itself, and mypy rejects any decorator above an
    # explicit @property (mypy issue 14461). Read it through model_dump.
    @computed_field(description='The name to show; `class_name` is the id.')
    def display_name(self) -> str:
        return class_display_name(self.class_name)


class DatasetReadiness(BaseModel):
    verdict: Verdict
    checks: list[ReadinessCheck]
    coverage: list[ClassCoverage]
    min_photos_per_class: int = Field(
        description='The fewest photos a class needs for an export to give it both a training and '
        'a validation example (`coverage[].photos` is judged against it).'
    )
    computed_at: str = Field(description='When the checks were computed (UTC, ISO 8601).')


__all__ = [
    'ClassCoverage',
    'DatasetReadiness',
    'ReadinessCheck',
    'ReadinessClassRow',
    'ReadinessLink',
    'ReadinessSeverity',
    'Verdict',
]
