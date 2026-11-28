"""Wire shape of ``GET {P}/training_cohorts``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TrainingCohort(BaseModel):
    id: str
    label: str
    description: str
    cutoffs: dict[str, float]
    endpoint: str
    params: dict[str, Any]
    row_kind: Literal['crop', 'region']
    count: int | None = Field(
        default=None,
        description=(
            'Rows the cohort holds for the requested `class_id`, counted by the same query that '
            'serves its rows; at most 10,000 when `count_capped`; null when no class was asked for '
            'or when `count_unknown`.'
        ),
    )
    count_capped: bool = Field(
        default=False, description='The cohort holds more rows than `count` says.'
    )
    count_unknown: bool = Field(
        default=False,
        description='The count did not finish in time: `count` is null and the number is not known.',
    )


class TrainingCohortList(BaseModel):
    cohorts: list[TrainingCohort]


class CohortColumn(BaseModel):
    """One cohort of the summary: how to fetch its rows and how many it holds in all."""

    id: str
    label: str
    description: str
    cutoffs: dict[str, float]
    endpoint: str
    params: dict[str, Any]
    row_kind: Literal['crop', 'region']
    total: int = Field(
        description='Items the cohort holds, over every class and none; at most 10,000 when '
        '`total_capped`.'
    )
    total_capped: bool = Field(description='The cohort holds more items than `total` says.')
    total_unknown: bool = Field(
        description='The count did not finish in time (or its per-class counts were dropped for '
        'running over their budget): `total` means nothing, show "many".'
    )


class CohortRow(BaseModel):
    """One class (or detector label) with its count in every cohort."""

    class_id: int | None = Field(description='Null for a detector label the registry lacks.')
    class_name: str
    display_name: str = Field(description='The name to show; `class_name` is the id.')
    kind: Literal['class', 'detector'] = Field(
        description='`class`: an active registry class. `detector`: a label the detector named '
        'on items without a class, for which the registry has no class.'
    )
    counts: dict[str, int] = Field(description='Items per cohort id; every cohort is present.')
    counts_unknown: list[str] = Field(
        description='The cohort ids whose per-class counts were dropped for running over their '
        'budget: `counts` holds 0 for them and means nothing, show "many".'
    )


class TrainingCohortSummary(BaseModel):
    """``GET /training_cohorts/summary``: the classes x cohorts matrix, counted in one request."""

    cohorts: list[CohortColumn]
    rows: list[CohortRow] = Field(description='Classes by id, then the detector-only labels.')
