"""Wire models of the curation loop: the steps, which are done, and what to do next."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


StepAction = Literal['adopt_detector_classes']

StepId = Literal[
    'ingest',
    'classes',
    'cluster',
    'activate',
    'label',
    'hotkeys',
    'near_dups',
    'export',
    'train',
    'probe',
    'review_disagreements',
    'audit',
]


class DetailLink(BaseModel):
    text: str = Field(description='The words of `detail` that name a screen; shown as the link.')
    section: str = Field(description='The project page the link opens, as `WorkflowStep.section`.')
    query: str | None = Field(default=None, description='Optional search string for the link.')


class WorkflowStep(BaseModel):
    id: StepId
    label: str = Field(description='What to do, for example "Create classes from the detector".')
    detail: str = Field(description='A served sentence with the counts behind `done`.')
    detail_link: DetailLink | None = Field(
        default=None,
        description='The screen `detail` names, so the client can link those words. Null when '
        '`detail` names none.',
    )
    done: bool
    section: str = Field(
        description='The project page that does it: `ingest`, `classes`, `workspace`, '
        '`quality/audit`, `export` or `train`.'
    )
    query: str | None = Field(default=None, description='Optional search string for the link.')
    action: StepAction | None = Field(
        default=None,
        description='A write the step offers instead of a page: `adopt_detector_classes` is '
        '`POST /label_ops/adopt_detector`. Null when the step is done or has none.',
    )


class WorkflowSteps(BaseModel):
    steps: list[WorkflowStep] = Field(description='The loop, in order.')
    next: WorkflowStep | None = Field(description='The first step that is not done.')
    workspace_default_view: Literal['gallery', 'clusters'] = Field(
        description='`clusters` when an item partition serves, else `gallery`.'
    )
