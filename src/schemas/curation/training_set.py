"""Wire models of ``GET {P}/training_set`` and ``PUT {P}/training_set/detectors``."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingSetDetector(BaseModel):
    id: str = Field(description='The detector id: `name@version`, or the bare name for none.')
    name: str
    version: str = Field(description='The version as stored; empty for a detector with none.')
    label: str = Field(
        description='What to show: the name, or `name version` when two versions of one name are '
        'listed.'
    )
    in_training_set: bool = Field(
        description="Whether this detector's objects are part of the training set."
    )
    n_objects: int = Field(
        description='Objects this detector gave a box to (a lower bound when capped).'
    )
    n_labelled: int = Field(
        description='Of those, the objects a person labelled and did not leave out '
        '(a lower bound when capped).'
    )
    counts_capped: bool = Field(description='Both counts stopped at the cap: more exist.')


class TrainingSetResponse(BaseModel):
    revision: int = Field(
        description='The project settings revision (shared with every other setting, `0` when the '
        'project has no settings yet); send it back as `expected_revision`.'
    )
    detectors: list[TrainingSetDetector]


class TrainingSetDetectorsUpdate(BaseModel):
    """The detectors switched OFF; every other detector of the project is in. Applies at once."""

    excluded_detectors: list[str] = Field(
        description='Detector ids (`name@version`, or the bare name) to leave out.'
    )
    expected_revision: int = Field(ge=0)


class TrainingSetSaved(BaseModel):
    revision: int = Field(description='The settings revision after the save.')
    excluded_detectors: list[str]
