"""The job spec the API writes for the evaluator (not a route)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.schemas.bakeoff.models import ModelMode, ModelSource, QuantFormat, TrainTestOverlap


def _exactly_one(where: str, path: str | None, store_key: str | None) -> None:
    if (path is None) == (store_key is None):
        raise ValueError(f'{where}: give either a folder path or a store key, not both or neither')


class JobDataset(BaseModel):
    id: str
    dir_name: str
    path: str | None = Field(
        default=None, description='The export or set as a folder the evaluator can read'
    )
    store_key: str | None = Field(
        default=None,
        description='The export as a store key (a bucket): the evaluator downloads it itself',
    )
    test_label_sha: str | None
    frozen_test_sha: str | None
    eval_class_ids: list[int]

    @model_validator(mode='after')
    def _one_location(self) -> JobDataset:
        _exactly_one(f'dataset {self.id}', self.path, self.store_key)
        return self


class JobModel(BaseModel):
    model: str
    display_name: str
    source: ModelSource
    run_id: str | None
    backend: str
    weights: str | None
    imgsz: int | None
    mode: ModelMode
    backend_options: dict[str, Any]
    triton_model: str | None
    training_data: str | None
    class_map_by_dataset: dict[str, dict[str, Any] | None] = Field(
        description='ClassMapping dict per dataset id; null = name-match in the evaluator'
    )
    train_test_overlap_by_dataset: dict[str, TrainTestOverlap | None]


class JobQuantize(BaseModel):
    run_id: str
    model_key_prefix: str
    checkpoint: str
    imgsz: int
    calib_dataset: str | None = Field(
        default=None, description='The calibration export as a folder the evaluator can read'
    )
    calib_store_key: str | None = Field(
        default=None,
        description='The calibration export as a store key (a bucket): the evaluator downloads it',
    )
    calib_split: Literal['train', 'val']
    n_calib: int
    formats: list[QuantFormat]
    throughput: bool
    out_root: str
    class_map_by_dataset: dict[str, dict[str, Any] | None]

    @model_validator(mode='after')
    def _one_location(self) -> JobQuantize:
        _exactly_one('quantize', self.calib_dataset, self.calib_store_key)
        return self


class BakeoffJobSpec(BaseModel):
    schema_version: Literal[2] = 2
    job_id: str
    profile: str | None
    out_dir: str
    datasets: list[JobDataset]
    models: list[JobModel]
    quantize: JobQuantize | None = None
