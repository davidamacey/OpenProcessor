"""Body of a stored ``ingest_profile``: the list of detectors a project's ingest runs.

Only the ingest-relevant knobs are exposed. A field left ``None`` inherits the
deployment's ``OP_INGEST_PRIMARY_*`` value (first entry) or ``OP_INGEST_SECONDARY_*``
value (every later entry), and the profile's ``name`` (hence the ``class_source``
vocabulary) is never settable, so it cannot fork per project. A stored profile never assigns registry class ids:
its detections are proposals, or are resolved by name through the ingest policy.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.utils.class_names import confine_labels_path


class IngestDetectorSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')

    model: str = Field(min_length=1)
    version: str = '1'
    input_size: int | None = Field(default=None, ge=32, le=4096)
    # labels.txt-style file naming the model's classes; empty reads the one in
    # the model's own Triton directory.
    labels_path: str = ''
    confidence_floor: float | None = Field(default=None, ge=0.0, le=1.0)
    batch_limit: int | None = Field(default=None, ge=1, le=256)
    # ``fused``: the model serves boxes ready to use (the [300, 6] ``output0``);
    # ``raw``: boxes that need suppression. The first entry is always ``fused``.
    output: Literal['fused', 'raw'] = 'fused'

    @field_validator('labels_path')
    @classmethod
    def _labels_path_in_model_repository(cls, value: str) -> str:
        if value:
            confine_labels_path(value)
        return value


class IngestProfileBody(BaseModel):
    model_config = ConfigDict(extra='forbid')

    # 1 to ``OP_INGEST_MAX_DETECTORS`` entries; the product cap, the duplicate
    # model rule and the ``fused`` first entry are checked in
    # ``ingest_profile_validation`` so each refusal is a served sentence.
    detectors: list[IngestDetectorSpec] = Field(min_length=1)


__all__ = ['IngestDetectorSpec', 'IngestProfileBody']
