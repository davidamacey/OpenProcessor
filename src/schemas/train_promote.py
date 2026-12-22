"""Wire models of the promote routes: ``POST /train/promote/{job_id}``, its job-status
poll and ``/reload_promoted``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.schemas.renamed_fields import refuse_renamed_fields


class PromoteRequest(BaseModel):
    """Body for ``POST {api_prefix}/train/promote/{job_id}``."""

    served_name: str = Field(
        ...,
        description=(
            'Desired served model name (lowercase letters, digits, underscore, hyphen). The model is served as '
            '`<project>__<served_name>` (no prefix for `default`); the final name is returned as '
            '`served_name` in the promote result and job status.'
        ),
        min_length=1,
        max_length=64,
    )
    max_batch_size: int = Field(
        default=8,
        ge=1,
        le=64,
        description='Frame engine dynamic-batch upper bound. Must match what the '
        'ONNX export was done with (default 8).',
    )
    input_size: int = Field(
        default=640,
        ge=64,
        le=2048,
        description='Square input dim. Must match the ONNX export.',
    )
    overwrite: bool = Field(
        default=False,
        description='If a served model with this name exists, delete it first.',
    )
    force: bool = Field(
        default=False,
        description=(
            'Bypass the promote gate (mAP50 ≥ 0.65, no class precision < 0.50, '
            'no class with support < 5). Use only for known-good experimental runs.'
        ),
    )

    @model_validator(mode='before')
    @classmethod
    def _a_renamed_field_names_its_replacement(cls, data: Any) -> Any:
        return refuse_renamed_fields(data)


class PromoteResponse(BaseModel):
    job_id: str
    served_name: str
    onnx_path: str
    config_path: str
    labels_path: str
    frame_engine_loaded: bool
    force_used: bool = False
    gate_report: dict[str, Any] | None = None
    lineage_stamped: bool = False
    class_remap_source: str = 'none'
    # Truthful static hint, not a live measurement: see
    # ModelPromoter.PromoteResult.cold_start_expected_on_first_inference.
    cold_start_expected_on_first_inference: bool = True
    # Why no TensorRT engine was built when the settings only prefer one (`auto`): the frame engine
    # serves the model on rust. None when every engine was built or none is needed.
    engine_message: str | None = None


class PromoteJobStatus(BaseModel):
    """A promote job (``POST /train/promote/{job_id}``)."""

    promote_id: str
    job_id: str
    served_name: str
    status: Literal['queued', 'exporting', 'loading', 'building', 'warming', 'done', 'failed']
    error: str | None = None
    result: PromoteResponse | None = None
    started_at: str | None = None
    updated_at: str | None = None
    finished_at: str | None = None
    poll_after_s: int | None = None


class ReloadPromotedResponse(BaseModel):
    status: str
    reloaded: list[str] = []
    failed: list[str] = []
