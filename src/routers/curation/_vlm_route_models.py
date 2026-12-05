"""Request and response models of the VLM label route
(:mod:`src.routers.curation.vlm`)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class VlmBatchAccepted(BaseModel):
    """The 202 body of the VLM batch route: the queued job, read at ``GET /jobs/{job_id}``."""

    job_id: str
    status: str


class VlmLabelBatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    crop_ids: list[str] = Field(..., min_length=1, max_length=5000)
