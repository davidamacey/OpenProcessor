"""Wire models of the embedding space routes."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.domain.embedding_spaces import Target


class EmbeddingModelEntry(BaseModel):
    model_key: str
    version: int
    display_name: str = Field(description='The encoder by name, with its version.')
    modalities: list[str]
    native_dim: int
    native_dim_label: str = Field(description='`native_dim` with its unit, e.g. "512 numbers".')
    matryoshka_dims: list[int]
    smaller_sizes_label: str = Field(
        description='The smaller sizes the encoder can also make, or that it has none.'
    )
    licence: str
    licence_label: str = Field(description='The license in words, to show instead of `licence`.')
    available: bool
    unavailable_reason: str | None = None
    availability_label: str = Field(description='Whether it can back a space now, as a sentence.')


class EmbeddingModelListResponse(BaseModel):
    models: list[EmbeddingModelEntry]


class EmbeddingSpaceView(BaseModel):
    space_key: str
    display_name: str = Field(
        description='The space by its encoder and size; `space_key` is the id.'
    )
    encoder_name: str = Field(description='The encoder by name, with its version.')
    target: Target
    target_label: str = Field(description='Words for `target`.')
    model_key: str
    model_version: int
    dim: int
    dim_label: str = Field(description='`dim` with its unit, e.g. "1,024 numbers".')
    role: Literal['primary', 'optional', 'candidate']
    role_label: str
    status: Literal['pending', 'building', 'ready', 'retiring', 'retired', 'failed']
    status_label: str
    ready_at: dt.datetime | None
    ready_at_note: str | None = Field(
        default=None,
        description='Why `ready_at` is null, in words; null when the day is served. A space that '
        'is ready but has no recorded day says so instead of "not yet".',
    )
    docs_with_vector: int | None = Field(
        description='Documents holding a vector in this space; null when the index was not asked.'
    )
    docs_with_vector_note: str | None = Field(
        default=None,
        description='Why `docs_with_vector` is null, in words; null when the count is served.',
    )
    docs_with_vector_label: str = Field(
        description='`docs_with_vector` with its unit ("0 vectors"), or `docs_with_vector_note` '
        'when the count was not read: the words to show in the Vectors cell.'
    )
    build_note: str | None = Field(
        default=None,
        description='What it means that the space has no build, and the one next step, in words; '
        'null when a run is served or the route does not read runs.',
    )
    run_id: str | None = Field(
        default=None,
        description='The newest re-index run of the space, whoever started it; null when none, '
        'or when the route does not ask (promote).',
    )
    run_mode: str | None = Field(
        default=None, description='Mode of that run (build, backfill, clear, relist).'
    )
    run_status: str | None = Field(
        default=None,
        description="The run's job status (queued, running, succeeded, failed, canceled ...).",
    )
    run_mode_label: str | None = Field(default=None, description='Words for `run_mode`.')
    run_status_label: str | None = Field(default=None, description='Words for `run_status`.')


class EmbeddingEvaluationView(BaseModel):
    id: str
    baseline_space_key: str
    candidate_space_key: str
    protocol: str
    verdict: str = Field(description='better, tie, worse or inconclusive.')
    metrics: dict[str, Any] = Field(description='Stored as written by the evaluation protocol.')
    sample_spec: dict[str, Any] = Field(description='Seed, strata and size of the sample.')
    counts_for_promote: bool = Field(
        description='The baseline is the current primary: the run a promote asks for.'
    )
    job_id: str | None
    created_at: dt.datetime
    created_by: str


class EmbeddingEvaluationListResponse(BaseModel):
    space_key: str
    target: Target
    primary_space_key: str | None = Field(description="The target's primary space now.")
    evaluated_against_primary: bool = Field(
        description='A run compares this space with the current primary; a promote does not '
        'answer embedding_evaluation_missing.'
    )
    evaluations: list[EmbeddingEvaluationView] = Field(description='Newest first.')


class EmbeddingSpaceListResponse(BaseModel):
    spaces: list[EmbeddingSpaceView]


class EmbeddingSpaceRegisterRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    model_key: str
    model_version: int = Field(ge=1)
    target: Target
    dim: int | None = Field(default=None, ge=1)


class EmbeddingBuildRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    mode: Literal['build', 'backfill'] = 'backfill'
    batch_size: int = Field(default=64, ge=1, le=512)


class EmbeddingPromoteRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    force: bool = Field(default=False, description='Waive the evaluation requirement (owner call).')


class EmbeddingSpaceStartResponse(BaseModel):
    """202 of register, build and retire: the space and the job that works on it."""

    space_key: str
    target: Target
    job_id: str | None = Field(description='Null when nothing needed a job (a never-built retire).')
    run_id: str | None
    bytes_estimate: int | None


class EmbeddingPromoteResponse(BaseModel):
    primary: EmbeddingSpaceView
    previous: EmbeddingSpaceView | None
    config_epoch: int


class EmbeddingReindexRunResponse(BaseModel):
    id: str
    space_key: str
    mode: str
    scope: dict[str, Any]
    docs_total: int | None
    docs_done: int
    docs_failed: int
    docs_skipped: int
    bytes_estimate: int | None
    started_at: dt.datetime | None
    finished_at: dt.datetime | None
    job_id: str
    job_status: str | None
    job_progress: dict[str, Any]


class EmbeddingRunCancelResponse(BaseModel):
    run_id: str
    job_status: str
    abandoned: bool
    space_status: str
    clear_job_id: str | None = None
