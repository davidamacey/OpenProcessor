"""Response models for the /ingest endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config.faces import faces_enabled
from src.schemas.jobs import JobView


class BatchIndexedCounts(BaseModel):
    """Aggregate counts for batch ingestion."""

    global_: int = Field(
        default=0, alias='global', description='Number of global embeddings indexed'
    )
    vehicles: int = Field(default=0, description='Number of vehicle detections indexed')
    people: int = Field(default=0, description='Number of person detections indexed')
    faces: int = Field(default=0, description='Number of faces indexed')
    ocr: int = Field(default=0, description='Number of images with OCR indexed')

    model_config = ConfigDict(populate_by_name=True)


class DirectoryIngestResponse(BaseModel):
    """
    Response for directory bulk ingestion.

    Extends batch response with directory-specific metadata.
    """

    status: Literal['success', 'partial', 'error'] = Field(
        ..., description='Overall ingestion status'
    )
    directory: str = Field(..., description='Source directory path')
    total_files: int = Field(..., ge=0, description='Total image files found')
    total: int = Field(..., ge=0, description='Total images submitted for processing')
    processed: int = Field(default=0, ge=0, description='Successfully processed images')
    duplicates: int = Field(default=0, ge=0, description='Exact duplicates skipped')
    errors_count: int = Field(default=0, ge=0, description='Failed images count')
    indexed: BatchIndexedCounts = Field(
        default_factory=BatchIndexedCounts, description='Aggregate indexed counts'
    )
    near_duplicates: int = Field(
        default=0, ge=0, description='Images with near-duplicate candidates'
    )
    skipped_extensions: list[str] | None = Field(
        default=None, description='File extensions that were skipped'
    )
    total_time_ms: float | None = Field(default=None, description='Total processing time')
    faces_enabled: bool = Field(
        default_factory=faces_enabled,
        description='False when the deployment has face models off (OP_FACES_ENABLED=false): no face was detected or indexed',
    )
    error: str | None = Field(default=None, description='Error message if status is error')


class DirectoryIngestAccepted(BaseModel):
    """``202`` of ``POST /ingest/directory``: the job that ingests the directory."""

    job_id: str = Field(..., description='The directory_ingest job')
    status: Literal['queued'] = Field(..., description='Always queued at the start')
    status_url: str = Field(..., description='Where to read the job (GET)')


class DirectoryIngestStatus(BaseModel):
    """``GET /ingest/directory/{job_id}``: the job, and its result once it has one."""

    job: JobView = Field(..., description='The job row: status, progress, errors')
    directory: str | None = Field(default=None, description='Source directory path')
    result: DirectoryIngestResponse | None = Field(
        default=None, description='The ingest result, once the job finished'
    )
