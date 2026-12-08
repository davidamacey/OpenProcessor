"""Record-to-wire helpers of the projects routes."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.config.projects import ARCHIVABLE_STATUSES, UNARCHIVABLE_STATUSES
from src.schemas.curation.projects import (
    EncoderMismatch as EncoderMismatchWire,
    ProjectCounts,
    ProjectSummary,
)
from src.services.embedding_spaces.encoder_guard import EncoderMismatch, encoder_mismatch_of
from src.services.projects.listing import SELECTABLE


async def encoder_mismatch(slug: str) -> EncoderMismatch | None:
    """The record's ``encoder_mismatch`` input: ``None`` for a project on the encoders' spaces."""
    return await encoder_mismatch_of(slug)


def summarize(
    record: Any, counts: ProjectCounts, mismatch: EncoderMismatch | None
) -> ProjectSummary:
    from src.config.project_context import bind_project
    from src.config.projects import DEFAULT_SLUG

    with bind_project(record):
        from src.config.project_context import project_api_base

        prefix = project_api_base()
    is_default = record.slug == DEFAULT_SLUG
    paused = record.paused_at is not None
    return ProjectSummary(
        slug=record.slug,
        display_name=record.display_name,
        description=record.description,
        prefix=prefix,
        status=record.status,
        kind=record.kind,
        writable=record.status == 'active',
        selectable=record.status in SELECTABLE,
        is_default=is_default,
        deletable=not (is_default or record.reserved),
        archivable=not record.reserved and record.status in ARCHIVABLE_STATUSES,
        unarchivable=not record.reserved and record.status in UNARCHIVABLE_STATUSES,
        revision=record.revision,
        created_at=record.created_at,
        updated_at=record.updated_at,
        counts=counts,
        origin=record.origin,
        paused=paused,
        encoder_mismatch=None
        if mismatch is None
        else EncoderMismatchWire.model_validate(asdict(mismatch)),
    )


def resources_wire(resources: Any) -> dict[str, Any]:
    return {
        'class_registry_path': str(resources.class_registry_path),
        'export_root': str(resources.export_root),
        'upload_root': str(resources.upload_root),
        'bakeoff_eval_root': str(resources.bakeoff_eval_root),
        'project_state_dir': str(resources.project_state_dir),
        'bakeoff_results_dir': str(resources.bakeoff_results_dir),
        'mlflow_experiment': resources.mlflow_experiment,
        'model_prefix': resources.model_prefix,
    }
