"""Which photos of a project a trained model of it was trained on (lane S8c).

A model's training set is the photo list of the export its run was made from: photo, export
(``dataset_export_photos``), run (``training_runs.dataset_export_id``), model
(``models.training_run_id``). Both links are ``ON DELETE SET NULL``, so a deleted run or export
ends the protection; run retention pins every run a trained model points at.

Every function takes a session inside ``project_tx`` and never commits. Each is one read-only
statement over a set. The literal ``IS NOT NULL`` predicates beside the joins let the planner
prove the partial indexes ``ix_training_runs_dataset_export_id`` and ``ix_models_training_run_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on

from src.db.models.photos import PhotoProvenance
from src.db.models.training import DatasetExportPhoto, Model, TrainingRun
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_TRAINED = 'trained'


def models_protecting_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[int, str]:
    """The oldest trained model of the project per photo: starts at
    ``ix_dataset_export_photos_photo_key``."""
    return (
        select(DatasetExportPhoto.photo_key, Model.name)
        .ext(distinct_on(DatasetExportPhoto.photo_key))
        .join_from(
            DatasetExportPhoto,
            TrainingRun,
            (TrainingRun.dataset_export_id == DatasetExportPhoto.export_id)
            & TrainingRun.dataset_export_id.is_not(None),
        )
        .join(Model, (Model.training_run_id == TrainingRun.id) & Model.training_run_id.is_not(None))
        .where(
            any_of(DatasetExportPhoto.photo_key, photo_keys),
            Model.project_id == project_id,
            Model.origin == _TRAINED,
        )
        .order_by(DatasetExportPhoto.photo_key, Model.created_at)
    )


async def models_protecting(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, str]:
    """For each of ``photo_keys`` that a trained model of the project saw, the oldest such model's
    name."""
    if not photo_keys:
        return {}
    rows = await session.execute(models_protecting_statement(project_id, photo_keys))
    return {r.photo_key: r.name for r in rows}


def models_protecting_import_statement(project_id: uuid.UUID, import_id: uuid.UUID) -> Select[str]:
    """The trained models of the project that saw any photo of the import, oldest first: one
    statement over the import's whole photo set (``ix_photo_provenance_import_id``)."""
    return (
        select(Model.name)
        .select_from(PhotoProvenance)
        .join(DatasetExportPhoto, DatasetExportPhoto.photo_key == PhotoProvenance.photo_key)
        .join(
            TrainingRun,
            (TrainingRun.dataset_export_id == DatasetExportPhoto.export_id)
            & TrainingRun.dataset_export_id.is_not(None),
        )
        .join(Model, (Model.training_run_id == TrainingRun.id) & Model.training_run_id.is_not(None))
        .where(
            PhotoProvenance.project_id == project_id,
            PhotoProvenance.import_id == import_id,
            Model.project_id == project_id,
            Model.origin == _TRAINED,
        )
        .group_by(Model.name)
        .order_by(func.min(Model.created_at), Model.name)
    )


async def models_protecting_import(
    session: AsyncSession, project_id: uuid.UUID, import_id: uuid.UUID
) -> list[str]:
    """The names :func:`models_protecting_import_statement` finds."""
    rows = await session.execute(models_protecting_import_statement(project_id, import_id))
    return [r.name for r in rows]
