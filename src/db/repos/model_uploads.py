"""The registry rows an uploaded model's export writes: its ``models`` version.

The start path of ``POST /models/upload`` and ``POST /models/{name}/export`` inserts the ``models``
version in the same transaction as the ``model_export`` job row, with what the person said the model
is for and the uploaded file's digest; the job then sets the class names and the task
it read from the converted weights, or removes the version when the model was refused. Every
function takes a sync ``Session`` the caller already scoped and never commits; an async caller
reaches them through ``AsyncSession.run_sync``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select, update

from src.db.models.training import Model
from src.db.rowcount import rows_affected
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class ModelVersion:
    id: uuid.UUID
    name: str
    version: int


@dataclass(frozen=True)
class UploadedModel:
    name: str
    task: str
    labels: list[str]
    purpose: str | None


def add_model_version(
    session: Session,
    *,
    name: str,
    labels: Sequence[str],
    family: str,
    artifact_storage_key: str,
    created_by: str,
    purpose: str | None = None,
    source_sha256: str | None = None,
) -> ModelVersion:
    """A new deployment-wide ``uploaded`` version of ``name`` (the next number after the last)."""
    last = session.scalar(
        select(func.max(Model.version)).where(Model.project_id.is_(None), Model.name == name)
    )
    row = Model(
        project_id=None,
        name=name,
        version=(last or 0) + 1,
        origin='uploaded',
        family=family,
        task='detect',
        labels=list(labels),
        artifact_storage_key=make_key(*artifact_storage_key.split('/')),
        created_by=created_by,
        purpose=purpose,
        source_sha256=source_sha256,
    )
    session.add(row)
    session.flush()
    return ModelVersion(row.id, row.name, row.version)


def set_model_facts(
    session: Session, model_id: uuid.UUID, *, labels: Sequence[str], task: str
) -> None:
    """The class names and the task the export job read from the weights, on the version it builds."""
    session.execute(
        update(Model).where(Model.id == model_id).values(labels=list(labels), task=task)
    )


def delete_unbuilt_version(session: Session, model_id: uuid.UUID) -> bool:
    """Delete a version no weights were accepted for: one with no class names.

    The row an upload's start creates empty; a refused or failed upload leaves it behind. A row
    that has labels (a good model that a later re-export was refused for) is never deleted.
    """
    result = session.execute(
        delete(Model).where(Model.id == model_id, func.cardinality(Model.labels) == 0)
    )
    return bool(rows_affected(result))


def latest_model_version(session: Session, name: str) -> ModelVersion | None:
    row = session.execute(
        select(Model.id, Model.name, Model.version)
        .where(Model.project_id.is_(None), Model.name == name)
        .order_by(Model.version.desc())
        .limit(1)
    ).first()
    return None if row is None else ModelVersion(row.id, row.name, row.version)


def has_uploaded_version(session: Session, name: str) -> bool:
    """Whether ``name`` is a model an upload created (a deployment-wide ``uploaded`` version)."""
    return bool(
        session.scalar(
            select(
                select(Model.id)
                .where(Model.project_id.is_(None), Model.name == name, Model.origin == 'uploaded')
                .exists()
            )
        )
    )


def uploaded_models(session: Session, *, limit: int) -> list[UploadedModel]:
    """The newest version of each uploaded model, by name, at most ``limit``."""
    rows = session.execute(
        select(Model.name, Model.task, Model.labels, Model.purpose)
        .where(Model.project_id.is_(None), Model.origin == 'uploaded')
        .distinct(Model.name)
        .order_by(Model.name, Model.version.desc())
        .limit(limit)
    ).all()
    return [
        UploadedModel(name, task, list(labels), purpose) for name, task, labels, purpose in rows
    ]


def deployment_model_names(session: Session, *, limit: int) -> dict[str, str]:
    """The names of the deployment-wide models (``project_id`` NULL: ``uploaded`` and ``builtin``), each with
    its origin (``uploaded`` when any version is one), by name, at most ``limit`` names."""
    rows = session.execute(
        select(Model.name, Model.origin)
        .where(Model.project_id.is_(None))
        .distinct()
        .order_by(Model.name, Model.origin)
        .limit(limit)
    ).all()
    found: dict[str, str] = {}
    for name, origin in rows:
        if found.get(name) != 'uploaded':
            found[name] = origin
    return found
