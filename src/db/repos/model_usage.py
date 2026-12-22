"""Which models every project's configuration in force names, read in one statement for the model catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import and_, select

from src.db.models.config import ConfigActivation, ConfigDocument, ConfigRevision
from src.db.models.projects import Project


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


UserKind = Literal['ingest_profile', 'region_profile']


@dataclass(frozen=True)
class ModelUser:
    kind: UserKind
    project: str
    profile: str


def models_named(axis: str, body: Mapping[str, Any]) -> frozenset[str]:
    """The models a profile body of ``axis`` names."""
    if axis == 'ingest_profile':
        names = [spec.get('model') for spec in body.get('detectors') or ()]
    else:
        names = [body.get('detector_model'), body.get('text_line_reader_model')]
        if body.get('text_reader') != 'none':
            names.append(body.get('ocr_rec_model'))
    return frozenset(str(n) for n in names if n)


async def model_users(
    session: AsyncSession, *, limit_per_model: int
) -> dict[str, tuple[list[ModelUser], int]]:
    """``model -> (users, how many more)`` from the active ingest and region profiles of every project, users
    by project slug. Runs in a deployment transaction."""
    stmt = (
        select(ConfigActivation.axis, Project.slug, ConfigDocument.name, ConfigRevision.body)
        .join(Project, Project.id == ConfigActivation.project_id)
        .join(ConfigDocument, ConfigDocument.id == ConfigActivation.config_id)
        .join(
            ConfigRevision,
            and_(
                ConfigRevision.config_id == ConfigActivation.config_id,
                ConfigRevision.revision == ConfigActivation.revision,
            ),
        )
        .where(
            ConfigActivation.axis.in_(('ingest_profile', 'detection_profile')),
            Project.status != 'deleting',
        )
        .order_by(Project.slug, ConfigActivation.axis)
    )
    found: dict[str, tuple[list[ModelUser], int]] = {}
    for axis, slug, name, body in (await session.execute(stmt)).all():
        kind: UserKind = 'ingest_profile' if axis == 'ingest_profile' else 'region_profile'
        for model in sorted(models_named(axis, body)):
            users, more = found.get(model, ([], 0))
            if len(users) < limit_per_model:
                users.append(ModelUser(kind, slug, name))
            else:
                more += 1
            found[model] = (users, more)
    return found
