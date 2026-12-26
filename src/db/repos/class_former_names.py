"""The names a class had before a rename, kept so the labels that name it follow it.

A label refers to its class by name (and an id hint); these rows let the old name still mean the
class. Every function runs inside the caller's ``project_tx`` (``copy`` inside its
``deployment_tx``) and never commits; a writer holds the registry lock."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import delete, func, literal, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.classes import ProjectClassFormerName


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class FormerName(NamedTuple):
    name_key: str
    name: str


async def record_rename(
    session: AsyncSession,
    project_id: uuid.UUID,
    class_id: int,
    *,
    old_name: str,
    old_slug: str,
    new_slug: str,
) -> None:
    """``old_name`` is now a former name of the class and ``new_slug`` no longer is: the current
    name of a class is never also a former one of it."""
    n = ProjectClassFormerName
    await session.execute(
        delete(n).where(n.project_id == project_id, n.class_id == class_id, n.name_key == new_slug)
    )
    await session.execute(
        pg_insert(n)
        .values(
            project_id=project_id,
            class_id=class_id,
            name_key=old_slug,
            name=old_name,
            source='rename',
        )
        .on_conflict_do_nothing()
    )


async def former_names(session: AsyncSession, project_id: uuid.UUID) -> dict[int, list[FormerName]]:
    """The former names of every renamed class of the project, each class's oldest first."""
    n = ProjectClassFormerName
    rows = await session.execute(
        select(n.class_id, n.name_key, n.name)
        .where(n.project_id == project_id)
        .order_by(n.class_id, n.renamed_at, n.name_key)
    )
    found: dict[int, list[FormerName]] = {}
    for row in rows:
        found.setdefault(row.class_id, []).append(FormerName(row.name_key, row.name))
    return found


async def unrebuilt_repairs(session: AsyncSession, project_id: uuid.UUID) -> list[tuple[int, str]]:
    """``(class_id, name_key)`` of each name the upgrade's repair recorded that no rebuild of the
    project has read yet."""
    n = ProjectClassFormerName
    rows = await session.execute(
        select(n.class_id, n.name_key)
        .where(n.project_id == project_id, n.source == 'repair', n.rebuilt_at.is_(None))
        .order_by(n.class_id, n.name_key)
    )
    return [(row.class_id, row.name_key) for row in rows]


async def mark_rebuilt(
    session: AsyncSession, project_id: uuid.UUID, names: Sequence[tuple[int, str]]
) -> None:
    """A finished rebuild of the project read these repaired names."""
    if not names:
        return
    n = ProjectClassFormerName
    await session.execute(
        update(n)
        .where(
            n.project_id == project_id,
            n.source == 'repair',
            n.rebuilt_at.is_(None),
            tuple_(n.class_id, n.name_key).in_([tuple(pair) for pair in names]),
        )
        .values(rebuilt_at=func.now())
    )


async def delete_for_project(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Forget every former name of the project (before its classes are replaced)."""
    n = ProjectClassFormerName
    await session.execute(delete(n).where(n.project_id == project_id))


async def copy(session: AsyncSession, source_project: uuid.UUID, target_project: uuid.UUID) -> None:
    """Give the target's classes (copied from the source, same ids) the source's former names."""
    n = ProjectClassFormerName
    columns = (n.class_id, n.name_key, n.name, n.source, n.renamed_at, n.rebuilt_at)
    await session.execute(
        pg_insert(n).from_select(
            ['project_id', *(c.key for c in columns)],
            select(literal(target_project, n.project_id.type), *columns).where(
                n.project_id == source_project
            ),
        )
    )
