"""What each person owns, for the administrator's list: libraries, the bytes they uploaded and the folders
they may ingest from (chapter 13 statements A4, A16, A17).

The quota check reads one person's row by its primary key (:func:`limit_of`) and takes an advisory lock
(:func:`lock_quota`).

Page-wise: one statement each for a whole page of people, never one per person. They read the owner
members on ``ix_project_members_user``, the counter slots of ``project_data_sizes`` on its primary key and
``user_source_roots`` on its primary key. Photo counts come from the kept project summaries
(:func:`src.db.repos.project_counts.project_totals`), never from a scan of ``photos``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import func, select, text

from src.config.advisory_locks import ACCOUNT_QUOTA
from src.db.models.accounts import ProjectMember, User, UserSourceRoot
from src.db.models.projects import Project
from src.db.size_counters import UPLOADED_ORIGINALS


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


class ProjectRef(NamedTuple):
    """A library or workspace a person owns: its public id, its slug and its status."""

    id: uuid.UUID
    slug: str
    status: str


async def owned_project_refs(session: AsyncSession, user_key: int) -> list[ProjectRef]:
    """Every project the person owns with its slug and status, whatever the status (A4, ``ix_project_members_user``,
    then ``projects`` by primary key). A deleted project's tombstone row is still a row."""
    result = await session.execute(
        select(Project.id, Project.slug, Project.status)
        .join(ProjectMember, ProjectMember.project_id == Project.id)
        .where(ProjectMember.user_key == user_key, ProjectMember.role == 'owner')
        .order_by(Project.slug)
    )
    return [ProjectRef(*row) for row in result.all()]


async def owned_projects(session: AsyncSession, user_keys: list[int]) -> dict[int, list[uuid.UUID]]:
    """The libraries and workspaces each person owns (A4)."""
    result = await session.execute(
        select(ProjectMember.user_key, ProjectMember.project_id).where(
            ProjectMember.user_key.in_(user_keys), ProjectMember.role == 'owner'
        )
    )
    owned: dict[int, list[uuid.UUID]] = {}
    for user_key, project_id in result.all():
        owned.setdefault(int(user_key), []).append(project_id)
    return owned


async def waiting_library_names(
    session: AsyncSession, user_keys: list[int]
) -> dict[int, list[str]]:
    """The display names of the libraries each person owns that are not being deleted or gone (A4 again:
    ``ix_project_members_user``, then ``projects`` by primary key). A person whose grace ended and who still
    has one is waiting on it."""
    result = await session.execute(
        select(ProjectMember.user_key, Project.display_name)
        .join(Project, Project.id == ProjectMember.project_id)
        .where(
            ProjectMember.user_key.in_(user_keys),
            ProjectMember.role == 'owner',
            Project.status.notin_(('deleting', 'deleted')),
        )
        .order_by(Project.display_name)
    )
    names: dict[int, list[str]] = {}
    for user_key, display_name in result.all():
        names.setdefault(int(user_key), []).append(display_name)
    return names


async def uploaded_bytes(
    session: AsyncSession, project_ids: list[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """The bytes of the stored originals of each project (A16): the sum of the counter's slots."""
    from src.db.models.summaries import ProjectDataSize

    result = await session.execute(
        select(ProjectDataSize.project_id, func.sum(ProjectDataSize.bytes))
        .where(
            ProjectDataSize.project_id.in_(project_ids),
            ProjectDataSize.kind == UPLOADED_ORIGINALS,
        )
        .group_by(ProjectDataSize.project_id)
    )
    return {project_id: int(total) for project_id, total in result.all()}


LOCK_QUOTA = text(
    f'SELECT pg_advisory_xact_lock({ACCOUNT_QUOTA}, hashtext(CAST(:user AS text)))'  # nosec B608  an int constant
)


class Limit(NamedTuple):
    """The quota of a person; ``quota_bytes`` ``None`` is no limit."""

    quota_bytes: int | None


async def limit_of(session: AsyncSession, user_key: int) -> Limit | None:
    """The quota of a person by the primary key of ``users``; ``None`` when there is no such person."""
    row = (
        await session.execute(select(User.quota_bytes).where(User.user_key == user_key))
    ).one_or_none()
    return None if row is None else Limit(row[0])


async def lock_quota(session: AsyncSession, user_key: int) -> None:
    """Take the transaction-long advisory lock of one person's quota (``ACCOUNT_QUOTA``): whoever checks that
    person's quota in a transaction that stores their originals waits for the transaction before it. Needs no
    table, so it works for every actor, a service key's too."""
    await session.execute(LOCK_QUOTA, {'user': str(user_key)})


async def source_roots_of(session: AsyncSession, user_keys: list[int]) -> dict[int, list[str]]:
    """The source folders each person may ingest from (A17)."""
    result = await session.execute(
        select(UserSourceRoot.user_key, UserSourceRoot.root_name)
        .where(UserSourceRoot.user_key.in_(user_keys))
        .order_by(UserSourceRoot.root_name)
    )
    roots: dict[int, list[str]] = {}
    for user_key, root_name in result.all():
        roots.setdefault(int(user_key), []).append(root_name)
    return roots
