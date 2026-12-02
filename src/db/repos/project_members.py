"""Who may reach which project (``project_members``, chapter 13).

Every function takes the caller's session inside the caller's own transaction and never commits. A
member row is the only thing that gives a person a project: its role is ``owner`` (the one role of this
chapter, ``src.db.models.accounts.MEMBER_ROLES``), so a member is an owner. The binding of a transaction
checks the same rows once per transaction (``op_bind_scope``); the request path asks first, so a refusal
is early and answers 404 like a project that does not exist.

Statements (``tests/db/test_accounts_plans.py``): A3, one member by its primary key; A4, the projects of a
person by ``ix_project_members_user`` (the list and the set a cross-project act may reach); the owner of a
project by the primary key's leading column.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import bindparam, func, literal, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.accounts import ProjectMember, User
from src.db.models.projects import Project


if TYPE_CHECKING:
    import uuid

    from sqlalchemy import ColumnElement
    from sqlalchemy.ext.asyncio import AsyncSession


async def member_role(session: AsyncSession, project_id: uuid.UUID, user_key: int) -> str | None:
    """A3: the role of ``user_key`` in the project, or ``None`` when the person is not a member."""
    stmt = select(ProjectMember.role).where(
        ProjectMember.project_id == project_id, ProjectMember.user_key == user_key
    )
    return (await session.execute(stmt)).scalar_one_or_none()


def projects_of(user_key: int) -> ColumnElement[bool]:
    """A4: the clause "this project is one of ``user_key``'s", for a project list or count. A
    sub-select on ``ix_project_members_user``: the planner turns it into a semi join, so a list never
    reads the members of other people."""
    return Project.id.in_(
        select(ProjectMember.project_id).where(ProjectMember.user_key == user_key)
    )


async def add_owner(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Make the acting person the owner of a project made in this transaction. With no person acting
    (the system: the built-in library at first start, the default project) the install owner is the
    owner. Idempotent: a repeat adds nothing.

    A transaction with neither a person nor an install owner row has nobody to own the project: the
    insert violates ``NOT NULL`` and the create fails (closed, never an unowned project)."""
    owner = select(User.user_key).where(User.is_owner).scalar_subquery()
    stmt = (
        pg_insert(ProjectMember)
        .from_select(
            ['project_id', 'user_key', 'role'],
            select(
                bindparam('project_id', project_id, type_=ProjectMember.project_id.type),
                func.coalesce(func.op_scope_user(), owner),
                literal('owner', type_=ProjectMember.role.type),
            ),
        )
        .on_conflict_do_nothing()
    )
    await session.execute(stmt)


async def owner_key_of(session: AsyncSession, project_id: uuid.UUID) -> int | None:
    """The person who owns the project, or ``None`` when it has no member row (it was deleted)."""
    stmt = select(ProjectMember.user_key).where(
        ProjectMember.project_id == project_id, ProjectMember.role == 'owner'
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def owned_project_ids(session: AsyncSession, user_key: int) -> frozenset[uuid.UUID]:
    """A4: the ids of the projects the person owns, by ``ix_project_members_user``. The set a cross-project
    act of that person may reach: their own projects, never another person's."""
    stmt = select(ProjectMember.project_id).where(
        ProjectMember.user_key == user_key, ProjectMember.role == 'owner'
    )
    return frozenset((await session.execute(stmt)).scalars())
