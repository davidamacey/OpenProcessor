"""Who may reach a project: the request path's membership check (chapter 13, INTERFACE section 7 and 9).

The project registry is an in-process snapshot of every project and stays deployment-wide: it is never
an authority on who may see one. Membership is read from ``project_members`` on each request (statement
A3, the primary key), never cached, so a change of owner reaches every API worker at once.

A request acts as a person (``current_actor``) or, for a service key, a script or a test, as the system.
The database refuses a person's binding to a project they are not a member of (``op_bind_scope``); this
module is the answer that comes first and the same for a non-member as for a project that does not exist
(404 ``project_not_found``): it never says a project exists to a person who may not reach it. A bind with
no actor at all is not checked here: the database refuses every transaction of it (``actor_not_set``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import project_members as repo
from src.db.session import async_session_factory, current_actor, deployment_tx


if TYPE_CHECKING:
    import uuid

    from src.config.projects import ProjectRecord


def acting_person() -> int | None:
    """The key of the person the request acts as; ``None`` for the system or no actor."""
    actor = current_actor()
    return actor.user_key if actor is not None and actor.kind == 'user' else None


async def member_role(project_id: uuid.UUID, user_key: int) -> str | None:
    """A3: the person's role in the project (``owner``), or ``None``. One short transaction."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'membership of a project'),
    ):
        return await repo.member_role(session, project_id, user_key)


async def may_reach(record: ProjectRecord, *, key_project: uuid.UUID | None = None) -> bool:
    """Whether the acting person may reach ``record``.

    ``key_project`` is the one library a key is limited to (``Principal.project_id``): any other project
    is out of reach. A person who is not a member is out of reach, an admin included (an admin is not a
    member of other people's projects). The system, which acts for no person, reaches every project: its
    route class and scopes are the permission."""
    if key_project is not None and record.id != key_project:
        return False
    person = acting_person()
    if person is None:
        return True
    if record.id is None:
        return False
    return await member_role(record.id, person) is not None


async def owns(record: ProjectRecord, *, key_project: uuid.UUID | None = None) -> bool:
    """Whether the acting person owns ``record``: the check of a route that changes or deletes it.
    Every member is an owner in this chapter, so it differs from :func:`may_reach` only when a later
    chapter adds a role."""
    if key_project is not None and record.id != key_project:
        return False
    person = acting_person()
    if person is None:
        return True
    if record.id is None:
        return False
    return await member_role(record.id, person) == 'owner'


async def owned_by_actor() -> frozenset[uuid.UUID] | None:
    """The ids of the projects the acting person owns: the set a cross-project act (a model share, the copies
    an erasure walks, the grants a calendar revoke looks at) may reach. ``None`` when the system acts, which
    acts for no person and has no set to stay inside: the job or script names its own projects."""
    person = acting_person()
    if person is None:
        return None
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'projects of the acting person'),
    ):
        return await repo.owned_project_ids(session, person)
