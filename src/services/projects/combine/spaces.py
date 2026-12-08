"""Which vectors a combine can carry: only those of a space the target also has.

A vector belongs to a space (``space_key`` = model and version). Two projects hold comparable
vectors only when both have a space with the same key, so a source's vector is copied exactly
when the target has a live primary space of that key for the same kind of vector (item, frame,
box). The rest are left for the person's ``backfill`` re-index (the subject has no vector row).
Every space is read from the project's own rows (``embedding_spaces``) in its own transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.embedding_spaces import list_spaces
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Target
from src.services.projects.combine.vector_copy import vector_plan


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord
    from src.db.repos.embedding_spaces import SpaceRow


async def live_spaces(record: ProjectRecord) -> list[SpaceRow]:
    """The project's live spaces, read in its own transaction."""
    if record.id is None:
        msg = f"project '{record.slug}' has no database identity"
        raise EmbeddingSpaceError('embedding_space_not_found', msg, status=409)
    async with async_session_factory()() as session, project_tx(session, record.id):
        return await list_spaces(session, record.id, live_only=True)


def primary_spaces(spaces: list[SpaceRow]) -> dict[Target, SpaceRow]:
    """The primary space of each kind of vector."""
    return {s.target: s for s in spaces if s.role is Role.PRIMARY}


async def primary_space(record: ProjectRecord, target: Target) -> SpaceRow | None:
    """The project's primary space for ``target``; ``None`` when it has none."""
    return primary_spaces(await live_spaces(record)).get(target)


async def plan_space_copy(
    source: ProjectRecord, target: ProjectRecord
) -> dict[Target, SpaceRow | None]:
    """For each kind of vector, the target's live space the source's vectors go to, or ``None``
    (not copied). A source without a primary space of a kind fails the run closed."""
    held = primary_spaces(await live_spaces(source))
    for kind in (Target.ITEM, Target.FRAME, Target.BOX):
        if kind not in held:
            msg = f"project '{source.slug}' has no primary {kind.value} embedding space"
            raise EmbeddingSpaceError('embedding_space_not_found', msg, status=409)
    return vector_plan(
        {kind: space.space_key for kind, space in held.items()}, await live_spaces(target)
    )


__all__ = ['live_spaces', 'plan_space_copy', 'primary_space', 'primary_spaces']
