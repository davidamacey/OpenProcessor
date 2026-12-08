"""A memory read by its id, as the library's rules stand now: ``None`` for an unknown memory, another library's, and a
memory about a person a ``block`` or ``hide`` rule keeps out or about a group with one (``knowledge_graph_plan.md``
section 11, rule 3). The one function every route that names a memory by its id reads it through, so a memory the
lists leave out cannot be fetched, rendered, played or edited by its id. A rule that cannot be read raises: nothing is
served.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_memory_views as views
from src.db.session import project_tx
from src.services.library.graph.exclusion import excluded_persons


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def served_row(
    session: AsyncSession, project: uuid.UUID, memory_id: uuid.UUID
) -> views.MemoryRow | None:
    """The memory with this wire id that the library may serve; ``session`` is not inside ``project_tx``."""
    excluded = await excluded_persons(session, project)
    async with project_tx(session, project):
        return await views.memory_row(session, project, memory_id, excluded)
