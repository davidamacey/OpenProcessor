"""When a render is stale: it holds a photo the rules no longer allow, or fewer photos than it was made of.

A created output obeys the rules as they are when it is served, not only when it was made
(``INTERFACE.md`` section 7). A render's member rows are its photos; an erased photo cascades its row
away, so a render with fewer rows than ``renders.n_photos`` lost a photo, and a member that
its memory may no longer hold (the one eligibility of the memories engine, read as the memory's members: a
rule was added, the photo became a utility photo, was trashed, hidden or archived) makes it stale too. The file route answers ``410 render_stale`` by this rule and the sweep
(``sweep.py``) records it and deletes the file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_memory_reads, renders


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.eligibility import Eligibility


def is_stale(n_photos: int, members: Sequence[int], eligible: Collection[int]) -> bool:
    """Whether a render of ``n_photos`` photos whose member rows are ``members`` is stale."""
    return len(members) < n_photos or any(key not in eligible for key in members)


async def stale_render_keys(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    found: Sequence[renders.RenderFile],
) -> set[int]:
    """The keys among ``found`` whose render is stale: two reads for the whole page, never one per render.
    ``e`` is the memories engine's eligibility, read by the caller outside a transaction."""
    keys = [r.render_key for r in found]
    members = await renders.member_keys(session, keys)
    eligible = await library_memory_reads.eligible_render_members(
        session, project, keys, e.member_where, e.params
    )
    return {
        r.render_key
        for r in found
        if is_stale(r.n_photos, members.get(r.render_key, []), eligible.get(r.render_key, set()))
    }
