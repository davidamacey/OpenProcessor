"""When a print document, and so every output made from it, is stale.

A created output obeys the rules as they are when it is served, not only when it was made
(``INTERFACE.md`` fact 12). A document's member rows are its photos: an erased photo cascades its row away,
so a document with fewer rows than ``n_photos`` lost a photo; a member that is no longer eligible under
``Eligibility.where_added`` (trashed, hidden, archived, an exclusion rule, an excluded person) makes it stale
too. That is the shorter rule of a photo a person chose: a blurry photo or a screenshot the person put in a
book is printed, never dropped. The file route answers ``410 print_output_stale`` by this rule and the sweep
(``sweep.py``) deletes the files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_memory_reads, print_documents
from src.services.library.prints import render_document
from src.services.library.render.stale import is_stale


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.eligibility import Eligibility


@dataclass(frozen=True)
class Held:
    """A document and the number of photos it was made of."""

    print_key: int
    n_photos: int


async def stale_print_keys(
    session: AsyncSession, project: uuid.UUID, e: Eligibility, documents: Sequence[Held]
) -> set[int]:
    """The ``print_key`` of each document among ``documents`` that is stale: two reads for the whole page,
    never one per document. ``e`` is the memories engine's eligibility, read by the caller outside a
    transaction; ``session`` is inside the project's."""
    members = await print_documents.members_of(session, project, [d.print_key for d in documents])
    eligible = await library_memory_reads.eligible_among(
        session,
        project,
        sorted({key for held in members.values() for key in held}),
        e.where_added,
        e.params,
    )
    return {
        d.print_key
        for d in documents
        if is_stale(d.n_photos, list(members.get(d.print_key, ())), eligible)
    }


async def stale_pages(
    session: AsyncSession, project: uuid.UUID, e: Eligibility, layout: Mapping[str, Any]
) -> list[int]:
    """The pages (1-based, in order) that show a photo that can no longer be printed: erased, or not
    eligible under ``where_added`` now. One read for the whole document."""
    needs = render_document.slot_needs(layout)
    eligible = await library_memory_reads.eligible_among(
        session, project, sorted({n.photo_key for n in needs}), e.where_added, e.params
    )
    return sorted({n.page for n in needs if n.photo_key not in eligible})
