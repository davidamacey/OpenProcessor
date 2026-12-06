"""Sink S5 of text on an object: whole-photo OCR lines that sit on a marked box.

Ingest stores a photo's whole-photo lines before the region stage makes any box, so the lines cannot be
held back when they are written. While the project's mode is ``off`` and its regions are identity text
(a library always, a workspace whose active profile marks them:
:func:`~src.services.curation.identity_text_mode.region_text_marked`), the end of the region write
calls :func:`scrub_marked_lines`: the lines that lie
at least half inside a box of the written items are deleted and the photo's search document is rebuilt
from what is left. The purge calls :func:`remove_lines_on_boxes`, the same without the mode check, for the items of each chunk.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.identity_text_purge import drop_overlapping_lines
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.domain.claim_kinds import ClaimKind
from src.services.curation.identity_text_gate import texts_admitted


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.results import ResultWrite
    from src.domain.claims import ClaimDraft

BOX_KINDS = frozenset({ClaimKind.BOX_CREATED, ClaimKind.BOX_MOVED})
BOX_RESULTS = 'region_boxes'


def holds_boxes(results: Sequence[ResultWrite], claims: Sequence[ClaimDraft]) -> bool:
    """Whether the batch writes or moves a box: a region stage result or a person's box claim."""
    return any(r.table == BOX_RESULTS and r.rows for r in results) or any(
        c.kind in BOX_KINDS for c in claims
    )


async def remove_lines_on_boxes(
    session: AsyncSession, project: uuid.UUID, item_keys: Iterable[int]
) -> int:
    """Remove the whole-photo lines on a box of ``item_keys`` and rebuild the search documents of the
    photos that lost one, whatever the mode; the number of lines removed. Idempotent."""
    lines = await drop_overlapping_lines(session, project, item_keys)
    if lines:
        await refresh_search_copy(session, set(lines))
    return len(lines)


async def scrub_marked_lines(
    session: AsyncSession, project: uuid.UUID, item_keys: Iterable[int]
) -> int:
    """:func:`remove_lines_on_boxes` when the project's mode is ``off`` and its regions are marked
    (:func:`~src.services.curation.identity_text_gate.texts_admitted`), else nothing; the number of
    lines removed."""
    keys = sorted(set(item_keys))
    if not keys or await texts_admitted(session, project):
        return 0
    return await remove_lines_on_boxes(session, project, keys)
