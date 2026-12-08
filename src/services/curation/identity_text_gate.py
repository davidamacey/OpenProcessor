"""The write gate of text on an object: nothing is stored while the library's mode is ``off``.

Every reading the record stores passes :func:`apply <src.services.record.apply.apply>`: a worker's
``box_texts`` rows (as results) and a person's typed text (the claims ``box_text_set`` and
``box_created``). :func:`admit` is called there once per batch. It reads the project's mode and
marking only when the batch holds a reading, and for a project whose effective mode is ``off`` and
whose regions are text on an object (a library always, a workspace whose active profile marks them:
:func:`~src.services.curation.identity_text_mode.region_text_marked`):

* the ``box_texts`` rows are dropped before they reach the repository;
* a ``box_text_set`` claim is refused (``identity_text_off``): a typed reading is final and would be
  kept for ever;
* a ``box_created`` claim keeps its box and loses its ``text``.

The vote writes its rows by its own path (:mod:`src.services.curation.region_text_vote`), which
checks the same mode.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from src.domain.claim_kinds import ClaimKind
from src.services.curation.identity_text_mode import (
    IdentityTextOffError,
    project_mode,
    region_text_marked,
    text_admitted,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.results import ResultWrite
    from src.domain.claims import ClaimDraft

BOX_TEXTS = 'box_texts'


def _carries_reading(claim: ClaimDraft) -> bool:
    if claim.kind is ClaimKind.BOX_TEXT_SET:
        return True
    return claim.kind is ClaimKind.BOX_CREATED and getattr(claim.payload, 'text', None) is not None


def holds_reading(results: Sequence[ResultWrite], claims: Sequence[ClaimDraft]) -> bool:
    """Whether the batch has anything the gate may have to hold back."""
    return any(r.table == BOX_TEXTS and r.rows for r in results) or any(
        _carries_reading(c) for c in claims
    )


#: Claims that can change what a photo's boxes read as text or which copy-text lines lie on them (the search copy
#: leaves those out): a box drawn, moved, rejected or deleted, or typed.
SEARCH_CLAIMS = frozenset(
    {
        ClaimKind.BOX_CREATED,
        ClaimKind.BOX_MOVED,
        ClaimKind.BOX_STATE_SET,
        ClaimKind.BOX_TEXT_SET,
        ClaimKind.BOX_DELETED,
    }
)
SEARCH_RESULTS = frozenset({BOX_TEXTS, 'region_boxes'})


def changes_box_text(results: Sequence[ResultWrite], claims: Sequence[ClaimDraft]) -> bool:
    """Whether the batch can change the text read on a photo's boxes, so the photo's word-search copy
    (:mod:`src.db.repos.search_copy`) is rebuilt after the fold. Asked of the batch the gate let through."""
    return any(r.table in SEARCH_RESULTS and r.rows for r in results) or any(
        c.kind in SEARCH_CLAIMS for c in claims
    )


def _strip(claim: ClaimDraft) -> ClaimDraft:
    if claim.kind is ClaimKind.BOX_TEXT_SET:
        raise IdentityTextOffError
    if claim.kind is ClaimKind.BOX_CREATED and getattr(claim.payload, 'text', None) is not None:
        return dataclasses.replace(claim, payload=claim.payload.model_copy(update={'text': None}))
    return claim


async def texts_admitted(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project may store readings of text on an object now: its mode is not ``off``,
    or its regions are not such text (:func:`region_text_marked`)."""
    mode = await project_mode(session, project)
    return text_admitted(mode, marked=await region_text_marked(session, project))


async def admit(
    session: AsyncSession,
    project: uuid.UUID,
    results: Sequence[ResultWrite],
    claims: Sequence[ClaimDraft],
) -> tuple[Sequence[ResultWrite], Sequence[ClaimDraft]]:
    """The results and claims of the batch that may be stored. A batch with no reading is returned
    as it is, without reading the mode.

    Raises:
        IdentityTextOffError: the batch types a reading (``box_text_set``) and the mode is ``off``.
    """
    if not holds_reading(results, claims):
        return results, claims
    if await texts_admitted(session, project):
        return results, claims
    kept_results = [r for r in results if r.table != BOX_TEXTS]
    return kept_results, [_strip(c) for c in claims]
