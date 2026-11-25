"""The write gate of text on an object: nothing is stored while the library's mode is ``off``.

Every reading the record stores passes :func:`apply <src.services.record.apply.apply>`: a worker's
``box_texts`` rows (as results) and a person's typed text (the claims ``box_text_set`` and
``box_created``). :func:`admit` is called there once per batch. It reads the project's mode and its
active region profile only when the batch holds a reading, and for a library whose effective mode is
``off`` and whose profile marks its regions as text on an object (the case of
:func:`~src.services.curation.identity_text_mode.text_admitted`):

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
    marks_identity_text,
    project_mode,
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


def _strip(claim: ClaimDraft) -> ClaimDraft:
    if claim.kind is ClaimKind.BOX_TEXT_SET:
        raise IdentityTextOffError
    if claim.kind is ClaimKind.BOX_CREATED and getattr(claim.payload, 'text', None) is not None:
        return dataclasses.replace(claim, payload=claim.payload.model_copy(update={'text': None}))
    return claim


async def texts_admitted(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project may store readings of text on an object now: its mode is not ``off``,
    or its active profile does not mark its regions as such text."""
    # record.context imports apply, which imports this module
    from src.services.record.context import active_region_profile

    mode = await project_mode(session, project)
    marked = marks_identity_text(await active_region_profile(session, project))
    return text_admitted(mode, marked=marked)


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
