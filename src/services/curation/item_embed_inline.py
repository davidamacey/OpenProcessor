"""What a drawn or moved item serves for its embedding: not embedded yet.

A drawn box or a box edit is a claim; the item's vector is computed from its current box and
stored against the geometry revision it was computed from (15a section 6.1), so a vector of an
older box is never read. The vector itself is made by the embed job ("Embed missing items"), not
inside the request: the write has stood by the time the answer is built, and an item without a
current vector is served ``deferred`` with the message below.

Lane S2a-i's card has the request embed the item through the vector repository of lane S1a-ii
(``src/db/repos/vectors.py``), which is not in this tree yet; that call goes where
:func:`pending_embedding` is called when it is.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.embedding_state import DEFERRED, EmbeddingState


PENDING_MESSAGE = 'Saved. The item is not embedded yet; run "Embed missing items" to finish it.'


@dataclass(frozen=True)
class EmbedOutcome:
    state: EmbeddingState
    message: str | None


def pending_embedding() -> EmbedOutcome:
    """The embedding outcome of an item whose box was just written."""
    return EmbedOutcome(DEFERRED, PENDING_MESSAGE)
