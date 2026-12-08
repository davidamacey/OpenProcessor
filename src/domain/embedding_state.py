"""The states an item's embedding can be in: the vector is stored, or the reason it is not.

An item with no vector in a space has the reason (``not_selected``, ``deferred``, ``failed``) on
its vector row; a stored vector is ``embedded``.
"""

from __future__ import annotations

from typing import Final, Literal


EMBEDDED = 'embedded'
# Ingest policy mode ``selected``: this detection was left out of the embedding.
NOT_SELECTED = 'not_selected'
# No vector yet by design: ingest policy mode ``lazy`` stores no vector at ingest, and a
# vector dropped because the target project could not use it is stored this way too.
DEFERRED: Final = 'deferred'
# The encoder raised for this item at ingest.
FAILED = 'failed'

EmbeddingState = Literal['embedded', 'not_selected', 'deferred', 'failed']


__all__ = [
    'DEFERRED',
    'EMBEDDED',
    'FAILED',
    'NOT_SELECTED',
    'EmbeddingState',
]
