"""What is left of the optimistic-concurrency helpers: the page size of the bulk loop and the
error a human-write endpoint answers with HTTP 409.

The read-merge-conditional-write helpers of the curation search path are gone with it; the bulk
loop the person index still uses is :func:`src.clients.occ_bulk.occ_bulk_rounds`.
"""

from __future__ import annotations

from src.config.env import env_int


# Page size of the bulk loop: ids are chunked into pages of this size, one `_mget` plus one
# `_bulk` round trip each. Tunable with OCC_BULK_PAGE_SIZE.
OCC_BULK_PAGE_SIZE = env_int('OCC_BULK_PAGE_SIZE', 500)


class OCCFinalConflictError(Exception):
    """Raised when OCC retries are exhausted on a human-write endpoint.

    The FastAPI handler should catch this and return HTTP 409 with a
    body the labeler can use to surface "another writer edited this
    crop; refresh and retry."
    """

    def __init__(self, doc_id: str, retries: int, last_error: Exception | None = None):
        self.doc_id = doc_id
        self.retries = retries
        self.last_error = last_error
        super().__init__(
            f'OCC conflict on {doc_id} after {retries} retries; last error: {last_error}'
        )


__all__ = ['OCC_BULK_PAGE_SIZE', 'OCCFinalConflictError']
