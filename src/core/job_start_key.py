"""The ``Idempotency-Key`` header of a route that starts a job (decision D-58).

``IdempotencyKeyHeader`` is the plain header for a route whose service builds its own keys (the
re-embed appends a suffix per build). ``JobStartKey`` also binds the key for the request, so the
first ``start_job`` it makes uses it (``src/services/jobs/request_key.py``). A repeat with the same
key answers the first job; the same key with other parameters is a 422. A route that starts a job
declares one of the two: ``tests/jobs/test_job_start_routes_idempotent.py`` walks the app and fails
for one that does not.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header

from src.services.jobs import request_key


# 190, not 200: the three embedding builds take the key with `:frame`, `:item` or `:box` appended.
IdempotencyKeyHeader = Annotated[
    str | None,
    Header(
        alias='Idempotency-Key',
        min_length=8,
        max_length=190,
        description='8-190 characters; a repeat answers the first job.',
    ),
]


# async: a sync dependency runs in a worker thread and would bind the key in a copied context.
async def _bind(key: IdempotencyKeyHeader = None) -> str | None:
    request_key.bind(key)
    return key


JobStartKey = Annotated[str | None, Depends(_bind)]
