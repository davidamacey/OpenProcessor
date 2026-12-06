"""The ``Idempotency-Key`` of the request that is starting a job.

A route that declares ``JobStartKey`` (``src/core/job_start_key.py``) binds the header here; the
first ``start_job`` of that request that was given no key of its own takes it, so a repeat of the
request answers the first job (decision D-58) without every service threading the key through.
Only the first start takes it: two jobs of one kind cannot share a key.
"""

from __future__ import annotations

from contextvars import ContextVar


# A one-slot list, so a task spawned inside the request (it copies the context) cannot take the
# key a second time.
_slot: ContextVar[list[str | None] | None] = ContextVar('job_start_request_key', default=None)


def bind(key: str | None) -> None:
    _slot.set([key])


def take() -> str | None:
    """The bound key, once; ``None`` when none was bound or it was already taken."""
    slot = _slot.get()
    if not slot:
        return None
    key, slot[0] = slot[0], None
    return key
