"""The queues page's closed lists: the kinds a hold never stops.

A hold is a row of ``queue_controls`` (deployment-wide); the worker's claim and the reaper read it. A kind
that runs the erasure runner is never held: a person's erase request runs while its queue is paused.
"""

from __future__ import annotations

from typing import Final


EXEMPT_KINDS: Final[frozenset[str]] = frozenset(
    {'library_erasure', 'library_trash_empty', 'library_trash_expire'}
)
"""The kinds registered with the erasure runner (``src/tasks/library_erasure.py``, ``library_organise.py``)."""
