"""The names of ``src.domain.job_states`` that the revisions of this package read, as v0.7.0 shipped them, frozen.

A released revision never reads a value from live application code (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"); a later release
may widen a list. The revisions use this module as they used the live one (``job_states.NAME``).
"""

from __future__ import annotations

from typing import Final


TRANSITIONS: Final = (
    ('cancelling', 'cancelled'),
    ('cancelling', 'interrupted'),
    ('interrupted', 'cancelled'),
    ('interrupted', 'failed'),
    ('interrupted', 'queued'),
    ('paused', 'cancelled'),
    ('paused', 'queued'),
    ('queued', 'cancelled'),
    ('queued', 'failed'),
    ('queued', 'paused'),
    ('queued', 'running'),
    ('running', 'cancelling'),
    ('running', 'completed'),
    ('running', 'completed_with_errors'),
    ('running', 'failed'),
    ('running', 'interrupted'),
    ('running', 'paused'),
    ('running', 'queued'),
)
