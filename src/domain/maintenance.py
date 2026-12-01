"""Maintenance mode: the one file every process reads, and the rules for what it refuses.

While a restore runs the install asks everyone to wait. The truth is one JSON file on the state
volume (``maintenance/state.json``), written only by ``src/services/backup/maintenance_writer.py`` and
read by the Rust front, the Python API, every worker and every beat tick. A file survives the
restart of any service, Valkey or PostgreSQL, the pattern of Laravel's file-based maintenance mode
(https://laravel.com/docs/13.x/configuration#maintenance-mode: a 503 with ``Retry-After``, no queued
job handled while down). Chapter 11 ``INTERFACE.md`` section 5 is the spec.

This module is pure: the file model, the journal the restore keeps in it, the allow lists of both
levels and the words a person reads. The Rust front reads the same
allow lists and words from ``contracts/json/maintenance_file.json`` (rendered by
``scripts/codegen/maintenance_contract.py``), so the two cannot differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.curation.backup import MaintenanceState


STATE_SUBPATH: Final = 'maintenance/state.json'
"""Where the file sits below the state folder (``OP_STATE_DIR``, ``/var/lib/openprocessor``); the Rust
front mounts that folder read-only at ``/run/op-maintenance`` and reads ``state.json`` there."""

REREAD_S: Final = 1.0
"""A process looks at the file at most this often; a changed file is seen within this and a little more."""

RETRY_AFTER_S: Final = 5
"""The ``Retry-After`` of the 503 a refused request gets."""

ERROR_CODE: Final = 'maintenance'
"""The ``error`` of the 503 body: the frontend branches on it."""

REASON_RESTORE: Final = 'restore'
REASON_UNREADABLE: Final = 'maintenance_unreadable'
"""The reason of the ``offline`` state a process invents when it cannot read the file (fail closed)."""

READ_METHODS: Final = ('GET', 'HEAD', 'OPTIONS')
"""What ``read_only`` serves; every other method answers 503."""

# The steps of the swap (INTERFACE section 6, "Restore") from which the executor only goes forward.
FORWARD_ONLY_STEPS: Final = (4, 5, 6)
STEPS_TOTAL: Final = 11


@dataclass(frozen=True)
class Allowed:
    """One thing ``offline`` still answers: a path (or a path and everything below it) and its methods."""

    path: str
    methods: tuple[str, ...] = ('GET', 'HEAD')
    below: bool = False


OFFLINE_ALLOWED: Final[tuple[Allowed, ...]] = (
    Allowed('/'),  # the compose health check asks the Python API's root through the front
    Allowed('/live'),
    Allowed('/ready'),
    Allowed('/health'),
    Allowed('/metrics', below=True),
    Allowed('/curation/maintenance', methods=('GET',)),
)


class RestoreJournal(BaseModel):
    """What the restore executor needs to carry on after a restart (``run_id`` to ``updated_at``).

    The restore lane (L-RS) fills it; this lane only stores and returns it. ``step`` is the number of
    the executor step the journal stands at (1 to ``STEPS_TOTAL``, 0 before the first).
    """

    model_config = ConfigDict(extra='forbid')

    run_id: str
    target_id: str
    stamp: str
    step: int = Field(ge=0, le=STEPS_TOTAL)
    restore_db: str
    before_db: str
    updated_at: str


class MaintenanceFile(BaseModel):
    """The whole content of ``maintenance/state.json``."""

    model_config = ConfigDict(extra='forbid')

    state: MaintenanceState = Field(default_factory=MaintenanceState)
    journal: RestoreJournal | None = None


def mid_swap(journal: RestoreJournal | None) -> bool:
    """True while the executor is between the renames and the post-restore transaction: going back is
    not possible, so leaving maintenance by hand is refused."""
    return journal is not None and journal.step in FORWARD_ONLY_STEPS


def words(level: str, reason: str | None) -> tuple[str, str]:
    """The served ``(label, message)`` for a mode: written here once, so no process holds its own words."""
    key = (reason, level)
    if key not in _WORDS:
        raise ValueError(f'no words for maintenance reason {reason!r} at level {level!r}')
    return _WORDS[key]


_WORDS: Final[dict[tuple[str | None, str], tuple[str, str]]] = {
    (REASON_RESTORE, 'read_only'): (
        'Restoring your library',
        'Photos can be looked at but nothing can be changed until the restore is done.',
    ),
    (REASON_RESTORE, 'offline'): (
        'Switching to the restored library',
        (
            'The library is being switched to the restored copy and cannot be used for a few minutes. '
            'This page comes back by itself.'
        ),
    ),
    (REASON_UNREADABLE, 'offline'): (
        'Waiting for the server',
        (
            'The server cannot read its maintenance state, so it is refusing requests until it can. '
            'Nothing has been lost.'
        ),
    ),
}


def unreadable_state() -> MaintenanceState:
    """What every process answers when the file or its folder cannot be read: ``offline``, fail closed."""
    label, message = words('offline', REASON_UNREADABLE)
    return MaintenanceState(level='offline', reason=REASON_UNREADABLE, label=label, message=message)
