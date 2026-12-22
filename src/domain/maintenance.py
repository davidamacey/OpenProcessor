"""Maintenance mode: the one file every process reads, and the rules for what it refuses.

While a restore runs the install asks everyone to wait. The truth is one JSON file on the state
volume (``maintenance/state.json``), written only by ``src/services/backup/maintenance_writer.py`` and
read by the Rust front, the Python API, every worker and every beat tick. A file survives the
restart of any service, Valkey or PostgreSQL, the pattern of Laravel's file-based maintenance mode
(https://laravel.com/docs/13.x/configuration#maintenance-mode: a 503 with ``Retry-After``, no queued
job handled while down). Chapter 11 ``INTERFACE.md`` section 5 is the spec.

This module is pure: the file model, the journal the restore keeps in it, the allow lists of both
levels, the words a person reads and the one decision ``refuses``. The Rust front reads the same
allow lists and words from ``contracts/json/maintenance_file.json`` (rendered by
``scripts/codegen/maintenance_contract.py``), so the two cannot differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field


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
REASON_RESTORE_STOPPED: Final = 'restore_stopped'
"""A step of the swap from the renames on failed every try: the install stays ``offline`` until the executor is
sent again (``./openprocessor backup maintenance resume``)."""
REASON_UNREADABLE: Final = 'maintenance_unreadable'
"""The reason of the ``offline`` state a process invents when it cannot read the file (fail closed)."""

BACKUP_QUEUE: Final = 'backup'
"""The one queue whose jobs still run under maintenance (it is the restore's own)."""

BACKUP_MAINTENANCE_TICK: Final = 'backup_maintenance'
"""The one beat tick that still runs under maintenance: it sends the stalled restore executor again."""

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
    Allowed('/metrics', below=True),
    Allowed('/curation/maintenance', methods=('GET',)),
)


class MaintenanceMode(BaseModel):
    """The ``state`` of the file: the fields of the wire model ``MaintenanceState`` that
    ``GET /curation/maintenance`` serves (a test keeps the two equal).

    It is its own model, not an import of the wire schema, because the job runtime asks for the state
    before it claims a job and the trainer image carries ``src/domain`` and not ``src/schemas``.
    """

    model_config = ConfigDict(extra='forbid')

    level: Literal['off', 'read_only', 'offline'] = 'off'
    reason: str | None = None
    run_id: str | None = None
    step: int = Field(default=0, ge=0)
    steps_total: int = Field(default=0, ge=0)
    label: str = ''
    message: str = ''
    since: str | None = None


PausedJob = tuple[str, str | None]
"""A job the restore's drain paused: its id and its project's (``None``: a job of the whole install)."""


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
    error: str | None = None
    """Why the executor stopped, when a step failed every try; cleared when the next step is done."""
    paused_jobs: list[PausedJob] = Field(default_factory=list)
    """Resumed when the swap is rolled back."""


class MaintenanceFile(BaseModel):
    """The whole content of ``maintenance/state.json``."""

    model_config = ConfigDict(extra='forbid')

    state: MaintenanceMode = Field(default_factory=MaintenanceMode)
    journal: RestoreJournal | None = None


def mid_swap(journal: RestoreJournal | None) -> bool:
    """True while the executor is between the swap of the databases and the post-restore transaction:
    going back is not possible, so leaving maintenance by hand is refused."""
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
        (
            'Photos can be looked at but nothing can be changed until the restore is done. If a restore '
            'run from the command line was stopped, `./openprocessor backup maintenance resume` on the '
            'server ends this.'
        ),
    ),
    (REASON_RESTORE, 'offline'): (
        'Switching to the restored library',
        (
            'The library is being switched to the restored copy and cannot be used for a few minutes. '
            'This page comes back by itself.'
        ),
    ),
    (REASON_RESTORE_STOPPED, 'offline'): (
        'The restore has stopped',
        (
            'Switching to the restored library stopped before it finished, so the library stays closed. '
            'On the server, `./openprocessor backup maintenance status` says why and '
            '`./openprocessor backup maintenance resume` carries on from the same step.'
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


def unreadable_state() -> MaintenanceMode:
    """What every process answers when the file or its folder cannot be read: ``offline``, fail closed."""
    label, message = words('offline', REASON_UNREADABLE)
    return MaintenanceMode(level='offline', reason=REASON_UNREADABLE, label=label, message=message)


def _allowed(method: str, path: str) -> bool:
    for rule in OFFLINE_ALLOWED:
        on_path = path == rule.path or (rule.below and path.startswith(rule.path + '/'))
        if on_path and method in rule.methods:
            return True
    return False


def refuses(level: str, method: str, path: str, *, preflight: bool = False) -> bool:
    """Whether a request is answered 503 at ``level``.

    ``read_only`` refuses what is not a read; ``offline`` refuses everything but ``OFFLINE_ALLOWED``.
    A CORS preflight (``OPTIONS`` with ``Origin`` and ``Access-Control-Request-Method``) is never
    refused: it changes nothing, and a browser that is refused it cannot read the 503 that tells the
    person why.
    """
    if level == 'off' or preflight:
        return False
    if level == 'read_only':
        return method not in READ_METHODS
    return not _allowed(method, path)


def refusal_body(state: MaintenanceMode) -> dict[str, object]:
    """The body of the 503: the message, the code the frontend branches on, and the whole state."""
    return {
        'detail': state.message,
        'error': ERROR_CODE,
        'maintenance': state.model_dump(mode='json'),
    }
