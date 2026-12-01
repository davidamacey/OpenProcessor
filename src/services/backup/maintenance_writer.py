"""The one writer of the maintenance file: ``enter``, ``advance``, ``leave``.

Called by the restore (``src/services/backup/restore.py``, ``swap.py``) and by the command line's offline
restore, and by nothing else. A write is atomic (a temporary file in the same folder, ``fsync``,
``os.replace``, ``fsync`` of the folder), so a reader sees the old file or the new one and never a half. The
restore's journal rides in the same file (``MaintenanceFile.journal``): the writer only stores it.

``leave`` is refused while the journal says the swap is between its renames and the post-restore transaction
(steps 4 to 6): from there the executor only goes forward (INTERFACE section 6, "Restore").
"""

from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING

from src.domain.maintenance import STEPS_TOTAL, MaintenanceFile, mid_swap, words
from src.utils import maintenance_state
from src.utils.atomic_write import atomic_write_bytes
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.maintenance import RestoreJournal


class MaintenanceWriteError(RuntimeError):
    """The file cannot be changed as asked; the message says why, in words a person can read."""


def _fsync_folder(folder: Path) -> None:
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _write(path: Path, content: MaintenanceFile) -> None:
    atomic_write_bytes(path, content.model_dump_json(indent=2).encode('utf-8') + b'\n')
    _fsync_folder(path.parent)


def _current(path: Path) -> MaintenanceFile | None:
    try:
        return maintenance_state.load(path)
    except maintenance_state.MaintenanceUnreadableError as exc:
        raise MaintenanceWriteError(f'the maintenance file cannot be read: {exc}') from exc


def _state(
    level: str, reason: str, run_id: str | None, step: int, steps_total: int, since: str
) -> dict[str, object]:
    label, message = words(level, reason)
    return {
        'level': level,
        'reason': reason,
        'run_id': run_id,
        'step': step,
        'steps_total': steps_total,
        'label': label,
        'message': message,
        'since': since,
    }


def enter(
    level: str,
    reason: str,
    run_id: str,
    steps_total: int = STEPS_TOTAL,
    journal: RestoreJournal | None = None,
) -> MaintenanceFile:
    """Start maintenance at ``level`` (``read_only`` or ``offline``) for ``reason``.

    Raises:
        MaintenanceWriteError: ``level`` is ``off``, there are no words for ``reason`` at ``level``, or a
            different run already holds the mode.
    """
    path = maintenance_state.state_path()
    path.parent.mkdir(parents=True, exist_ok=True)  # an empty host has no folder yet
    held = _current(path)
    if held is not None and held.state.level != 'off' and held.state.run_id != run_id:
        raise MaintenanceWriteError(
            f'maintenance is already on for run {held.state.run_id}: {held.state.label}'
        )
    since = held.state.since if held is not None and held.state.run_id == run_id else None
    content = _build(level, reason, run_id, 0, steps_total, since or now_iso(), journal)
    _write(path, content)
    return content


def advance(
    step: int, level: str, journal: RestoreJournal | None = None, *, reason: str | None = None
) -> MaintenanceFile:
    """Move the running maintenance to ``step`` and ``level``, replacing the journal; ``reason`` replaces the
    held reason when given (a restore that stopped is served its own words).

    The journal's ``updated_at`` is set here, so the stall tick measures from the last write.

    Raises:
        MaintenanceWriteError: maintenance is not on, or ``step`` is outside the run's steps.
    """
    path = maintenance_state.state_path()
    held = _current(path)
    if held is None or held.state.level == 'off':
        raise MaintenanceWriteError('maintenance is not on, so there is nothing to advance')
    state = held.state
    if not 0 <= step <= state.steps_total:
        raise MaintenanceWriteError(f'step {step} is outside 0 to {state.steps_total}')
    content = _build(
        level,
        reason or state.reason or '',
        state.run_id,
        step,
        state.steps_total,
        state.since or now_iso(),
        journal,
    )
    _write(path, content)
    return content


def leave() -> None:
    """End maintenance: remove the file. A file that is not there is already off.

    Raises:
        MaintenanceWriteError: the journal is at a step the swap cannot be taken back from, or the file
            cannot be read (the journal cannot be consulted, so it stays).
    """
    path = maintenance_state.state_path()
    held = _current(path)
    if held is None:
        return
    if mid_swap(held.journal):
        raise MaintenanceWriteError(
            'the restore is in the middle of switching databases and cannot be left by hand; '
            'it carries on by itself'
        )
    path.unlink(missing_ok=True)
    _fsync_folder(path.parent)


def _build(
    level: str,
    reason: str,
    run_id: str | None,
    step: int,
    steps_total: int,
    since: str,
    journal: RestoreJournal | None,
) -> MaintenanceFile:
    if level not in ('read_only', 'offline'):
        raise MaintenanceWriteError(f'level must be read_only or offline, not {level!r}')
    try:
        state = _state(level, reason, run_id, step, steps_total, since)
    except ValueError as exc:
        raise MaintenanceWriteError(str(exc)) from exc
    stamped = journal.model_copy(update={'updated_at': now_iso()}) if journal is not None else None
    return MaintenanceFile.model_validate({'state': state, 'journal': stamped})
