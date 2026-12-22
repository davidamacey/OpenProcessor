"""Read the maintenance file: one ``stat`` per look, a re-read only when the file changed, and a look
at most once a second per process.

The file is the truth (``src/domain/maintenance.py``); what this module keeps is only the last value
read, so a request path costs a clock comparison. A missing file in a present folder is ``off``. A
missing folder (a broken mount), a file that does not parse or validate, and any read error are
``offline`` with the reason ``maintenance_unreadable``: the install fails closed. It lives in
``src/utils`` because the job runtime (``src/tasks/runtime``, a leaf layer) reads it too.

The per-process bound is one second; several hosts that share the state volume over a network file
system may see a stale directory entry for longer (keep the state volume on the host that runs the
restore, or stop the other hosts first).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from src.config.curation_accessors import base_curation_config
from src.domain.maintenance import (
    BACKUP_MAINTENANCE_TICK,
    BACKUP_QUEUE,
    REREAD_S,
    STATE_SUBPATH,
    MaintenanceFile,
    unreadable_state,
)


if TYPE_CHECKING:
    from collections.abc import Callable


logger = logging.getLogger(__name__)

_Signature = tuple[int, int, int]


class MaintenanceUnreadableError(Exception):
    """The file exists (or its folder does not) but cannot be read as a ``MaintenanceFile``."""


def state_path() -> Path:
    """Where the file is for a Python service: below ``OP_STATE_DIR``."""
    return Path(base_curation_config().state_dir) / STATE_SUBPATH


def _off() -> MaintenanceFile:
    return MaintenanceFile()


def _unreadable() -> MaintenanceFile:
    return MaintenanceFile(state=unreadable_state())


def load(path: Path) -> MaintenanceFile | None:
    """The file's content now (never cached): ``None`` when it is absent from a present folder.

    Raises:
        MaintenanceUnreadableError: the folder is missing, or the file cannot be read or is not valid.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        if path.parent.is_dir():
            return None
        raise MaintenanceUnreadableError(f'{path.parent} is missing') from None
    except OSError as exc:
        raise MaintenanceUnreadableError(f'{path}: {exc}') from exc
    try:
        return MaintenanceFile.model_validate_json(data, strict=True)
    except (ValidationError, ValueError) as exc:
        raise MaintenanceUnreadableError(f'{path} is not a valid maintenance file: {exc}') from exc


@dataclass(frozen=True)
class _Seen:
    path: Path
    checked_at: float
    signature: _Signature | None
    value: MaintenanceFile


class StateReader:
    """The cached view of one file; a process has one (``read_state``)."""

    def __init__(
        self, path: Callable[[], Path], clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._path = path
        self._clock = clock
        self._seen: _Seen | None = None  # replaced whole, never edited: safe across threads

    def read(self) -> MaintenanceFile:
        """The state, at most ``REREAD_S`` old."""
        path = self._path()
        now = self._clock()
        seen = self._seen
        if seen is not None and seen.path == path and 0 <= now - seen.checked_at < REREAD_S:
            return seen.value
        signature, value = self._look(path, seen)
        self._seen = _Seen(path, now, signature, value)
        return value

    def _look(self, path: Path, seen: _Seen | None) -> tuple[_Signature | None, MaintenanceFile]:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None, self._absent(path)
        except OSError as exc:
            return None, self._failed(seen, f'{path}: {exc}')
        signature = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if seen is not None and seen.path == path and seen.signature == signature:
            return signature, seen.value
        try:
            value = load(path)
        except MaintenanceUnreadableError as exc:
            return None, self._failed(seen, str(exc))
        return signature, value if value is not None else _off()

    def _absent(self, path: Path) -> MaintenanceFile:
        if path.parent.is_dir():
            return _off()
        return self._failed(self._seen, f'{path.parent} is missing')

    @staticmethod
    def _failed(seen: _Seen | None, why: str) -> MaintenanceFile:
        if seen is None or seen.value.state.reason != _unreadable().state.reason:
            logger.error('maintenance_state_unreadable why=%s', why)
        return _unreadable()


def _current_path() -> Path:
    return state_path()  # looked up per call, so a test can point it elsewhere


_reader = StateReader(_current_path)


def read_state() -> MaintenanceFile:
    """The maintenance state of this install, as this process last saw it (at most one second old)."""
    return _reader.read()


def queue_held(queue: str) -> bool:
    """Whether a job of ``queue`` must not run now: maintenance is on and it is not the backup queue's."""
    return queue != BACKUP_QUEUE and read_state().state.level != 'off'


def tick_held(name: str) -> bool:
    """Whether the beat tick ``name`` (``ingest_dispatch``, not ``op.periodic.ingest_dispatch``) must
    not run now: maintenance is on and it is not the tick that nudges the stalled restore."""
    return name != BACKUP_MAINTENANCE_TICK and read_state().state.level != 'off'


def restore_held() -> bool:
    """Whether a restore holds the install, read now (an unreadable file counts as held: fail closed)."""
    try:
        held = load(state_path())
    except MaintenanceUnreadableError:
        return True
    return held is not None and (held.state.level != 'off' or held.journal is not None)
