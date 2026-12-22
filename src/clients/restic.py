"""The one way this product starts restic: a typed, bounded, fail-closed child process.

restic 0.20.0 is the backup engine (https://restic.readthedocs.io/en/stable/). Every other module calls
:class:`ResticClient`; none starts the binary. The pieces below follow the pinned version's documents:

* Exit codes and JSON message types: the scripting page
  (https://restic.readthedocs.io/en/stable/075_scripting.html). 0 is success, 3 is "``backup`` could not read some
  source data, or ``forget`` could not remove one or more snapshots", 10 the repository does not exist, 11 it could
  not be locked, 12 the password is wrong, 130 the command was cancelled; "if an unknown exit code is returned, then
  it MUST be treated as a command failure", so every other code is a failure.
* ``backup`` with exit 3 still wrote a snapshot of what it could read and lists what it could not as ``error``
  messages, so :meth:`ResticClient.backup_paths` returns the summary with the unreadable paths and the caller decides
  (``--stdin-from-command``: "if the command exits non-zero, restic cancels the backup and fails with exit code 1",
  https://restic.readthedocs.io/en/stable/040_backup.html, so a failed dump makes no snapshot).
* ``--host`` is fixed on every call that reads or writes snapshots: restic picks a backup's parent snapshot by host
  and paths, and a container's hostname changes on every recreate.
* The scripting page: "several commands output a single JSON document that can be parsed in its entirety.
  Depending on the command, the output consists of either a single or multiple lines". ``backup``, ``restore``,
  ``check`` and ``ls`` print JSON lines (one message per line, read as they arrive); ``snapshots``, ``stats``,
  ``forget`` (with ``--prune`` its prune messages follow the document), ``init`` and ``cat config`` print a
  document whose layout is the command's own: restic 0.20.0 prints ``cat config --json`` indented over several
  lines. Those are read whole and parsed as a sequence of JSON values, whatever their line breaks. ``dump``
  writes the file and no JSON.
* Credentials reach the child only as files named by the repository settings: the password through
  ``RESTIC_PASSWORD_FILE`` and the backend variables (``AWS_*``, ``RESTIC_REST_*``) read from their files when the
  call starts. Neither the argument list nor any message or log line carries a value.

Every call has a timeout (there is no default), runs without a shell in its own process group, and on the timeout
receives SIGTERM (restic then cancels and releases its repository lock, exit 130) and SIGKILL after a grace period.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import signal
import subprocess  # nosec B404 - the one place a restic child is started, fixed argv and no shell
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Literal
from urllib.parse import urlsplit

from src.config.env import env_optional_str, env_str


if TYPE_CHECKING:
    from pathlib import Path


logger = logging.getLogger(__name__)

#: Fixed on every call that reads or writes snapshots (see the module doc).
HOST: Final = 'openprocessor'
DUMP_TAG: Final = 'db'
"""The tag of a run's database dump, the one snapshot of a run the retention policy sees."""
MAX_LINE_BYTES: Final = 8 * 1024 * 1024
"""The longest stdout line read, and the most a one-document command (``snapshots``, ``cat config``) may print."""
MAX_DETAIL_CHARS: Final = 2000
MAX_UNREADABLE: Final = 10_000
"""Unreadable paths kept from one ``backup``; a larger number sets ``unreadable_truncated``."""
MAX_TIMEOUT_S: Final = 7 * 24 * 3600.0
PROGRESS_INTERVAL_S: Final = 1.0
KILL_GRACE_S: Final = 30.0
MAX_KEEP: Final = 1000
Stdout = Literal['lines', 'document', 'discard']
"""How a call's stdout is read: JSON lines as they arrive, whole JSON values at the end, or not at all."""
Overwrite = Literal['always', 'if-changed', 'if-newer', 'never']
OVERWRITE_MODES: Final = frozenset({'always', 'if-changed', 'if-newer', 'never'})
STATS_MODES: Final = frozenset({'raw-data', 'restore-size'})
CREDENTIAL_VARIABLES: Final = frozenset(
    {'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'RESTIC_REST_USERNAME', 'RESTIC_REST_PASSWORD'}
)
_RESERVED_ENV_PREFIXES: Final = ('RESTIC_', 'AWS_')
_RESERVED_ENV: Final = frozenset({'PATH', 'TMPDIR'})
_TAG = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}')
_FILE_NAME = re.compile(r'[A-Za-z0-9_.-]{1,128}')

ProgressCallback = Callable[[dict[str, Any]], None]
"""Receives each ``status`` line of ``backup`` and ``restore`` (at most once per interval)."""


class ResticError(Exception):
    """A restic call that did not end as asked; ``exit_code`` is restic's, or ``None`` when it never ran."""

    def __init__(self, message: str, *, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code


class RepositoryMissingError(ResticError):
    """Exit 10: the repository does not exist. A run never initialises one."""


class RepositoryLockedError(ResticError):
    """Exit 11: another restic process holds the repository lock."""


class WrongPasswordError(ResticError):
    """Exit 12: the password file does not open the repository."""


class SourceUnreadableError(ResticError):
    """Exit 3 of ``forget``: one or more snapshots could not be removed."""


class RepositoryDamagedError(ResticError):
    """``check`` exited 1 with error lines: the repository holds damaged or missing data."""


class ResticFailedError(ResticError):
    """Cancelled (130), a timeout, an over-long line, or any other code or failure."""


class ResticTimeoutError(ResticFailedError):
    """The call ran past its timeout and was ended."""


@dataclass(frozen=True)
class ResticRepo:
    """Where a repository is and the files that open it. Nothing here is a secret value."""

    repository: str
    password_file: Path
    cache_dir: Path
    credential_files: Mapping[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.repository.strip():
            raise ResticError('the repository string is empty')
        unknown = set(self.credential_files) - CREDENTIAL_VARIABLES
        if unknown:
            raise ResticError(f'credential variable not supported: {", ".join(sorted(unknown))}')
        scheme, _, rest = self.repository.partition(':')
        if scheme in {'rest', 's3'} and '@' in urlsplit(rest).netloc:
            raise ResticError(
                'the repository string carries credentials; they belong in credential files'
            )


@dataclass(frozen=True)
class BackupSummary:
    """What a ``backup`` wrote. ``incomplete`` is exit 3: the snapshot exists and ``unreadable`` lists what is not in it."""

    snapshot_id: str
    data_added: int
    files_new: int
    files_changed: int
    files_unmodified: int
    total_bytes_processed: int
    incomplete: bool
    unreadable: tuple[str, ...]
    unreadable_truncated: bool


@dataclass(frozen=True)
class RepoConfig:
    """``restic cat config``: the repository's own config document."""

    version: int
    id: str


@dataclass(frozen=True)
class Snapshot:
    """One snapshot of ``restic snapshots --json``."""

    id: str
    time: datetime
    tags: tuple[str, ...]
    paths: tuple[str, ...]
    hostname: str


@dataclass(frozen=True)
class LsEntry:
    """A node of ``restic ls --json``; ``size`` is set for files only."""

    path: str
    type: str
    size: int | None


@dataclass(frozen=True)
class RestoreSummary:
    total_files: int
    files_restored: int
    files_skipped: int
    bytes_restored: int
    bytes_skipped: int


@dataclass(frozen=True)
class CheckResult:
    """A ``check`` that found no error; damage is :class:`RepositoryDamagedError`."""

    num_errors: int
    broken_packs: tuple[str, ...]
    suggest_repair_index: bool
    suggest_prune: bool


@dataclass(frozen=True)
class RetentionPolicy:
    """``--keep-daily/weekly/monthly``; at least one is above 0, so no policy deletes everything."""

    keep_daily: int
    keep_weekly: int
    keep_monthly: int

    def __post_init__(self) -> None:
        counts = (self.keep_daily, self.keep_weekly, self.keep_monthly)
        if any(not 0 <= c <= MAX_KEEP for c in counts) or not any(counts):
            raise ValueError(
                f'a retention policy keeps 0 to {MAX_KEEP} of each kind and at least one: {counts}'
            )


@dataclass(frozen=True)
class ForgetResult:
    removed: tuple[str, ...]
    kept_count: int


@dataclass(frozen=True)
class RepoStats:
    total_size: int
    total_file_count: int
    snapshots_count: int


@dataclass
class _Outcome:
    exit_code: int
    errors: list[dict[str, Any]]
    errors_truncated: bool
    detail: str


def _check_timeout(timeout_s: float) -> None:
    if not math.isfinite(timeout_s) or not 0 < timeout_s <= MAX_TIMEOUT_S:
        raise ValueError(
            f'timeout_s must be above 0 and at most {MAX_TIMEOUT_S:.0f}: {timeout_s!r}'
        )


def _check_tags(tags: Sequence[str]) -> list[str]:
    for tag in tags:
        if not _TAG.fullmatch(tag):
            raise ValueError(f'not a usable snapshot tag: {tag!r}')
    return list(tags)


def _rate_limited(callback: ProgressCallback | None, interval_s: float) -> ProgressCallback | None:
    if callback is None:
        return None
    last = [-math.inf]

    def deliver(message: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - last[0] >= interval_s:
            last[0] = now
            callback(message)

    return deliver


def _signal_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


def _await_exit(proc: subprocess.Popen[bytes]) -> None:
    """Block until the child exits without reaping it (``waitid`` with ``WNOWAIT``).

    An unreaped child keeps its pid, so the deadline can still signal its group safely until it is closed
    (https://docs.python.org/3/library/os.html#os.waitid). ``ChildProcessError``: the deadline reaped it.
    """
    with contextlib.suppress(ChildProcessError):
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)


class _Deadline:
    """Ends the child at the call's timeout, unless the child has already exited.

    The timer's check-and-end and :meth:`close` share one lock, and until :meth:`close` only the timer may
    reap the child (the call waits with :func:`_await_exit`), so the end never reaches a reaped (possibly
    reused) pid and a child that exited in time is never reported as timed out. :meth:`close` also joins
    the timer thread, so none outlives the call (``cancel`` stops only a timer still waiting,
    https://docs.python.org/3/library/threading.html#timer-objects).
    """

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        timeout_s: float,
        end: Callable[[subprocess.Popen[bytes]], None],
    ):
        self._proc = proc
        self._end = end
        self._lock = threading.Lock()
        self._closed = False
        self.expired = False
        self._timer = threading.Timer(timeout_s, self._fire)
        self._timer.start()

    def _fire(self) -> None:
        with self._lock:
            if self._closed or self._proc.poll() is not None:
                return
            self.expired = True
            self._end(self._proc)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._timer.cancel()
        self._timer.join()


class ResticClient:
    """One method per restic call the backup chapter makes; each takes a required ``timeout_s``."""

    def __init__(
        self,
        repo: ResticRepo,
        *,
        binary: str = 'restic',
        progress_interval_s: float = PROGRESS_INTERVAL_S,
        kill_grace_s: float = KILL_GRACE_S,
    ):
        self._repo = repo
        self._binary = binary
        self._progress_interval_s = progress_interval_s
        self._kill_grace_s = kill_grace_s

    # ---- the repository -------------------------------------------------------------------------------------

    def cat_config(self, *, timeout_s: float) -> RepoConfig:
        """The repository's config: exit 10 (:class:`RepositoryMissingError`) is how a run learns a target is gone."""
        configs: list[dict[str, Any]] = []
        self._ok(
            'cat',
            ['cat', 'config', '--json'],
            timeout_s,
            on_value=lambda v: configs.append(_as_dict(v)),
            stdout='document',
        )
        if len(configs) != 1 or not isinstance(configs[0].get('id'), str):
            raise ResticFailedError('restic cat config gave no repository config')
        return RepoConfig(version=int(configs[0].get('version', 0)), id=configs[0]['id'])

    def init(self, *, timeout_s: float) -> str:
        """Create a format 2 repository and return its id. Only the CLI's ``backup init`` calls this."""
        made: list[dict[str, Any]] = []
        self._ok(
            'init',
            ['init', '--json', '--repository-version', '2'],
            timeout_s,
            on_value=lambda v: made.append(_as_dict(v)),
            stdout='document',
        )
        ids = [
            m['id']
            for m in made
            if m.get('message_type') == 'initialized' and isinstance(m.get('id'), str)
        ]
        if len(ids) != 1:
            raise ResticFailedError('restic init did not report the new repository')
        return str(ids[0])

    def unlock(self, *, timeout_s: float) -> None:
        """Remove the repository's stale locks, and only those.

        A worker killed in the middle of a restic call leaves its lock in the repository, and the next job that
        takes an exclusive one (``forget``, ``prune``) or meets one fails with exit 11 (:class:`RepositoryLockedError`).
        ``restic unlock`` "removes stale locks that have been created by other restic processes"; a lock a live
        process holds is kept unless ``--remove-all`` is given, which this client never does
        (https://restic.readthedocs.io/en/stable/manual_rest.html, the ``unlock`` command). Its output is text.
        """
        self._ok('unlock', ['unlock'], timeout_s, stdout='discard')

    # ---- backup ---------------------------------------------------------------------------------------------

    def backup_paths(
        self,
        paths: Sequence[str] = (),
        *,
        tags: Sequence[str],
        timeout_s: float,
        parent: str | None = None,
        files_from_raw: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> BackupSummary:
        """Back up folders (or the NUL-separated list in ``files_from_raw``); exit 3 returns the summary."""
        if not paths and files_from_raw is None:
            raise ValueError('backup_paths needs paths or files_from_raw')
        for path in paths:
            if not path.startswith('/') or '\0' in path:
                raise ValueError(f'a backup path must be absolute: {path!r}')
        args = ['backup', '--json', '--host', HOST, '--compression', 'auto']
        for tag in _check_tags(tags):
            args += ['--tag', tag]
        if parent is not None:
            args += ['--parent', _snapshot_ref(parent)]
        if files_from_raw is not None:
            args += ['--files-from-raw', str(files_from_raw)]
        return self._backup([*args, '--', *paths], timeout_s, on_progress, extra_env={})

    def backup_stdin_command(
        self,
        argv: Sequence[str],
        *,
        filename: str,
        tags: Sequence[str],
        timeout_s: float,
        producer_env: Mapping[str, str] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> BackupSummary:
        """Store the standard output of ``argv`` as the file ``filename``; a failing producer makes no snapshot.

        ``producer_env`` is added to the child's environment because restic starts the producer with its own
        (``PGPASSFILE`` for ``pg_dump``); the values are never put in a message."""
        if not argv or any('\0' in a for a in argv):
            raise ValueError('the producer needs an argument list without NUL')
        if not _FILE_NAME.fullmatch(filename):
            raise ValueError(f'not a usable stdin file name: {filename!r}')
        extra = dict(producer_env or {})
        if any(k in _RESERVED_ENV or k.startswith(_RESERVED_ENV_PREFIXES) for k in extra):
            raise ValueError('producer_env may not set restic variables')
        args = [
            'backup',
            '--json',
            '--host',
            HOST,
            '--compression',
            'auto',
            '--stdin-filename',
            filename,
        ]
        for tag in _check_tags(tags):
            args += ['--tag', tag]
        return self._backup(
            [*args, '--stdin-from-command', '--', *argv], timeout_s, on_progress, extra
        )

    def _backup(
        self,
        args: list[str],
        timeout_s: float,
        on_progress: ProgressCallback | None,
        extra_env: Mapping[str, str],
    ) -> BackupSummary:
        summaries: list[dict[str, Any]] = []
        progress = _rate_limited(on_progress, self._progress_interval_s)

        def on_value(value: Any) -> None:
            message = _as_dict(value)
            kind = message.get('message_type')
            if kind == 'summary':
                summaries.append(message)
            elif kind == 'status' and progress is not None:
                progress(message)

        out = self._run('backup', args, timeout_s, on_value=on_value, extra_env=extra_env)
        if out.exit_code not in (0, 3):
            raise _failure('backup', out)
        if len(summaries) != 1 or not isinstance(summaries[0].get('snapshot_id'), str):
            raise _failure('backup', out, 'it wrote no snapshot')
        s = summaries[0]
        paths = dict.fromkeys(
            str(e['item'])
            for e in out.errors
            if e.get('item') and e.get('during') in ('scan', 'archival')
        )
        return BackupSummary(
            snapshot_id=s['snapshot_id'],
            data_added=int(s.get('data_added', 0)),
            files_new=int(s.get('files_new', 0)),
            files_changed=int(s.get('files_changed', 0)),
            files_unmodified=int(s.get('files_unmodified', 0)),
            total_bytes_processed=int(s.get('total_bytes_processed', 0)),
            incomplete=out.exit_code == 3,
            unreadable=tuple(paths),
            unreadable_truncated=out.errors_truncated,
        )

    # ---- reading the repository -----------------------------------------------------------------------------

    def snapshots(self, *, timeout_s: float, tags: Sequence[str] = ()) -> list[Snapshot]:
        """The snapshots of this host that carry every one of ``tags``."""
        args = ['snapshots', '--json', '--host', HOST]
        if tags:
            args += ['--tag', ','.join(_check_tags(tags))]
        docs: list[Any] = []
        self._ok('snapshots', args, timeout_s, on_value=docs.append, stdout='document')
        if len(docs) != 1 or not isinstance(docs[0], list | None):
            raise ResticFailedError('restic snapshots gave no list')
        return [_snapshot(_as_dict(d)) for d in docs[0] or []]

    def ls(
        self,
        snapshot: str,
        *,
        max_entries: int,
        timeout_s: float,
        path: str | None = None,
        recursive: bool = False,
    ) -> list[LsEntry]:
        """The files and folders of a snapshot (below ``path``); more than ``max_entries`` is a failure."""
        args = ['ls', '--json', '--host', HOST]
        if recursive:
            args.append('--recursive')
        args.append(_snapshot_ref(snapshot))
        if path is not None:
            args.append(_inside_path(path))
        entries: list[LsEntry] = []

        def on_value(value: Any) -> None:
            node = _as_dict(value)
            if node.get('message_type', node.get('struct_type')) != 'node':
                return
            if len(entries) >= max_entries:
                raise ResticFailedError(f'restic ls listed more than {max_entries} entries')
            size = node.get('size')
            entries.append(
                LsEntry(
                    str(node['path']), str(node['type']), int(size) if size is not None else None
                )
            )

        self._ok('ls', args, timeout_s, on_value=on_value)
        return entries

    def dump(self, snapshot: str, file: str, target: Path, *, timeout_s: float) -> None:
        """Write one file of a snapshot to ``target`` (restic gives ``dump`` no JSON).

        A failure can leave a partial ``target``; the caller owns the scratch folder and removes it."""
        args = [
            'dump',
            '--host',
            HOST,
            '--target',
            str(target),
            _snapshot_ref(snapshot),
            _inside_path(file),
        ]
        self._ok('dump', args, timeout_s, stdout='discard')

    def restore(
        self,
        snapshot: str,
        *,
        target: Path,
        overwrite: Overwrite,
        timeout_s: float,
        subfolder: str | None = None,
        include_file: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> RestoreSummary:
        """Restore into ``target``; ``overwrite`` has no default, ``never`` is what the store's restore uses."""
        if overwrite not in OVERWRITE_MODES:
            raise ValueError(f'overwrite must be one of {sorted(OVERWRITE_MODES)}: {overwrite!r}')
        ref = _snapshot_ref(snapshot) + (
            f':{_inside_path(subfolder)}' if subfolder is not None else ''
        )
        args = ['restore', '--json', '--host', HOST, '--overwrite', overwrite]
        if include_file is not None:
            args += ['--include-file', str(include_file)]
        summaries: list[dict[str, Any]] = []
        progress = _rate_limited(on_progress, self._progress_interval_s)

        def on_value(value: Any) -> None:
            message = _as_dict(value)
            kind = message.get('message_type')
            if kind == 'summary':
                summaries.append(message)
            elif kind == 'status' and progress is not None:
                progress(message)

        self._ok('restore', [*args, '--target', str(target), ref], timeout_s, on_value=on_value)
        if len(summaries) != 1:
            raise ResticFailedError('restic restore gave no summary')
        s = summaries[0]
        return RestoreSummary(
            total_files=int(s.get('total_files', 0)),
            files_restored=int(s.get('files_restored', 0)),
            files_skipped=int(s.get('files_skipped', 0)),
            bytes_restored=int(s.get('bytes_restored', 0)),
            bytes_skipped=int(s.get('bytes_skipped', 0)),
        )

    def check(
        self, *, timeout_s: float, read_data_subset: tuple[int, int] | None = None
    ) -> CheckResult:
        """``restic check``, reading data group ``n`` of ``t`` when ``read_data_subset`` is ``(n, t)``.

        Exit 1 with error lines (or a summary that counts errors) is :class:`RepositoryDamagedError`."""
        args = ['check', '--json']
        if read_data_subset is not None:
            n, t = read_data_subset
            if not 1 <= n <= t <= 10_000:
                raise ValueError(
                    f'read_data_subset must be (n, t) with 1 <= n <= t: {read_data_subset!r}'
                )
            args += ['--read-data-subset', f'{n}/{t}']
        summaries: list[dict[str, Any]] = []

        def on_value(value: Any) -> None:
            message = _as_dict(value)
            if message.get('message_type') == 'summary':
                summaries.append(message)

        out = self._run('check', args, timeout_s, on_value=on_value)
        found = int(summaries[0].get('num_errors', 0)) if summaries else 0
        if out.exit_code == 1 and (out.errors or found):
            raise RepositoryDamagedError(f'restic check found damage: {out.detail}', exit_code=1)
        if out.exit_code != 0:
            raise _failure('check', out)
        if len(summaries) != 1:
            raise ResticFailedError('restic check gave no summary')
        if found:
            raise RepositoryDamagedError(
                f'restic check counted {found} errors: {out.detail}', exit_code=0
            )
        s = summaries[0]
        return CheckResult(
            num_errors=0,
            broken_packs=tuple(str(p) for p in s.get('broken_packs') or ()),
            suggest_repair_index=bool(s.get('suggest_repair_index')),
            suggest_prune=bool(s.get('suggest_prune')),
        )

    def forget(self, policy: RetentionPolicy, *, timeout_s: float) -> ForgetResult:
        """Apply the retention policy to this host's database dumps, one group, and prune nothing.

        A run has one dump (tag ``db``) and file passes whose paths differ between runs, so the policy is applied
        to the dumps and the caller removes the rest of a removed run by id (restic "forget": ``--tag`` picks the
        snapshots the policy sees, ``--group-by`` how it groups them,
        https://restic.readthedocs.io/en/stable/060_forget.html).
        """
        args = ['forget', '--json', '--host', HOST, '--tag', DUMP_TAG, '--group-by', 'host']
        for flag, count in (
            ('--keep-daily', policy.keep_daily),
            ('--keep-weekly', policy.keep_weekly),
            ('--keep-monthly', policy.keep_monthly),
        ):
            if count:
                args += [flag, str(count)]
        groups: list[list[Any]] = []
        out = self._run(
            'forget',
            args,
            timeout_s,
            on_value=lambda v: groups.append(v) if isinstance(v, list) else None,
            stdout='document',
        )
        _check_forget(out)
        if len(groups) != 1:
            raise ResticFailedError('restic forget gave no list of groups')
        removed: list[str] = []
        kept = 0
        for group in groups[0] or []:
            g = _as_dict(group)
            removed += [str(_as_dict(s)['id']) for s in g.get('remove') or ()]
            kept += len(g.get('keep') or ())
        return ForgetResult(removed=tuple(removed), kept_count=kept)

    def forget_snapshots(self, snapshots: Sequence[str], *, timeout_s: float) -> None:
        """Remove exactly these snapshots; their data stays until :meth:`prune`."""
        if not snapshots:
            raise ValueError('forget_snapshots needs at least one snapshot')
        ids = [_snapshot_ref(s) for s in snapshots]
        _check_forget(self._run('forget', ['forget', *ids], timeout_s, stdout='discard'))

    def prune(self, *, timeout_s: float) -> None:
        """Delete the data no snapshot holds. ``--max-unused 0``: by default restic leaves up to 5% of the
        repository unused, which would keep what was erased (restic "Customize pruning",
        https://restic.readthedocs.io/en/stable/060_forget.html)."""
        self._ok('prune', ['prune', '--max-unused', '0'], timeout_s, stdout='discard')

    def stats(self, *, timeout_s: float, mode: str = 'raw-data') -> RepoStats:
        """The repository's size (``raw-data``: bytes on disk) and counts for this host's snapshots."""
        if mode not in STATS_MODES:
            raise ValueError(f'stats mode must be one of {sorted(STATS_MODES)}: {mode!r}')
        found: list[dict[str, Any]] = []
        self._ok(
            'stats',
            ['stats', '--json', '--host', HOST, '--mode', mode],
            timeout_s,
            on_value=lambda v: found.append(_as_dict(v)),
            stdout='document',
        )
        if len(found) != 1:
            raise ResticFailedError('restic stats gave no document')
        s = found[0]
        return RepoStats(
            total_size=int(s.get('total_size', 0)),
            total_file_count=int(s.get('total_file_count', 0)),
            snapshots_count=int(s.get('snapshots_count', 0)),
        )

    # ---- the child process ----------------------------------------------------------------------------------

    def _ok(
        self,
        name: str,
        args: list[str],
        timeout_s: float,
        *,
        on_value: Callable[[Any], None] | None = None,
        stdout: Stdout = 'lines',
    ) -> _Outcome:
        out = self._run(name, args, timeout_s, on_value=on_value, stdout=stdout)
        if out.exit_code != 0:
            raise _failure(name, out)
        return out

    def _child_env(self, extra_env: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
        repo = self._repo
        if not repo.password_file.is_file():
            raise ResticFailedError(
                f'the repository password file is missing: {repo.password_file}'
            )
        env = {
            'PATH': env_str('PATH'),
            'RESTIC_REPOSITORY': repo.repository,
            'RESTIC_PASSWORD_FILE': str(repo.password_file),
            'RESTIC_CACHE_DIR': str(repo.cache_dir),
            'RESTIC_PROGRESS_FPS': '1',
        }
        tmpdir = env_optional_str('TMPDIR')
        if tmpdir is not None:
            env['TMPDIR'] = tmpdir
        secrets: list[str] = []
        for name, path in repo.credential_files.items():
            try:
                value = path.read_text(encoding='utf-8').strip()
            except OSError as exc:
                raise ResticFailedError(
                    f'the credential file of {name} is unreadable: {path}'
                ) from exc
            if not value:
                raise ResticFailedError(f'the credential file of {name} is empty: {path}')
            env[name] = value
            secrets.append(value)
        env.update(extra_env)
        secrets += [v for v in extra_env.values() if v]
        return env, secrets

    def _run(
        self,
        name: str,
        args: list[str],
        timeout_s: float,
        *,
        on_value: Callable[[Any], None] | None = None,
        stdout: Stdout = 'lines',
        extra_env: Mapping[str, str] | None = None,
    ) -> _Outcome:
        _check_timeout(timeout_s)
        env, secrets = self._child_env(extra_env or {})
        argv = [self._binary, *args]
        started = time.monotonic()
        try:
            proc = subprocess.Popen(  # nosec B603 - fixed argument list, no shell, secrets only in env
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            raise ResticFailedError(f'restic {name} could not start: {type(exc).__name__}') from exc
        assert proc.stdout is not None  # nosec B101 - PIPE
        assert proc.stderr is not None  # nosec B101 - PIPE
        side = _StderrReader(proc.stderr)
        side.start()
        deadline = _Deadline(proc, timeout_s, self._end)
        try:
            self._read_stdout(name, proc, on_value, stdout)
            _await_exit(proc)
        except BaseException:
            deadline.close()
            self._end(proc)
            side.join(timeout=5)
            raise
        deadline.close()
        code = proc.wait()
        side.join(timeout=5)
        if deadline.expired:
            raise ResticTimeoutError(
                f'restic {name} ran past its {timeout_s:g} s timeout', exit_code=code
            )
        logger.info('restic %s exited %s in %.1f s', name, code, time.monotonic() - started)
        return _Outcome(code, side.errors, side.errors_truncated, _scrub(side.detail(), secrets))

    def _read_stdout(
        self,
        name: str,
        proc: subprocess.Popen[bytes],
        on_value: Callable[[Any], None] | None,
        mode: Stdout,
    ) -> None:
        assert proc.stdout is not None  # nosec B101 - PIPE
        if mode == 'document':
            for value in _json_values(name, self._read_whole(name, proc.stdout)):
                if on_value is not None:
                    on_value(value)
            return
        while True:
            line = proc.stdout.readline(MAX_LINE_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_LINE_BYTES:
                raise ResticFailedError(f'restic {name} printed a line over {MAX_LINE_BYTES} bytes')
            if mode == 'discard' or not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                raise ResticFailedError(f'restic {name} printed a line that is not JSON') from None
            if on_value is not None:
                on_value(value)

    @staticmethod
    def _read_whole(name: str, stream: Any) -> bytes:
        """All of stdout up to the bound; more is refused as soon as it is seen so the caller ends the child."""
        chunks: list[bytes] = []
        size = 0
        while chunk := stream.read1(65536):
            size += len(chunk)
            if size > MAX_LINE_BYTES:
                raise ResticFailedError(
                    f'restic {name} printed a document over {MAX_LINE_BYTES} bytes'
                )
            chunks.append(chunk)
        return b''.join(chunks)

    def _end(self, proc: subprocess.Popen[bytes]) -> None:
        """SIGTERM to the group (restic cancels and unlocks), SIGKILL after the grace period.

        Only its one owner calls it (the deadline's timer, or the call once the deadline is closed), so a
        child that ``poll`` finds exited is reaped here and never signalled.
        """
        if proc.poll() is not None:
            return
        _signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=self._kill_grace_s)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)


class _StderrReader(threading.Thread):
    """Drains stderr so the child never blocks on a full pipe; keeps JSON ``error`` lines and a bounded tail."""

    def __init__(self, stream: Any):
        super().__init__(daemon=True)
        self._stream = stream
        self.errors: list[dict[str, Any]] = []
        self.errors_truncated = False
        self._tail: list[str] = []
        self._tail_chars = 0

    def run(self) -> None:
        for raw in iter(lambda: self._stream.readline(MAX_LINE_BYTES + 1), b''):
            text = raw.decode('utf-8', errors='replace').strip()
            if not text:
                continue
            message = _parse_error(text)
            if message is None:
                self._remember(text)
            elif len(self.errors) < MAX_UNREADABLE:
                self.errors.append(message)
            else:
                self.errors_truncated = True

    def _remember(self, text: str) -> None:
        if self._tail_chars < MAX_DETAIL_CHARS:
            self._tail.append(text[:MAX_DETAIL_CHARS])
            self._tail_chars += len(text)

    def detail(self) -> str:
        parts = list(self._tail)
        for e in self.errors[:5]:
            inner = e.get('error')
            text = inner.get('message') if isinstance(inner, dict) else e.get('message')
            if isinstance(text, str):
                parts.append(text)
        return ' | '.join(parts)[:MAX_DETAIL_CHARS]


def _parse_error(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if isinstance(value, dict) and value.get('message_type') == 'error':
        return value
    return None


_DECODER: Final = json.JSONDecoder()


def _json_values(name: str, raw: bytes) -> list[Any]:
    """Every JSON value in ``raw``, in order, whatever the whitespace between and inside them."""
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise ResticFailedError(f'restic {name} printed output that is not JSON') from None
    values: list[Any] = []
    at = 0
    while True:
        while at < len(text) and text[at].isspace():
            at += 1
        if at >= len(text):
            return values
        try:
            value, at = _DECODER.raw_decode(text, at)
        except ValueError:
            raise ResticFailedError(f'restic {name} printed output that is not JSON') from None
        values.append(value)


def _as_dict(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ResticFailedError('restic printed a JSON value of an unexpected shape')
    return value


def _check_forget(out: _Outcome) -> None:
    if out.exit_code == 3:
        raise SourceUnreadableError(
            f'restic forget could not remove snapshots: {out.detail}', exit_code=3
        )
    if out.exit_code != 0:
        raise _failure('forget', out)


def _snapshot_ref(ref: str) -> str:
    if ref != 'latest' and not re.fullmatch(r'[0-9a-f]{8,64}', ref):
        raise ValueError(f'not a snapshot id: {ref!r}')
    return ref


def _inside_path(path: str) -> str:
    if not path.startswith('/') or '\0' in path:
        raise ValueError(f'a path inside a snapshot must be absolute: {path!r}')
    return path


_FRACTION = re.compile(r'(\.\d{6})\d+')


def _parse_time(text: str) -> datetime:
    """restic writes nanoseconds; ``datetime`` keeps microseconds."""
    return datetime.fromisoformat(_FRACTION.sub(r'\1', text))


def _snapshot(raw: dict[str, Any]) -> Snapshot:
    try:
        return Snapshot(
            id=str(raw['id']),
            time=_parse_time(str(raw['time'])),
            tags=tuple(str(t) for t in raw.get('tags') or ()),
            paths=tuple(str(p) for p in raw.get('paths') or ()),
            hostname=str(raw.get('hostname', '')),
        )
    except (KeyError, ValueError) as exc:
        raise ResticFailedError('restic snapshots gave a snapshot without an id or time') from exc


def _scrub(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, '***')
    return text


_EXIT_ERRORS: Final[dict[int, type[ResticError]]] = {
    10: RepositoryMissingError,
    11: RepositoryLockedError,
    12: WrongPasswordError,
}


def _failure(name: str, out: _Outcome, why: str | None = None) -> ResticError:
    """The exception for a call that ended with ``out``; every code not listed is a plain failure."""
    cls = _EXIT_ERRORS.get(out.exit_code, ResticFailedError)
    reason = why or f'exited {out.exit_code}'
    return cls(f'restic {name} {reason}: {out.detail}'.rstrip(': '), exit_code=out.exit_code)
