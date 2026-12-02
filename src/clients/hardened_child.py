"""The one way the product runs a program that reads untrusted files: hardened, bounded, killed with its job.

Used by ffmpeg (``src/services/library/video/ffmpeg.py``) and by the print program
(``src/clients/print_engine.py``). A child gets:

* ``setpriv --pdeathsig TERM`` in front (setpriv(1)), so a Celery hard limit or a ``SIGKILL`` of the
  pool process takes it with it, and its own session, so the whole group can be signalled with
  ``os.killpg`` (Python ``subprocess``: ``start_new_session`` runs ``setsid`` in the child);
* a scrubbed environment built from names and prefixes the caller passes, and no standard input;
* stdout read in the calling thread (each line to a callback, or the bytes collected up to a bound),
  stderr drained by a daemon thread into a bounded tail, so neither pipe can fill and block the child
  (the deadlock the ``subprocess`` docs warn about for ``wait``).

``src/clients/exiftool_client.py`` is a long-lived ``-stay_open`` child with its own pipes and does
not use this runner.
"""

from __future__ import annotations

import contextlib
import os
import selectors
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import IO, Final

from src.config.env import env_names_with_prefix, env_raw


#: ``setpriv`` sets the parent-death signal, then executes the program in place.
PDEATHSIG: Final = ('--pdeathsig', 'TERM', '--')
TERM_GRACE_S: Final = 5.0
STDERR_KEEP_BYTES: Final = 64 * 1024
FIRST_LINE_CHARS: Final = 256
POLL_S: Final = 0.5
_READ_BYTES: Final = 64 * 1024


class ChildUnavailableError(RuntimeError):
    """``setpriv`` is missing or the program cannot be started here: the image is wrong, not the input."""


@dataclass(frozen=True)
class RunResult:
    """How a run ended. ``stderr_tail`` is for the job log only; ``first_line`` is the first line the
    child wrote to stdout; ``stdout`` holds at most the ``collect_stdout_bytes`` asked for."""

    returncode: int
    stderr_tail: str
    timed_out: bool
    cancelled: bool
    first_line: str = ''
    stdout: bytes = b''
    stdout_truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.cancelled


def launch_prefix() -> list[str]:
    """``[setpriv, --pdeathsig, TERM, --]``: what goes before the program in a command.

    Raises:
        ChildUnavailableError: ``setpriv`` (util-linux) is not installed.
    """
    launcher = shutil.which('setpriv')
    if launcher is None:
        raise ChildUnavailableError('setpriv (util-linux) is not installed')
    return [launcher, *PDEATHSIG]


def scrubbed_env(names: Iterable[str] = (), prefixes: Iterable[str] = ()) -> dict[str, str]:
    """The environment variables called ``names`` or starting with one of ``prefixes``, nothing else
    (no database, queue or storage setting reaches a process that parses untrusted files)."""
    wanted = [*names, *(n for prefix in prefixes for n in env_names_with_prefix(prefix))]
    return {name: value for name in wanted if (value := env_raw(name)) is not None}


class _Tail:
    """The last ``keep`` bytes of a stream, written by one thread and read by another."""

    def __init__(self, keep: int) -> None:
        self._keep = keep
        self._data = bytearray()
        self._lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            self._data += chunk
            if len(self._data) > self._keep:
                del self._data[: len(self._data) - self._keep]

    def text(self) -> str:
        with self._lock:
            return bytes(self._data).decode('utf-8', errors='replace')


def _drain(stream: IO[bytes], tail: _Tail) -> None:
    fd = stream.fileno()
    while chunk := os.read(fd, _READ_BYTES):
        tail.feed(chunk)


def _stop_group(process: subprocess.Popen[bytes]) -> None:
    """``SIGTERM`` the child's process group, ``SIGKILL`` it after the grace, always reap."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=TERM_GRACE_S)
    # a grandchild that ignored SIGTERM, or a leader that did
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


@dataclass
class _Pumped:
    timed_out: bool = False
    cancelled: bool = False
    first_line: str = ''
    stdout: bytearray = field(default_factory=bytearray)
    stdout_truncated: bool = False


def _keep_stdout(out: _Pumped, chunk: bytes, bound: int) -> None:
    room = bound - len(out.stdout)
    out.stdout += chunk[: max(room, 0)]
    if len(chunk) > room:
        out.stdout_truncated = True


def _pump(
    process: subprocess.Popen[bytes],
    deadline: float,
    on_stdout_line: Callable[[bytes], None] | None,
    cancelled: Callable[[], bool] | None,
    collect_stdout_bytes: int,
    out: _Pumped,
) -> None:
    """Read stdout until the child closes it, a timeout or a cancel; the outcome is in ``out``."""
    assert process.stdout is not None
    fd = process.stdout.fileno()
    pending = b''
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                out.timed_out = True
                return
            if cancelled is not None and cancelled():
                out.cancelled = True
                return
            if not selector.select(min(POLL_S, remaining)):
                continue
            chunk = os.read(fd, _READ_BYTES)
            if not chunk:
                return
            if collect_stdout_bytes:
                _keep_stdout(out, chunk, collect_stdout_bytes)
            *lines, pending = (pending + chunk).split(b'\n')
            pending = pending[-_READ_BYTES:]
            for line in lines:
                if not out.first_line:
                    out.first_line = line.decode('utf-8', errors='replace').strip()[
                        :FIRST_LINE_CHARS
                    ]
                if on_stdout_line is not None:
                    on_stdout_line(line)


def run_command(
    command: list[str],
    *,
    env: dict[str, str],
    timeout_s: float,
    cancelled: Callable[[], bool] | None = None,
    on_stdout_line: Callable[[bytes], None] | None = None,
    collect_stdout_bytes: int = 0,
    stderr_keep_bytes: int = STDERR_KEEP_BYTES,
) -> RunResult:
    """Run ``command`` (already prefixed by :func:`launch_prefix`) and wait at most ``timeout_s``.

    ``on_stdout_line`` gets each stdout line without its newline; ``collect_stdout_bytes`` keeps
    that many stdout bytes in the result (more is read and dropped, and flagged); ``cancelled`` is
    asked at each wake-up, at the latest every :data:`POLL_S`. A timeout, a cancel or any
    exception raised by a callback ends the child's whole process group before this returns.

    Raises:
        ChildUnavailableError: the command cannot be started.
    """
    try:
        process = subprocess.Popen(  # nosec B603  launcher from launch_prefix, no shell, list argv
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
            bufsize=0,
        )
    except OSError as exc:
        raise ChildUnavailableError(f'child could not start: {type(exc).__name__}') from exc
    assert process.stderr is not None
    tail = _Tail(stderr_keep_bytes)
    drain = threading.Thread(target=_drain, args=(process.stderr, tail), daemon=True)
    drain.start()
    deadline = time.monotonic() + timeout_s
    pumped = _Pumped()
    try:
        _pump(process, deadline, on_stdout_line, cancelled, collect_stdout_bytes, pumped)
        if not (pumped.timed_out or pumped.cancelled):
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pumped.timed_out = True
    finally:
        if process.poll() is None or pumped.timed_out or pumped.cancelled:
            _stop_group(process)
        drain.join(timeout=2.0)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()
    return RunResult(
        process.returncode,
        tail.text(),
        pumped.timed_out,
        pumped.cancelled,
        pumped.first_line,
        bytes(pumped.stdout),
        pumped.stdout_truncated,
    )
