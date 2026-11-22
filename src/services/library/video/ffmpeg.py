"""The one way the product runs ffmpeg: hardened, bounded, and killed with its job.

ffmpeg reads untrusted files (a library folder holds whatever the person put there) in a container
that holds the database and queue secrets, so every run goes through this module:

* :func:`input_args` is the only builder of an input. It forces the ``mov`` demuxer family with
  ``-f`` and allows only the ``file`` protocol with ``-protocol_whitelist`` (ffmpeg-protocols,
  "Protocol Options"; ffmpeg-formats, "mov": ``enable_drefs`` is off by default and never set), so a
  text file saved as ``x.mp4`` is not read by the ``hls`` or ``concat`` demuxer, which would open the
  ``http://`` and ``file://`` URLs it names.
* :func:`run` starts ffmpeg under ``setpriv --pdeathsig TERM`` (the pattern of
  ``src/clients/exiftool_client.py``) in its own session, so a Celery hard limit or a ``SIGKILL`` of
  the pool process takes the child with it (Python ``subprocess``: ``start_new_session`` runs
  ``setsid`` in the child, and the whole group can then be signalled with ``os.killpg``). The child
  gets a scrubbed environment and no standard input. Its stdout (``-progress pipe:1``) is read in the
  calling thread; its stderr is drained by a daemon thread into a bounded buffer, so neither pipe can
  fill and block the child (the deadlock the ``subprocess`` docs warn about for ``wait``).
* ffmpeg's stderr names server paths: it is returned to the caller for the job log and never served;
  what is served is a :data:`FailureReason` from :func:`classify`.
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
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING, Final, Literal

from src.config.env import env_names_with_prefix, env_raw


if TYPE_CHECKING:
    from pathlib import Path


FFMPEG: Final = '/opt/ffmpeg/ffmpeg'
#: ``setpriv`` sets the parent-death signal, then executes ffmpeg in place (setpriv(1)).
PDEATHSIG: Final = ('--pdeathsig', 'TERM', '--')
BASE_FLAGS: Final = ('-nostdin', '-hide_banner', '-loglevel', 'error', '-progress', 'pipe:1')
#: ``mov`` is the demuxer of the family ``mov,mp4,m4a,3gp,3g2,mj2``: every stored container reads with it.
INPUT_FORMAT: Final = 'mov'
PROTOCOL_WHITELIST: Final = 'file'

TERM_GRACE_S: Final = 5.0
STDERR_KEEP_BYTES: Final = 64 * 1024
FIRST_LINE_CHARS: Final = 256
POLL_S: Final = 0.5
_READ_BYTES: Final = 64 * 1024
_ENV_PREFIXES: Final = ('NVIDIA_', 'CUDA_')
_ENV_NAMES: Final = ('PATH', 'LD_LIBRARY_PATH')

FailureReason = Literal[
    'source_unreadable',
    'unsupported_input',
    'out_of_space',
    'timeout',
    'encoder_unavailable',
    'cancelled',
]

# ffmpeg's own words, matched only to choose a reason: the text itself is never served.
_OUT_OF_SPACE = ('No space left on device', 'Disk quota exceeded')
_ENCODER = (
    'Unknown encoder',
    'No NVENC capable devices found',
    'OpenEncodeSessionEx failed',
    'Cannot load libcuda',
    'Cannot load libnvcuvid',
    'Failed to initialise CUDA',
    'CUDA_ERROR_NO_DEVICE',
    'Error while opening encoder',
    'Encoder not found',
)
_UNREADABLE = (
    'No such file or directory',
    'Permission denied',
    'Input/output error',
    'Is a directory',
    'Stale file handle',
)


class FfmpegUnavailableError(RuntimeError):
    """ffmpeg or ``setpriv`` cannot be executed here: the media image is wrong, not the file."""


class InputRefusedError(ValueError):
    """The input cannot be built into a safe argv; ``reason`` is the failure to store."""

    reason: FailureReason = 'unsupported_input'


@dataclass(frozen=True)
class RunResult:
    """How a run ended. ``stderr_tail`` is for the job log only; ``first_line`` is the first line
    ffmpeg wrote to stdout (the version line of ``-version``)."""

    returncode: int
    stderr_tail: str
    timed_out: bool
    cancelled: bool
    first_line: str = ''

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.cancelled


def input_args(container: str | None, src: Path) -> list[str]:
    """``-protocol_whitelist file -f mov -i <src>``: the only way an argv names an input.

    Raises:
        InputRefusedError: ``container`` is null (the scan could not read the file as a video) or
            ``src`` is not an absolute path (a relative one could read as an option or a protocol).
    """
    if not container:
        raise InputRefusedError('the scan stored no container for this video')
    if not src.is_absolute():
        raise InputRefusedError('the input must be an absolute path')
    return ['-protocol_whitelist', PROTOCOL_WHITELIST, '-f', INPUT_FORMAT, '-i', str(src)]


def command_line(argv: list[str]) -> list[str]:
    """The whole command of a run: ``setpriv --pdeathsig TERM -- ffmpeg <base flags> <argv>``.

    Raises:
        FfmpegUnavailableError: ``setpriv`` is not installed or ffmpeg is not executable.
    """
    launcher = shutil.which('setpriv')
    if launcher is None:
        raise FfmpegUnavailableError('setpriv (util-linux) is not installed')
    if not os.access(FFMPEG, os.X_OK):
        raise FfmpegUnavailableError('ffmpeg is not installed in this image')
    return [launcher, *PDEATHSIG, FFMPEG, *BASE_FLAGS, *argv]


def child_env() -> dict[str, str]:
    """The child's environment: ``PATH``, ``LD_LIBRARY_PATH`` and the GPU variables, nothing else
    (no database, queue or storage setting reaches a process that parses untrusted files)."""
    names = [*_ENV_NAMES, *(n for prefix in _ENV_PREFIXES for n in env_names_with_prefix(prefix))]
    return {name: value for name in names if (value := env_raw(name)) is not None}


class _Tail:
    """The last :data:`STDERR_KEEP_BYTES` of a stream, written by one thread and read by another."""

    def __init__(self) -> None:
        self._data = bytearray()
        self._lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            self._data += chunk
            if len(self._data) > STDERR_KEEP_BYTES:
                del self._data[: len(self._data) - STDERR_KEEP_BYTES]

    def text(self) -> str:
        with self._lock:
            return bytes(self._data).decode('utf-8', errors='replace')


def _drain(stream: IO[bytes], tail: _Tail) -> None:
    fd = stream.fileno()
    while chunk := os.read(fd, _READ_BYTES):
        tail.feed(chunk)


def _progress_seconds(line: bytes) -> float | None:
    """``out_time_us=<n>`` of ffmpeg's ``-progress`` output as seconds; other lines are ignored."""
    key, _, value = line.strip().partition(b'=')
    if key != b'out_time_us':
        return None
    try:
        microseconds = int(value)
    except ValueError:  # "N/A" before the first frame
        return None
    return microseconds / 1_000_000 if microseconds >= 0 else None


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


def _pump(
    process: subprocess.Popen[bytes],
    deadline: float,
    on_progress: Callable[[float], None] | None,
    cancelled: Callable[[], bool] | None,
    out: _Pumped,
) -> None:
    """Read progress until the child closes stdout, a timeout or a cancel; the outcome is in ``out``."""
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
            *lines, pending = (pending + chunk).split(b'\n')
            pending = pending[-_READ_BYTES:]
            for line in lines:
                if not out.first_line:
                    out.first_line = line.decode('utf-8', errors='replace').strip()[
                        :FIRST_LINE_CHARS
                    ]
                seconds = _progress_seconds(line)
                if seconds is not None and on_progress is not None:
                    on_progress(seconds)


def run(
    argv: list[str],
    *,
    timeout_s: float,
    on_progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RunResult:
    """Run ffmpeg with ``argv`` and wait at most ``timeout_s`` seconds.

    ``on_progress`` gets the encoded seconds at each progress line; ``cancelled`` is asked at each
    wake-up (at the latest every :data:`POLL_S`). A timeout, a cancel or any exception raised by a
    callback ends the child's whole process group before this returns.

    Raises:
        FfmpegUnavailableError: ffmpeg or ``setpriv`` cannot be executed.
    """
    command = command_line(argv)
    try:
        process = subprocess.Popen(  # nosec B603  fixed launcher, no shell, list argv
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env(),
            start_new_session=True,
            bufsize=0,
        )
    except OSError as exc:
        raise FfmpegUnavailableError(f'ffmpeg could not start: {type(exc).__name__}') from exc
    assert process.stderr is not None
    tail = _Tail()
    drain = threading.Thread(target=_drain, args=(process.stderr, tail), daemon=True)
    drain.start()
    deadline = time.monotonic() + timeout_s
    pumped = _Pumped()
    try:
        _pump(process, deadline, on_progress, cancelled, pumped)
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
        process.returncode, tail.text(), pumped.timed_out, pumped.cancelled, pumped.first_line
    )


def classify(returncode: int, stderr_tail: str, timed_out: bool, cancelled: bool) -> FailureReason:
    """The closed failure reason of a run that did not succeed (ffmpeg's text is only matched).

    Raises:
        ValueError: the run succeeded.
    """
    if cancelled:
        return 'cancelled'
    if timed_out:
        return 'timeout'
    if returncode == 0:
        raise ValueError('a run that succeeded has no failure reason')
    if any(marker in stderr_tail for marker in _OUT_OF_SPACE):
        return 'out_of_space'
    if any(marker in stderr_tail for marker in _ENCODER):
        return 'encoder_unavailable'
    if any(marker in stderr_tail for marker in _UNREADABLE):
        return 'source_unreadable'
    return 'unsupported_input'
