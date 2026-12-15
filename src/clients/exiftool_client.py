"""Write GPS-free copies of photos with ExifTool, one long-lived process per worker.

The capture read moved to the Rust front (``POST /internal/photo-path/v1/capture``); what stays in
Python is the export's lossless GPS strip (:meth:`ExifToolClient.strip_gps`).

``exiftool`` is Phil Harvey's reference metadata tool (https://exiftool.org/); it is driven
through PyExifTool (https://sylikc.github.io/pyexiftool/), whose ``ExifToolHelper`` keeps one
``exiftool -stay_open True -@ -`` process and sends it batches of arguments, the documented way to
avoid paying the Perl start-up cost per file. The process starts on the first strip, is shared by
every thread of the worker (a lock serialises the pipe, not any shared state between workers), and
is restarted after a failure.

The process is started without ``preexec_fn`` (:class:`_ExifToolHelper`). PyExifTool passes
``preexec_fn`` to ``subprocess.Popen`` to arm the parent-death signal, and the Python
documentation (https://docs.python.org/3/library/subprocess.html, ``preexec_fn``) warns it "is NOT
SAFE to use in the presence of threads" and forces a real ``fork()``; gRPC does not support
``fork()`` while its threads have calls in flight (gRPC Python fork support,
https://github.com/grpc/grpc/blob/master/doc/fork_support.md). Without it, ``Popen`` uses
``vfork()`` on Linux "when it is safe to do so" (same page, "Disable use of posix_spawn()"),
which runs no fork handlers. The parent-death signal comes from ``setpriv --pdeathsig TERM``
(util-linux, setpriv(1)), which sets it and executes ExifTool in place; it is needed because
ExifTool does not exit when its standard input closes.

Failures are typed: :class:`ExifToolError` means the strip failed (binary missing, process died,
non-zero exit). Messages and log records name the exception type only: PyExifTool's own exception
text embeds ExifTool's output, which can hold a coordinate.
"""

from __future__ import annotations

import contextlib
import functools
import os
import shutil
import subprocess
import threading
import warnings
from pathlib import Path
from typing import Final

from exiftool import ExifToolHelper
from exiftool.exceptions import ExifToolException, ExifToolVersionError


#: The process ExifTool runs under: it sets the parent-death signal, then executes ExifTool in
#: place (``setpriv --pdeathsig <signal> <program>``, setpriv(1): "set or clear parent death
#: signal"), so the signal arrives when the thread that started the process ends.
_PDEATHSIG: Final = ('setpriv', '--pdeathsig', 'TERM', '--')


class _ExifToolHelper(ExifToolHelper):
    """PyExifTool's helper with its own process start: no ``preexec_fn`` (see the module doc).

    PyExifTool 0.5.6 (the newest release) has no switch for the ``preexec_fn`` its ``run`` passes;
    this ``run`` is that method's body with the same arguments, the same start-up check and the
    same exceptions, minus the hook. ``tests/curation/test_exiftool_spawn.py`` runs it against
    the real ExifTool, so a PyExifTool change that breaks the pieces it reads fails there."""

    def run(self) -> None:
        if self.running:
            warnings.warn('ExifTool already running; doing nothing.', UserWarning, stacklevel=2)
            return
        launcher = shutil.which(_PDEATHSIG[0])
        if launcher is None:
            msg = f'{_PDEATHSIG[0]} (util-linux) is not installed'
            raise FileNotFoundError(msg)
        argv = [launcher, *_PDEATHSIG[1:], str(self._executable), '-stay_open', 'True', '-@', '-']
        if self._common_args:
            argv += ['-common_args', *self._common_args]
        process = subprocess.Popen(  # nosec B603  fixed argv, no shell
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self._process = process
        if process.poll() is not None:
            self._process = None  # type: ignore[assignment]  # PyExifTool types _process as always set; its own run clears it the same way
            msg = 'exiftool did not execute successfully'
            raise RuntimeError(msg)
        self._running = True
        try:
            self._parse_ver()  # answers or raises: proves the process is ExifTool 12.15+
        except ValueError as exc:
            self.terminate()
            msg = 'exiftool did not answer its version: is it ExifTool 12.15 or newer?'
            raise ExifToolVersionError(msg) from exc


class ExifToolError(RuntimeError):
    """The ExifTool process could not read the file (an outage, not a property of the file)."""


def _unreadable_fd() -> int:
    """A descriptor ``select`` reports ready and ``os.read`` refuses (a write-only handle)."""
    return os.open(os.devnull, os.O_WRONLY)


def _kill(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process and make any thread blocked reading its pipes fail instead of spinning."""
    with contextlib.suppress(OSError):
        proc.kill()
    for pipe in (proc.stdout, proc.stderr):
        if pipe is None:
            continue
        fd = _unreadable_fd()
        try:
            os.dup2(fd, pipe.fileno())
        except (OSError, ValueError):
            pass
        finally:
            os.close(fd)


def _discard(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    _kill(proc)
    with contextlib.suppress(OSError, ValueError, TimeoutError):
        proc.wait(timeout=5)
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(OSError, ValueError):
                pipe.close()


class ExifToolClient:
    """One shared ``-stay_open`` ExifTool process that writes GPS-free copies."""

    def __init__(self, *, executable: str | None = None):
        self._executable = executable
        self._lock = threading.Lock()
        self._helper: ExifToolHelper | None = None

    def _process(self) -> subprocess.Popen[bytes] | None:
        # PyExifTool exposes no handle on its subprocess; a reset needs it to kill a broken one.
        return getattr(self._helper, '_process', None)

    def _reset(self) -> None:
        proc = self._process()
        self._helper = None
        _discard(proc)

    def _start(self) -> ExifToolHelper:
        # -n: numeric values, GPS as signed decimals; -G: group-prefixed keys. The same two
        # arguments PyExifTool's default common_args carry, spelled out because the parser reads
        # those key names (https://exiftool.org/exiftool_pod.html).
        helper = _ExifToolHelper(
            executable=self._executable, common_args=['-G', '-n'], check_execute=False
        )
        self._helper = helper
        helper.run()
        return helper

    def strip_gps(self, src: str | Path, dest: str | Path) -> None:
        """Write ``dest`` as ``src`` without any GPS tag, losslessly (no re-encode; every other
        tag is kept): the bytes are copied to ``dest``, then ``exiftool -GPS*= -overwrite_original
        dest`` edits the copy in place. ``-o`` is not used: ExifTool cannot write ``-o`` output
        for a source whose name has no extension (a kept original is ``<sha256>``). ``-GPS*=``
        also removes the XMP copy of the position that ``-gps:all=`` leaves
        (https://exiftool.org/exiftool_pod.html, "-TAG=").
        ``dest`` must not exist and needs the extension of the picture's type. Raises
        :class:`ExifToolError` when the strip did not succeed; a ``dest`` this call wrote is then
        removed, never left holding the position."""
        with self._lock:
            try:
                with Path(src).open('rb') as source, Path(dest).open('xb') as target:
                    shutil.copyfileobj(source, target)
            except OSError as exc:
                msg = f'exiftool GPS strip failed ({type(exc).__name__})'
                raise ExifToolError(msg) from exc
            try:
                helper = self._helper or self._start()
                helper.execute('-GPS*=', '-overwrite_original', str(dest))
            except (ExifToolException, OSError, ValueError, RuntimeError) as exc:
                self._reset()
                Path(dest).unlink(missing_ok=True)
                msg = f'exiftool GPS strip failed ({type(exc).__name__})'
                raise ExifToolError(msg) from exc
            if helper.last_status:
                Path(dest).unlink(missing_ok=True)
                msg = f'exiftool GPS strip failed (exit {helper.last_status})'
                raise ExifToolError(msg)

    def close(self) -> None:
        with self._lock:
            helper, proc = self._helper, self._process()
            self._helper = None
            if helper is not None and helper.running:
                with contextlib.suppress(ExifToolException, OSError):
                    helper.terminate(timeout=5)
            _discard(proc)


@functools.cache
def get_exiftool_client() -> ExifToolClient:
    """The process-wide client: one ExifTool process per worker process, started on first strip."""
    return ExifToolClient()


def _forget_inherited_process() -> None:
    """In a forked child: the parent's ExifTool pipes are not ours. Mark the inherited helper as
    not running, so its destructor never tells the parent's process to exit, and start fresh."""
    if get_exiftool_client.cache_info().currsize:
        helper = get_exiftool_client()._helper
        if helper is not None:
            helper._flag_running_false()
        get_exiftool_client.cache_clear()


os.register_at_fork(after_in_child=_forget_inherited_process)


__all__ = [
    'ExifToolClient',
    'ExifToolError',
    'get_exiftool_client',
]
