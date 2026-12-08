"""The compose project the kit drives: the name guard and bounded commands (lane EK13).

Every docker call is ``docker compose -p <project>`` with an argv list (no shell) and a timeout; the live
project name is refused.
"""

from __future__ import annotations

import re
import shlex
import subprocess  # nosec B404  fixed argv lists, no shell
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from scripts.bench._eval_api import refuse


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

LIVE_PROJECT = 'openprocessor'
PROJECT_PATTERN = re.compile(r'^[a-z0-9][a-z0-9_-]{1,40}$')
COMMAND_TIMEOUT = 300.0
DB_SERVICE = 'postgres'
VALKEY_SERVICE = 'valkey'
_KEY_GLOB = re.compile(r'^[A-Za-z0-9*:/_.-]+$')
DB_SUPERUSER = 'op_super'
DB_NAME = 'openprocessor'
CHUNK_BYTES = 1 << 20
DUMP_TIMEOUT = 1800.0


class StackError(RuntimeError):
    """A command of the project failed or a bounded wait ran out; the message names it."""


@dataclass(frozen=True)
class Result:
    returncode: int
    stdout: str = ''
    stderr: str = ''


class Runner(Protocol):
    def __call__(self, argv: Sequence[str], timeout: float) -> Result: ...


def subprocess_runner(argv: Sequence[str], timeout: float) -> Result:
    try:
        done = subprocess.run(  # nosec B603  fixed argv list, no shell
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise StackError(f'{shlex.join(argv)} ran past {timeout:.0f} s') from exc
    return Result(done.returncode, done.stdout, done.stderr)


class Streamer(Protocol):
    def __call__(self, argv: Sequence[str], timeout: float) -> Iterator[bytes]: ...


def subprocess_chunks(argv: Sequence[str], timeout: float) -> Iterator[bytes]:
    """The stdout of ``argv`` in chunks, never held whole; the process is killed at ``timeout``."""
    proc = subprocess.Popen(  # nosec B603  fixed argv list, no shell
        list(argv), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    try:
        assert proc.stdout is not None
        while chunk := proc.stdout.read(CHUNK_BYTES):
            yield chunk
    finally:
        expired = timer.finished.is_set()
        timer.cancel()
        proc.kill()
        proc.wait()
    if expired:
        raise StackError(f'{shlex.join(argv)} ran past {timeout:.0f} s')
    if proc.returncode != 0:
        raise StackError(f'{shlex.join(argv)} exited {proc.returncode}')


def count_in_chunks(chunks: Iterable[bytes], needles: Sequence[str]) -> int:
    """How often any needle occurs in the stream; memory is one chunk plus the longest needle."""
    wanted = [n.encode() for n in needles if n]
    keep = max((len(n) for n in wanted), default=1) - 1

    def count(data: bytes) -> int:
        return sum(data.count(n) for n in wanted)

    hits, tail = 0, b''
    for chunk in chunks:
        window = tail + chunk
        hits += count(window) - count(tail)  # a match inside the old tail was counted last round
        tail = window[max(0, len(window) - keep) :] if keep else b''
    return hits


def lit(value: str | int) -> str:
    """A SQL literal: an integer as it is, text in single quotes with the quotes doubled."""
    if isinstance(value, int):
        return str(value)
    return "'" + value.replace("'", "''") + "'"


class Stack:
    def __init__(
        self,
        project: str,
        install_dir: Path,
        work: Path,
        runner: Runner = subprocess_runner,
        streamer: Streamer = subprocess_chunks,
    ) -> None:
        if project.lower() == LIVE_PROJECT:
            refuse(f'--compose-project {project!r} is the live stack: the kit never touches it')
        if not PROJECT_PATTERN.match(project):
            refuse(f'--compose-project {project!r} is not a plain project name')
        self.project = project
        self.install_dir = install_dir
        self.work = work
        self.run = runner
        self.stream = streamer

    def compose_argv(self, *args: str) -> list[str]:
        return ['docker', 'compose', '-p', self.project, *args]

    def compose(self, *args: str, timeout: float = COMMAND_TIMEOUT, check: bool = True) -> Result:
        argv = self.compose_argv(*args)
        out = self.run(argv, timeout)
        if check and out.returncode != 0:
            raise StackError(
                f'{shlex.join(argv)} exited {out.returncode}: {out.stderr.strip()[:300]}'
            )
        return out

    def exec(
        self, service: str, *argv: str, index: int = 1, timeout: float = COMMAND_TIMEOUT
    ) -> Result:
        return self.compose('exec', '-T', '--index', str(index), service, *argv, timeout=timeout)

    def psql(self, sql: str) -> list[list[str]]:
        """Rows of ``sql`` as the superuser over the container's socket (tab separated, no header)."""
        out = self.exec(
            DB_SERVICE, 'psql', '-U', DB_SUPERUSER, '-d', DB_NAME, '-X', '-A', '-t', '-F', '\t',
            '-v', 'ON_ERROR_STOP=1', '-c', sql,
        )  # fmt: skip
        return [line.split('\t') for line in out.stdout.splitlines() if line]

    def dump_hits(self, secrets: Sequence[str], timeout: float = DUMP_TIMEOUT) -> int:
        """How often any of ``secrets`` appears in a ``pg_dump`` of the database, searched as the dump streams."""
        argv = self.compose_argv(
            'exec', '-T', DB_SERVICE, 'pg_dump', '-U', DB_SUPERUSER, '-d', DB_NAME
        )
        return count_in_chunks(self.stream(argv, timeout), secrets)

    def service_healthy(self, service: str) -> bool:
        out = self.compose('ps', '--format', '{{.Health}}', service, check=False)
        return out.stdout.strip() == 'healthy'

    def start_and_wait(
        self, service: str, seconds: float = 120.0, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        """Start ``service`` and wait, bounded, for its health check."""
        self.compose('start', service)
        deadline = time.monotonic() + seconds
        while not self.service_healthy(service):
            if time.monotonic() >= deadline:
                raise StackError(f'{service} not healthy within {seconds:.0f} s')
            sleep(1.0)

    def psql_raw(self, sql: str) -> Result:
        """The raw result of ``psql -c`` (a refused statement is an answer here, not an error)."""
        return self.compose(
            'exec', '-T', DB_SERVICE, 'psql', '-U', DB_SUPERUSER, '-d', DB_NAME, '-X', '-v', 'ON_ERROR_STOP=1', '-c', sql,
            check=False,
        )  # fmt: skip

    def valkey_forget(self, pattern: str) -> int:
        """Delete the keys of the queue store that match ``pattern`` (a glob); how many. The rate limiter keeps
        its windows there, so this is what the passing of a window looks like without the wait."""
        if not _KEY_GLOB.match(pattern):
            raise StackError(f'{pattern!r} is not a plain key glob')
        script = (
            'export REDISCLI_AUTH="$(cat /run/secrets/op_valkey/password)"; n=0; '
            'for k in $(valkey-cli --scan --pattern "$1"); do valkey-cli DEL "$k" >/dev/null; n=$((n+1)); done; echo $n'
        )
        out = self.exec(VALKEY_SERVICE, 'sh', '-c', script, 'sh', pattern)
        return int(out.stdout.strip() or 0)

    def logs(self, service: str) -> str:
        return self.compose('logs', '--no-color', service, check=False, timeout=600.0).stdout

    def query(self, template: str, **params: str | int) -> list[list[str]]:
        """``psql`` rows of a template whose ``{name}`` slots take quoted literals (never a raw value)."""
        return self.psql(template.format(**{k: lit(v) for k, v in params.items()}))

    def cli(self, *args: str) -> Result:
        argv = [
            'env',
            f'COMPOSE_PROJECT_NAME={self.project}',
            str(self.install_dir / 'openprocessor'),
            *args,
        ]
        out = self.run(argv, COMMAND_TIMEOUT)
        if out.returncode != 0:
            raise StackError(f'./openprocessor {shlex.join(args)} exited {out.returncode}')
        return out
