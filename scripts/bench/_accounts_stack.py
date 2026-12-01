"""The compose project the kit drives: the name guard and bounded commands (lane EK13).

Every docker call is ``docker compose -p <project>`` with an argv list (no shell) and a timeout; the live
project name is refused.
"""

from __future__ import annotations

import re
import shlex
import subprocess  # nosec B404  fixed argv lists, no shell
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from scripts.bench._eval_api import refuse


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

LIVE_PROJECT = 'openprocessor'
PROJECT_PATTERN = re.compile(r'^[a-z0-9][a-z0-9_-]{1,40}$')
COMMAND_TIMEOUT = 300.0
DB_SERVICE = 'postgres'
DB_SUPERUSER = 'op_super'
DB_NAME = 'openprocessor'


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


def lit(value: str | int) -> str:
    """A SQL literal: an integer as it is, text in single quotes with the quotes doubled."""
    if isinstance(value, int):
        return str(value)
    return "'" + value.replace("'", "''") + "'"


class Stack:
    def __init__(
        self, project: str, install_dir: Path, work: Path, runner: Runner = subprocess_runner
    ) -> None:
        if project.lower() == LIVE_PROJECT:
            refuse(f'--compose-project {project!r} is the live stack: the kit never touches it')
        if not PROJECT_PATTERN.match(project):
            refuse(f'--compose-project {project!r} is not a plain project name')
        self.project = project
        self.install_dir = install_dir
        self.work = work
        self.run = runner

    def compose(self, *args: str, timeout: float = COMMAND_TIMEOUT, check: bool = True) -> Result:
        argv = ['docker', 'compose', '-p', self.project, *args]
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
