"""The compose project the kit drives: the name guard, bounded commands and polls, restic and psql inside it (lane EK11).

Every docker call goes through ``docker compose -p <project>`` (or ``docker`` with a container id the project
gave): no shell, a timeout on every call, and a project the kit did not start is refused.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess  # nosec B404  fixed argv lists, no shell
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from scripts.bench._eval_api import refuse
from scripts.bench.backup_eval_rows import wire


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

LIVE_PROJECT = 'openprocessor'  # the default compose project name: the live stack, never touched
PROJECT_PATTERN = re.compile(r'^[a-z0-9][a-z0-9_-]{1,40}$')
MARKER_NAME = 'compose_project'
COMMAND_TIMEOUT = 300.0
POLL_SECONDS = 1.0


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
    """Run ``argv`` with no shell and a timeout; a timeout is a ``StackError``."""
    try:
        done = subprocess.run(  # nosec B603  fixed argv list, no shell
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise StackError(f'{shlex.join(argv)} ran past {timeout:.0f} s') from exc
    return Result(done.returncode, done.stdout, done.stderr)


class Clock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class RealClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def poll[T](
    clock: Clock,
    probe: Callable[[], T | None],
    seconds: float,
    what: str,
    interval: float = POLL_SECONDS,
) -> T:
    """Call ``probe`` until it answers something other than ``None``; a wait past ``seconds`` is a ``StackError``."""
    deadline = clock.monotonic() + seconds
    while True:
        found = probe()
        if found is not None:
            return found
        if clock.monotonic() >= deadline:
            raise StackError(f'{what} did not happen within {seconds:.0f} s')
        clock.sleep(interval)


def check_project_name(name: str) -> None:
    """Refuse the live stack's name and any name that is not a plain compose project name."""
    if name.lower() == LIVE_PROJECT:
        refuse(f'--compose-project {name!r} is the live stack: the kit never touches it')
    if not PROJECT_PATTERN.match(name):
        refuse(
            f'--compose-project {name!r} is not a plain project name ({PROJECT_PATTERN.pattern})'
        )


@dataclass(frozen=True)
class TargetSpec:
    """How restic reaches one target from inside ``backup-worker`` (the gate runbook writes ``targets.json``)."""

    repository: str
    password_file: str
    env: Mapping[str, str] = field(default_factory=dict)

    def restic_env(self) -> dict[str, str]:
        return {
            'RESTIC_REPOSITORY': self.repository,
            'RESTIC_PASSWORD_FILE': self.password_file,
            **self.env,
        }


def read_targets(path: Path) -> tuple[dict[str, TargetSpec], dict[str, Any]]:
    """``{name: TargetSpec}`` and the rest of the file (``bad_targets``, ``full_mount``) from the runbook's JSON."""
    if not path.is_file():
        refuse(f'the targets file {path} is missing: the gate runbook writes it (targets.json)')
    raw = json.loads(path.read_text())
    specs = {}
    for name, body in raw.get('targets', {}).items():
        missing = {'repository', 'password_file'} - set(body)
        if missing:
            refuse(f'target {name!r} in {path} lacks {sorted(missing)}')
        specs[name] = TargetSpec(body['repository'], body['password_file'], body.get('env', {}))
    return specs, {k: v for k, v in raw.items() if k != 'targets'}


class Stack:
    """One compose project, started by the kit or claimed by the operator, driven only by ``docker compose -p``."""

    def __init__(
        self,
        project: str,
        install_dir: Path,
        marker_dir: Path,
        runner: Runner = subprocess_runner,
        clock: Clock | None = None,
    ) -> None:
        check_project_name(project)
        self.project = project
        self.install_dir = install_dir
        self.marker = marker_dir / MARKER_NAME
        self.run = runner
        self.clock: Clock = clock or RealClock()
        self._pinned: dict[str, str] = {}

    # --- ownership ------------------------------------------------------------------------------------------
    def containers(self) -> list[str]:
        """Container ids of this project (``docker ps`` filtered by the compose label)."""
        out = self.run(
            [
                'docker',
                'ps',
                '-a',
                '-q',
                '--filter',
                f'label=com.docker.compose.project={self.project}',
            ],
            COMMAND_TIMEOUT,
        )
        return out.stdout.split()

    def mark(self) -> None:
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        self.marker.write_text(self.project)

    def ensure_owned(self, claim: bool) -> None:
        """Refuse a project that runs and that the kit did not start, unless the operator claims it."""
        if not self.containers():
            return
        if claim:
            self.mark()
        elif not (self.marker.is_file() and self.marker.read_text() == self.project):
            refuse(
                f'compose project {self.project!r} runs and this kit did not start it: pass --claim '
                'when the gate runbook started it for this run'
            )

    # --- commands -------------------------------------------------------------------------------------------
    def compose(self, *args: str, timeout: float = COMMAND_TIMEOUT, check: bool = True) -> Result:
        argv = ['docker', 'compose', '-p', self.project, *args]
        out = self.run(argv, timeout)
        if check and out.returncode != 0:
            raise StackError(
                f'{shlex.join(argv)} exited {out.returncode}: {out.stderr.strip()[:500]}'
            )
        return out

    def exec(
        self, service: str, *argv: str, env: Mapping[str, str] | None = None, timeout: float = COMMAND_TIMEOUT,
        check: bool = True,
    ) -> Result:  # fmt: skip
        flags = [f for k, v in (env or {}).items() for f in ('-e', f'{k}={v}')]
        container = self._pinned.get(service)
        if container is None:
            return self.compose('exec', '-T', *flags, service, *argv, timeout=timeout, check=check)
        # a pinned service is reached by ``docker exec`` on its container id: the same command without
        # ``docker compose``'s own start-up, which is most of a call's time
        full = ['docker', 'exec', *flags, container, *argv]
        out = self.run(full, timeout)
        if check and out.returncode != 0:
            raise StackError(
                f'{shlex.join(full)} exited {out.returncode}: {out.stderr.strip()[:500]}'
            )
        return out

    @contextmanager
    def pinned(self, *services: str) -> Iterator[None]:
        """Inside the block ``exec`` (and so ``psql`` and ``read_maintenance_file``) reaches each of ``services`` by
        its container id, looked up once; a service that restarts keeps its id, so a kill and start stay pinned."""
        ids = {}
        for service in services:
            found = self.compose('ps', '-q', service).stdout.split()
            if len(found) != 1:
                raise StackError(f'expected one {service} container, found {len(found)}')
            ids[service] = found[0]
        self._pinned = ids
        try:
            yield
        finally:
            self._pinned = {}

    def psql(self, sql: str, database: str = wire.DB_NAME) -> list[list[str]]:
        """Rows of ``sql`` as the superuser over the container's local socket (tab separated, no header)."""
        out = self.exec(
            wire.DB_SERVICE, 'psql', '-U', wire.DB_SUPERUSER, '-d', database, '-X', '-A', '-t', '-F', '\t',
            '-v', 'ON_ERROR_STOP=1', '-c', sql,
        )  # fmt: skip
        return [line.split('\t') for line in out.stdout.splitlines() if line]

    def restic(
        self, target: TargetSpec, *args: str, timeout: float = COMMAND_TIMEOUT, check: bool = True
    ) -> Result:
        """``restic`` inside ``backup-worker`` against ``target`` (the binary is in that image, not on the host)."""
        return self.exec(
            wire.WORKER_SERVICE,
            'restic',
            *args,
            env=target.restic_env(),
            timeout=timeout,
            check=check,
        )

    def restic_shell(
        self, target: TargetSpec, script: str, timeout: float = COMMAND_TIMEOUT
    ) -> Result:
        """A ``sh -c`` pipeline inside ``backup-worker`` with ``target``'s restic variables set."""
        return self.exec(
            wire.WORKER_SERVICE, 'sh', '-c', script, env=target.restic_env(), timeout=timeout
        )

    def cli(self, *args: str, timeout: float = COMMAND_TIMEOUT) -> Result:
        """The install's management command for this project (``./openprocessor <args>``)."""
        argv = [
            'env',
            f'COMPOSE_PROJECT_NAME={self.project}',
            str(self.install_dir / 'openprocessor'),
            *args,
        ]
        out = self.run(argv, timeout)
        if out.returncode != 0:
            raise StackError(
                f'./openprocessor {shlex.join(args)} exited {out.returncode}: {out.stderr.strip()[:500]}'
            )
        return out

    def backup_cli(self, *args: str, timeout: float = COMMAND_TIMEOUT) -> Result:
        """``python -m scripts.backup.cli <args>`` in a one-off ``backup-worker`` container, as the install's own
        ``./openprocessor backup`` runs it: the way to name a place whose secret files are already in the install."""
        return self.compose(
            'run', '--rm', '-T', wire.WORKER_SERVICE, *wire.BACKUP_CLI, *args, timeout=timeout
        )

    def down_with_volumes(self) -> None:
        self.compose('down', '-v', '--remove-orphans')
        if self.marker.exists():
            self.marker.unlink()

    def up(self) -> None:
        self.compose('up', '-d', '--wait', timeout=1800.0)
        self.mark()

    def worker_container(self) -> str:
        if wire.WORKER_SERVICE in self._pinned:
            return self._pinned[wire.WORKER_SERVICE]
        ids = self.compose('ps', '-q', wire.WORKER_SERVICE).stdout.split()
        if len(ids) != 1:
            raise StackError(f'expected one {wire.WORKER_SERVICE} container, found {len(ids)}')
        return ids[0]

    def kill_worker(self) -> None:
        """``docker kill`` of the worker by container id (never by name), then ``compose start`` of it."""
        container = self.worker_container()
        out = self.run(['docker', 'kill', container], COMMAND_TIMEOUT)
        if out.returncode != 0:
            raise StackError(
                f'docker kill {container} exited {out.returncode}: {out.stderr.strip()[:300]}'
            )
        self.compose('start', wire.WORKER_SERVICE)

    def read_maintenance_file(self) -> dict[str, Any] | None:
        """The parsed ``maintenance/state.json`` (read through ``compose exec``), or ``None`` when it is absent."""
        out = self.exec(
            wire.WORKER_SERVICE,
            'sh',
            '-c',
            f'cat {shlex.quote(wire.STATE_FILE)} 2>/dev/null || true',
        )
        text = out.stdout.strip()
        return None if not text else dict(json.loads(text))
