"""The running stack as the kit reaches it: ExifTool and Mailpit through ``docker compose exec`` (lane EK15).

``op_media``'s pool is not reachable from a script and Mailpit publishes no port, so both run inside the api
container of the harness project (``docker compose -p <name> -f ... exec -T api ...``): the kit reads no database
and opens no picture in Python.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from typing import Any, Protocol


EXEC_TIMEOUT_S = 120
MAILPIT_URL = 'http://mailpit:8025'
EXIFTOOL_ARGS = (
    'exiftool',
    '-j',
    '-G0',
    '-n',
    '-a',
    '-u',
    '-',
)  # JSON, group 0 names, numeric, duplicates, unknown, stdin


class Runner(Protocol):
    def __call__(self, argv: list[str], stdin: bytes | None, timeout: float) -> bytes: ...


def run_process(argv: list[str], stdin: bytes | None, timeout: float) -> bytes:
    done = subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout, check=False)  # nosec B603  fixed argv
    if done.returncode != 0:
        raise RuntimeError(
            f'{argv[-1]} exited {done.returncode}: {done.stderr[-200:].decode("utf-8", "replace")}'
        )
    return done.stdout


@dataclass
class Stack:
    project: str
    files: list[str] = field(default_factory=list)
    service: str = 'api'
    runner: Runner = run_process

    def _compose(self) -> list[str]:
        out = ['docker', 'compose', '-p', self.project]
        for f in self.files:
            out += ['-f', f]
        return out

    def host(self, *argv: str, timeout: float = EXEC_TIMEOUT_S) -> bytes:
        """A compose command of the project itself (``stop valkey``, ``up -d --wait valkey``), not inside a container."""
        return self.runner([*self._compose(), *argv], None, timeout)

    def exec(
        self, *argv: str, stdin: bytes | None = None, timeout: float = EXEC_TIMEOUT_S
    ) -> bytes:
        return self.runner([*self._compose(), 'exec', '-T', self.service, *argv], stdin, timeout)

    def exiftool(self, data: bytes) -> dict[str, Any]:
        """The tags of one file's bytes as ``{'Group:Name': value}`` (ExifTool's own JSON, read back, never parsed here)."""
        rows = json.loads(self.exec(*EXIFTOOL_ARGS, stdin=data))
        return {k: v for k, v in rows[0].items() if k != 'SourceFile'}

    def mailpit(self, method: str, path: str, body: Any = None) -> Any:
        argv = ['curl', '-sS', '-m', '20', '-X', method, '-H', 'Content-Type: application/json']
        payload = None if body is None else json.dumps(body).encode()
        if payload is not None:
            argv += ['--data-binary', '@-']
        raw = self.exec(*argv, f'{MAILPIT_URL}{path}', stdin=payload)
        return json.loads(raw) if raw.strip().startswith((b'{', b'[')) else raw.decode().strip()
