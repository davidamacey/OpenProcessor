"""What every client wrapper shares: the last-line result and the strict reading of a client's own JSON row.

``run_hold`` reads the LAST non-empty stdout line of a command as ``{"value": <number>, "unit": "...", "raw": {...}}``.
A wrapper runs the real client, keeps the client's whole row under ``raw`` (it is evidence) and prints this line.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any


class ClientError(RuntimeError):
    """The client failed or printed something unreadable: the wrapper exits non-zero and prints no result."""


@dataclass(frozen=True)
class Captured:
    code: int
    stdout: str
    stderr: str


def result_line(value: float, unit: str, raw: dict[str, Any]) -> str:
    return json.dumps({'value': value, 'unit': unit, 'raw': raw})


def emit(value: float, unit: str, raw: dict[str, Any]) -> None:
    sys.stdout.write(result_line(value, unit, raw) + '\n')
    sys.stdout.flush()


def last_json_object(text: str, who: str) -> dict[str, Any]:
    """The last non-empty line of ``text`` as a JSON object (a client prints its row last)."""
    lines = [x for x in text.strip().splitlines() if x.strip()]
    if not lines:
        raise ClientError(f'{who} printed nothing')
    try:
        row = json.loads(lines[-1])
    except ValueError as exc:
        raise ClientError(f'{who}: the last line is not JSON') from exc
    if not isinstance(row, dict):
        raise ClientError(f'{who}: the last line is not a JSON object')
    return row


def run(
    argv: list[str], timeout_s: float, cwd: str | None = None, env: dict[str, str] | None = None
) -> Captured:
    try:
        done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
            argv, capture_output=True, text=True, timeout=timeout_s, check=False, cwd=cwd, env=env
        )
    except subprocess.TimeoutExpired as exc:
        raise ClientError(f'{argv[0]} timed out after {timeout_s:g}s') from exc
    return Captured(done.returncode, done.stdout, done.stderr)
