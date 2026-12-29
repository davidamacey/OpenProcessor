"""``log_noise`` counts the lines a service logged at WARNING or above, in every format the stack writes.

A task that runs every minute says its own name at INFO (``class_rename_repair``), and a name is not a level.
"""

from __future__ import annotations

import subprocess
import uuid
from typing import TYPE_CHECKING

import pytest

from tests.release.test_acceptance_run import REPO_ROOT, by_name, run


if TYPE_CHECKING:
    from pathlib import Path


PHASES = REPO_ROOT / 'scripts' / 'release' / 'acceptance_phases.sh'
ESC = '\x1b'

# one line per format the stack writes, at WARNING or above
LOUD = {
    'python-json': '{"event": "probe_failed", "level": "error", "logger": "src.x"}',
    'python-console': f'2026-12-28T10:00:00Z [{ESC}[31m{ESC}[1merror    {ESC}[0m] probe_failed',
    'rust-json': '{"timestamp":"2026-12-28T10:00:00Z","level":"WARN","target":"op_server"}',
    'rust-text': f'{ESC}[2m2026-12-28T10:00:00.123456Z{ESC}[0m {ESC}[31mERROR{ESC}[0m frame_engine: lost',
    'celery': '[2026-12-28 10:00:00,123: ERROR/MainProcess] Task op.x raised',
    'uvicorn': 'ERROR:    Exception in ASGI application',
    'python-warning': '/app/src/x.py:12: RuntimeWarning: coroutine was never awaited',
    'postgres': '2026-12-28 10:00:00.000 UTC [55] ERROR:  relation "x" does not exist',
    'postgres-fatal': '2026-12-28 10:00:00.000 UTC [55] FATAL:  sorry, too many clients',
    'nginx': '2026/12/28 10:00:00 [error] 30#30: *1 connect() failed',
    'gunicorn': '[2026-12-28 10:00:00 +0000] [12] [WARNING] Worker with pid 12 was terminated',
    'valkey': '1:M 28 Dec 2026 10:00:00.000 # Memory overcommit must be enabled',
    'vllm': '(EngineCore_DP0 pid=90) ERROR 12-28 10:00:00 [core.py:5] EngineCore failed',
    'abseil': 'E1228 10:00:00.123456 1 server.cc:9] failed to bind',
    'logfmt': 'ts=2026-12-28T10:00:00Z caller=main.go:1 level=error msg="scrape failed"',
    'tornado': '[E 261228 10:00:00 web:2000] Uncaught exception',
}
# lines that name a repair, an error or a warning without being one
QUIET = [
    '[2026-12-28 10:00:00,123: INFO/MainProcess] Task op.periodic.class_rename_repair succeeded',
    '{"event": "class_rename_repair", "level": "info", "refused": 0, "errors": 0}',
    '{"timestamp":"2026-12-28T10:00:00Z","level":"INFO","target":"op_server","msg":"no error"}',
    '2026-12-28T10:00:00.123456Z  INFO frame_engine: error budget reset, 0 warnings',
    'INFO:     127.0.0.1 - "GET /curation/errors HTTP/1.1" 200 OK',
    '2026-12-28 10:00:00.000 UTC [55] LOG:  duration: 3 ms  statement: SELECT error_message',
    '2026/12/28 10:00:00 [notice] 1#1: signal process started',
    '10.0.0.2 - - [28/Dec/2026:10:00:00 +0000] "GET /warnings HTTP/1.1" 200 5',
    '1:M 28 Dec 2026 10:00:00.000 * Background saving started',
    'ts=2026-12-28T10:00:00Z level=info msg="error rate 0"',
    'W0 is the first weight of the warning model',
]


def _counted(tmp_path: Path, lines: list[str]) -> list[str]:
    logs = tmp_path / 'stack.log'
    logs.write_text(''.join(f'op-x-svc-1  | {line}\n' for line in lines))
    done = subprocess.run(
        ['bash', '-c', 'source "$1"; log_warning_lines "$2"', 'x', str(PHASES), str(logs)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.stdout.splitlines()


@pytest.mark.parametrize('line', LOUD.values(), ids=LOUD.keys())
def test_a_line_at_warning_or_above_is_counted(tmp_path: Path, line: str) -> None:
    assert len(_counted(tmp_path, [line])) == 1


def test_a_line_below_warning_is_not_counted_whatever_it_names(tmp_path: Path) -> None:
    assert _counted(tmp_path, QUIET) == []


def _noise(fake, tmp_path: Path, lines: list[str]) -> dict:
    """``--only log_noise`` with a ``docker`` whose ``compose logs`` prints these lines."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    (tmp_path / 'logs').write_text(''.join(f'op-x-api-1  | {line}\n' for line in lines))
    shim = bin_dir / 'docker'
    shim.write_text(f'#!/bin/bash\ncat {tmp_path / "logs"}\n')
    shim.chmod(0o755)
    _proc, data = run(
        fake(), tmp_path, '--only', 'log_noise', '--project-name', 'op-x', path_prefix=f'{bin_dir}:'
    )
    return by_name(data)['log_noise']


def test_thirty_info_lines_of_a_periodic_repair_pass(fake, tmp_path: Path) -> None:
    lines = [
        f'[2026-12-28 10:{i:02d}:00,000: INFO/MainProcess] Task '
        f'op.periodic.class_rename_repair[{uuid.UUID(int=i)}] received'
        for i in range(30)
    ]
    ph = _noise(fake, tmp_path, lines)
    assert ph['status'] == 'pass', ph


def test_thirty_real_warnings_fail(fake, tmp_path: Path) -> None:
    lines = [
        f'{{"event": "job_retry", "level": "warning", "request_id": "{i * 7919:032x}"}}'
        for i in range(30)
    ]
    ph = _noise(fake, tmp_path, lines)
    assert ph['status'] == 'fail', ph
    assert 'repeated 30x' in ph['message']
