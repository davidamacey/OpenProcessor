"""The GPU tiers reach the stack's real engine at its container address and the port the stack's API calls it on.

A hard-coded port 50051 (the engine serves on the port of ``OP_FRAME_ENGINE_URL``, 8001) left every tests/gpu test
unable to connect in round RR4 (17 Dec 2026). The snippet runs here against a stand-in ``docker``.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STACKS = ROOT / 'scripts' / 'test' / 'lib' / 'round_stacks.sh'

FAKE_DOCKER = """#!/bin/bash
case "$1 $*" in
  ps*service=frame-engine*) echo engine-id ;;
  ps*service=api*) echo api-id ;;
  inspect*engine-id*) echo 10.200.7.6 ;;
  inspect*api-id*) printf 'OP_STATE_DIR=/verify-data/state\\nOP_FRAME_ENGINE_URL=frame-engine:%s\\n' "$FAKE_PORT" ;;
  *) exit 2 ;;
esac
"""


def _snippet() -> str:
    return next(
        line for line in STACKS.read_text().splitlines() if line.startswith('_gpu_engine_addr=')
    )


def _addr(tmp_path: Path, port: str) -> subprocess.CompletedProcess[str]:
    fake = tmp_path / 'docker'
    fake.write_text(FAKE_DOCKER)
    fake.chmod(0o755)
    env = {**os.environ, 'PATH': f'{tmp_path}:{os.environ["PATH"]}', 'FAKE_PORT': port}
    script = f'{_snippet()}\nset -e; eval "$_gpu_engine_addr"; echo "$addr"'
    return subprocess.run(
        ['bash', '-c', script], env=env, capture_output=True, text=True, check=False
    )


def test_the_address_takes_the_port_the_api_calls_the_engine_on(tmp_path: Path) -> None:
    result = _addr(tmp_path, '8001')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '10.200.7.6:8001'


def test_the_port_follows_the_setting_not_a_number_of_its_own(tmp_path: Path) -> None:
    assert _addr(tmp_path, '9123').stdout.strip() == '10.200.7.6:9123'
    assert not re.search(r':5005\d', _snippet())


def test_an_api_without_the_setting_fails_the_step(tmp_path: Path) -> None:
    result = _addr(tmp_path, '')
    assert result.returncode != 0
    assert 'no frame-engine address' in result.stderr
