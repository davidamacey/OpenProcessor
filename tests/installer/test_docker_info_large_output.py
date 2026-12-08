"""`docker info | grep -q nvidia` under pipefail: a match must not read as a non-match.

grep exits at the first match; a `docker info` that is still writing gets SIGPIPE and, under
`set -o pipefail`, the pipeline fails although "nvidia" was found. The functions now capture the
output first. The stub below writes "nvidia" at once and then far more than a pipe buffer holds, so the
old form lost the match every time, not one run in 500.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNS = 25
STUB = """#!/bin/bash
if [[ "$1" == info ]]; then
  # The writer is the last command, so its death by SIGPIPE is the stub's exit status.
  exec awk 'BEGIN { for (i = 0; i < 40000; i++) print "Runtimes: nvidia runc and some padding to fill the line" }'
fi
exit 1   # docker run: no GPU container
"""


def run_function(tmp_path: Path, source: str, call: str) -> tuple[int, str]:
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text(STUB)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    script = f"""set -o pipefail
source {ROOT / source}
failures=0
for _ in $(seq {RUNS}); do
  {call} >/dev/null 2>&1 || failures=$((failures + 1))
done
echo "$failures"
"""
    done = subprocess.run(
        ['bash', '-c', script],
        env={**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}'},
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    return done.returncode, done.stdout.strip()


def test_validate_docker_nvidia_finds_the_runtime_every_time_in_a_large_docker_info(tmp_path):
    code, out = run_function(tmp_path, 'scripts/lib/gpu.sh', 'validate_docker_nvidia')
    assert (code, out) == (0, '0')
