"""smoke_image_binaries.sh: the checks on a built image's binaries that no static test can make.

The real proof runs `docker run` on the built image inside build_and_publish.sh. Offline, against
a fake docker that answers with the text the real tools print:
- triton-libs: `ldd` on the server, its library and the TensorRT backend; any "not found" fails
  (a missing shared library only shows when the server is started);
- an empty answer (the tool missing from the image) fails too, so a check that saw nothing cannot pass.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE = REPO_ROOT / 'scripts' / 'release' / 'smoke_image_binaries.sh'

LDD_OK = """/opt/tritonserver/bin/tritonserver:
\tlibtritonserver.so => /opt/tritonserver/lib/libtritonserver.so (0x00007f)
\tlibxml2.so.2 => /lib/x86_64-linux-gnu/libxml2.so.2 (0x00007f)
/opt/tritonserver/lib/libtritonserver.so:
\tlibxml2.so.2 => /lib/x86_64-linux-gnu/libxml2.so.2 (0x00007f)
/opt/tritonserver/backends/tensorrt/libtriton_tensorrt.so:
\tlibnvinfer.so.11 => /lib/x86_64-linux-gnu/libnvinfer.so.11 (0x00007f)
"""
LDD_MISSING = LDD_OK.replace(
    'libxml2.so.2 => /lib/x86_64-linux-gnu/libxml2.so.2 (0x00007f)', 'libxml2.so.2 => not found', 1
)


def _run(tmp_path: Path, check: str, answer: str, status: int = 0):
    fake = tmp_path / 'docker'
    fake.write_text(
        '#!/bin/bash\n'
        'echo "$*" >> "$FAKE_DOCKER_LOG"\n'
        f"cat <<'ANSWER'\n{answer}ANSWER\n"
        f'exit {status}\n'
    )
    fake.chmod(0o755)
    log = tmp_path / 'calls.log'
    env = {**os.environ, 'DOCKER_BIN': str(fake), 'FAKE_DOCKER_LOG': str(log)}
    proc = subprocess.run(
        ['bash', str(SMOKE), check, 'img:test'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, (log.read_text().splitlines() if log.exists() else [])


def test_triton_libs_runs_ldd_on_the_three_binaries_and_passes_when_all_resolve(
    tmp_path: Path,
) -> None:
    proc, calls = _run(tmp_path, 'triton-libs', LDD_OK)
    assert proc.returncode == 0, proc.stderr
    (call,) = calls
    assert '--entrypoint sh' in call
    for path in (
        '/opt/tritonserver/bin/tritonserver',
        '/opt/tritonserver/lib/libtritonserver.so',
        '/opt/tritonserver/backends/tensorrt/libtriton_tensorrt.so',
    ):
        assert path in call
    assert 'ldd' in call


def test_triton_libs_resolves_the_backend_against_the_server_library_folder(
    tmp_path: Path,
) -> None:
    """The TensorRT backend names libtritonserver.so, which the server process has loaded before
    it opens the backend; a standalone `ldd` of the backend only finds it when the library folder is
    on the search path, or it reports a "not found" the running server never has."""
    _, (call,) = _run(tmp_path, 'triton-libs', LDD_OK)
    assert 'LD_LIBRARY_PATH=/opt/tritonserver/lib' in call


def test_triton_libs_fails_and_names_the_missing_library(tmp_path: Path) -> None:
    proc, _ = _run(tmp_path, 'triton-libs', LDD_MISSING)
    assert proc.returncode == 1
    assert 'libxml2.so.2' in proc.stderr


def test_triton_libs_fails_when_ldd_prints_nothing(tmp_path: Path) -> None:
    proc, _ = _run(tmp_path, 'triton-libs', '')
    assert proc.returncode == 1


def test_triton_libs_fails_when_the_container_run_fails(tmp_path: Path) -> None:
    proc, _ = _run(tmp_path, 'triton-libs', LDD_OK, status=125)
    assert proc.returncode == 1


def test_an_unknown_check_or_missing_image_is_a_usage_error(tmp_path: Path) -> None:
    proc, _ = _run(tmp_path, 'nonsense', '')
    assert proc.returncode == 2
    bare = subprocess.run(['bash', str(SMOKE)], capture_output=True, text=True, check=False)
    assert bare.returncode == 2
