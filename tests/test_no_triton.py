"""Triton is gone: the native frame engine mounts the model repository and serves the models itself.

The guard keeps every Triton server path (the service, its image, its Dockerfile, its network, its
settings and ports) out of the tracked tree. Records may name them: ``CHANGELOG.md``, the plans under
``docs/design/``, and the measurement and release records of past versions (``docs/benchmarks/``,
``docs/releases/``), which are kept as measured. The retired lists and the tests that pin the refusal
may spell the retired names, because they must.

``_OWED`` lists the paths another lane still owns that name Triton; each entry names its lane and the
list only shrinks. A path of the lane that wrote this guard is never listed here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

_RECORDS = ('CHANGELOG.md', 'docs/design/', 'docs/benchmarks/', 'docs/releases/')

#: Where a retired name is spelled on purpose: the retired lists, and the tests that pin them.
_RETIRED_HOMES = (
    'src/config/retired_env.py',
    'scripts/lib/retired_env.sh',
    'contracts/json/retired_env.json',
    'tests/test_no_triton.py',
    'tests/config/test_retired_env_model_names.py',
    'tests/installer/test_env_upgrade.py',
)

#: Path -> the lane that owns it and removes the Triton reference. Shrinks to nothing.
_OWED: dict[str, str] = {}

_SERVER_PATH = (
    r'triton-server|tritonserver|Dockerfile\.triton|docker/triton|openprocessor-triton|triton_net'
    r'|triton-sdk|fake[-_]triton|OP_TRITON_|OP_HOME_TRITON|OP_TEST_TRITON'
    r'|TRITON_(GPU_ID|HTTP_PORT|GRPC_PORT|METRICS_PORT|HTTP_URL|IMAGE)'
)


def _git_grep(pattern: str, *, allowed: tuple[str, ...]) -> list[str]:
    exclude = [f':(exclude){p}' for p in allowed]
    done = subprocess.run(
        ['git', 'grep', '-n', '-I', '-i', '-E', '-e', pattern, '--', '.', *exclude],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.stdout.splitlines()


def test_the_triton_image_files_are_not_tracked() -> None:
    done = subprocess.run(
        ['git', 'ls-files', '--', 'Dockerfile.triton', 'docker/triton'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.split() == []


def test_nothing_names_a_triton_server_path() -> None:
    hits = _git_grep(_SERVER_PATH, allowed=(*_RECORDS, *_RETIRED_HOMES, *_OWED))
    assert hits == [], 'a Triton server path outside the records:\n' + '\n'.join(hits)


@pytest.mark.parametrize('path', sorted(_OWED))
def test_an_owed_path_still_names_triton(path: str) -> None:
    """An entry that no longer names Triton is deleted from ``_OWED``, so the list shrinks."""
    hits = _git_grep(_SERVER_PATH, allowed=())
    assert any(h.startswith(path) for h in hits), (
        f'{path} is clean: remove it from _OWED ({_OWED[path]})'
    )


def test_the_compose_files_name_no_triton_at_all() -> None:
    files = subprocess.run(
        ['git', 'ls-files', 'docker-compose*.yml', 'docker/**/compose*.yml'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    owed = [f for f in files if f.startswith(tuple(_OWED))]
    hits = [
        h
        for h in _git_grep('triton', allowed=())
        if h.split(':', 1)[0] in files and h.split(':', 1)[0] not in owed
    ]
    assert hits == [], '\n'.join(hits)
