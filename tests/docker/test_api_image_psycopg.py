"""The api image loads the C build of psycopg, not the pure-Python one.

The Dockerfile tests (``tests/test_dockerfile_hygiene.py``) read the build stages; this one asks the built image
named by ``OP_API_IMAGE=<tag>`` which implementation ``import psycopg`` loads (psycopg docs, "Pure Python and C
implementations": ``psycopg.pq.__impl__``). It carries the ``image`` marker: ``pytest -m image tests/docker``.
"""

from __future__ import annotations

import os
import subprocess

import pytest


DOCKER_TIMEOUT_S = 120

# `-E` ignores PYTHON* variables only. `-I` would also drop the user site (`-s`), and the image keeps every
# package there (`/home/appuser/.local`, copied from the builder's `pip install --user`), so `-I` made
# `import psycopg` fail in a good image (Python docs, "Command line and environment": -I implies -E and -s).


@pytest.mark.image
def test_inside_the_api_image_psycopg_is_the_c_build() -> None:
    tag = os.environ.get('OP_API_IMAGE')
    if not tag:
        pytest.fail('the image tier needs OP_API_IMAGE=<built api image tag>')
    done = subprocess.run(  # nosec B603 B607 - fixed docker argv
        [
            'docker',
            'run',
            '--rm',
            '--entrypoint',
            'python',
            tag,
            '-E',
            '-c',
            'import psycopg; print(psycopg.pq.__impl__)',
        ],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    assert done.stdout.strip() == 'c'
