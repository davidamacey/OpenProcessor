"""``tests/gpu/test_gpu_core_routes.py`` fails by name when its input images are missing.

A missing or empty ``OP_TEST_FACE_IMAGES`` must fail the GPU-tier run, never skip it or report
success. The check needs no stack: the conftest checks a module's ``REQUIRED_INPUTS`` before it calls the
engine. The child gets a built environment, so nothing the parent run exports can change the answer.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


MODULE = Path(__file__).parent / 'gpu' / 'test_gpu_core_routes.py'


def _run(images: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONPATH') if k in os.environ}
    env.update(OP_API='http://127.0.0.1:9', OP_API_KEY='unused', OP_TEST_MODEL_GRPC='127.0.0.1:9')
    if images is not None:
        env['OP_TEST_FACE_IMAGES'] = images
    return subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            str(MODULE),
            '-q',
            '--no-cov',
            '-m',
            'gpu',
            # the conftest under test only; the suite's own imports the whole app (24 s of CPU a run)
            '--confcutdir',
            str(MODULE.parent),
            '-p',
            'no:cacheprovider',
            '-k',
            'test_face_detect_counts_the_faces_it_lists',
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=env,
    )


@pytest.mark.parametrize('images', [None, ''])
def test_an_unset_or_empty_image_directory_fails_naming_the_variable(images: str | None) -> None:
    result = _run(images)
    assert result.returncode != 0
    assert 'OP_TEST_FACE_IMAGES is not set' in result.stdout
    assert 'skipped' not in result.stdout
