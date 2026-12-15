"""One set of image names: the ones the installer expects (compose's `config --images` of the shipped
file, the names of scripts/lib/image_keys.sh) are the ones a checkout's build creates.

A checkout builds with the dev overlay. An overlay that gave a service its own `image:` (Cropwright was
`openprocessor-cropwright:dev`) made the build produce a name the installer never asks for, and an
upgrade of a locally built stack stopped on "image op-local/cropwright:<tag> is neither local nor
pullable". Compose docs: https://docs.docker.com/reference/cli/docker/compose/config/ (`--images`).
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest
from installer_harness import REPO_ROOT


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='needs the docker CLI')

REPO = 'op-local'
TAG = 'names-test'


def _images(*files: str) -> list[str]:
    cmd = ['docker', 'compose', '--project-directory', str(REPO_ROOT)]
    for f in files:
        cmd += ['-f', str(REPO_ROOT / f)]
    cmd += ['--profile', '*', 'config', '--images']
    env = {**os.environ, 'OP_IMAGE_REPO': REPO, 'OP_IMAGE_TAG': TAG}
    for var in ('OP_API_IMAGE', 'OP_CROPWRIGHT_IMAGE', 'COMPOSE_FILE', 'COMPOSE_PROFILES'):
        env.pop(var, None)
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env, timeout=120)
    return out.stdout.split()


def _build_image_names() -> set[str]:
    """The `image` column of every `build` row of scripts/lib/image_keys.sh."""
    out = subprocess.run(
        [
            'bash',
            '-c',
            'source scripts/lib/image_keys.sh; for k in $(image_keys build); do image_key_field "$k" image; done',
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    return set(out.stdout.split())


def test_the_dev_overlay_builds_the_images_the_installer_expects() -> None:
    shipped = set(_images('docker-compose.yml'))
    built = set(_images('docker-compose.yml', 'deploy/compose/docker-compose.dev.yml'))
    assert built == shipped, sorted(built ^ shipped)


def test_every_image_of_ours_in_the_shipped_compose_is_in_the_image_table() -> None:
    ours = {
        i.removeprefix(f'{REPO}/').split(':')[0]
        for i in _images('docker-compose.yml')
        if i.startswith(f'{REPO}/')
    }
    assert ours <= _build_image_names(), sorted(ours - _build_image_names())
    assert 'cropwright' in ours
