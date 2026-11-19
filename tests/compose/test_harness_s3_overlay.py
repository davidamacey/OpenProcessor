"""The harness S3 overlay renders with the harness base and gives every reader of S3 the settings
(the front reads the objects, the Python API lists and checks them, the jobs worker runs a bulk ingest)."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from compose._helpers import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

HARNESS_DIR = REPO_ROOT / 'docker' / 'test'
READERS = ('api', 'front', 'jobs-worker')
S3_KEYS = {
    'OP_S3_ALLOWED': 'op-s3-test',
    'OP_S3_ENDPOINT_URL': 'http://minio:9000',
    'OP_S3_REGION': 'us-east-1',
    'OP_S3_PATH_STYLE': '1',
    'AWS_ACCESS_KEY_ID': 'test-key',
    'AWS_SECRET_ACCESS_KEY': 'test-secret',
}


def _render(tmp_path: Path) -> dict[str, dict[str, object]]:
    """Render the pair from a copy: the overlay reads `artifacts_local/minio-live.env` of the
    repository root, a gitignored file a checkout does not have."""
    folder = tmp_path / 'docker' / 'test'
    folder.mkdir(parents=True)
    for name in ('compose.yml', 'compose.s3.yml'):
        shutil.copy(HARNESS_DIR / name, folder / name)
    credentials = tmp_path / 'artifacts_local'
    credentials.mkdir()
    (credentials / 'minio-live.env').write_text(
        'AWS_ACCESS_KEY_ID=test-key\nAWS_SECRET_ACCESS_KEY=test-secret\n'
    )
    done = subprocess.run(
        [
            'docker',
            'compose',
            '-p',
            'op-s3-overlay-check',
            '-f',
            'compose.yml',
            '-f',
            'compose.s3.yml',
            '--profile',
            's3test',
            'config',
            '--format',
            'json',
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'},
        cwd=folder,
    )
    return json.loads(done.stdout)['services']


def test_the_overlay_renders_with_the_harness_base_and_both_readers_carry_the_settings(
    tmp_path: Path,
) -> None:
    services = _render(tmp_path)
    for name in READERS:
        env = services[name]['environment']
        assert isinstance(env, dict)
        for key, value in S3_KEYS.items():
            assert env[key] == value, f'{name} has no {key}'
    assert 'api-py' not in services


def test_minio_joins_the_harness_network(tmp_path: Path) -> None:
    minio = _render(tmp_path)['minio']
    assert list(minio['networks']) == ['verify_net']  # type: ignore[call-overload]


def test_the_s3_server_is_the_pinned_silo_image() -> None:
    from compose._helpers import _load_yaml

    image = _load_yaml(HARNESS_DIR / 'compose.s3.yml')['services']['minio']['image']
    assert image == (
        'docker.io/pgsty/silo:RELEASE.2026-11-12T00-00-00Z'
        '@sha256:c20d112390b9a9ce8c11b8af95ad35bcaa62f4759663c09c936cd8d2b511f329'
    )
