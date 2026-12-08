"""Every image a compose service can start has a row in scripts/lib/image_keys.sh.

The installer (lock mode) refuses to start a stack that runs an image `images.lock` does not pin
("service image X is not pinned by images.lock"), and the release script writes `images.lock` from the
rows of that table only. An image with no row is never resolved to a digest, so any install that runs its
service fails at the verify step. v0.7.0 shipped with `tusd` (phone-upload) and `valkey` as literal
`image:` lines with no row, and the install of the published bundle rolled back.

Each service names its image as `${ENV_VAR:-default}`, the ENV_VAR is the table row's, and (third-party
rows) the default is the row's upstream ref plus an optional digest. The images below are the only
ones allowed to stay outside the table, each with the reason.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml


IMAGE_KEYS = REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh'
_ROW = re.compile(r'^\s*"([a-z_0-9]+)\|(\w+)\|(build|third)\|([^"]*)"\s*(?:#.*)?$')
_ENV_DEFAULT = re.compile(r'^\$\{(\w+):-(.*)\}$')
_DIGEST = re.compile(r'@sha256:[0-9a-f]{64}$')

# (compose file, service) -> why it is not an images.lock key. A service not listed here must have one.
_NOT_IN_THE_LOCK = {
    (
        'docker-compose.yml',
        'video-engine-0',
    ): 'built on the user machine after the NVIDIA licence; never published',
    (
        'docker-compose.yml',
        'video-engine-1',
    ): 'built on the user machine after the NVIDIA licence; never published',
    (
        'docker-compose.yml',
        'triton-sdk',
    ): 'NVIDIA SDK client of the benchmark profile; dev tooling the installer never starts',
    (
        'docker-compose.docs.yml',
        'docs',
    ): 'the docs site, built from a checkout; not part of an install',
    (
        'docker-compose.pgbouncer.yml',
        'pgbouncer',
    ): 'opt-in scale overlay started by hand with `docker compose -f`, not by the installer',
}


def _table() -> dict[str, tuple[str, str]]:
    """env var -> (kind, source of the first row that uses it); every row of one var shares both."""
    rows: dict[str, tuple[str, str]] = {}
    for line in IMAGE_KEYS.read_text().splitlines():
        if m := _ROW.match(line):
            rows.setdefault(m.group(2), (m.group(3), m.group(4)))
    return rows


def _compose_images() -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for path in sorted(REPO_ROOT.glob('docker-compose*.yml')):
        services: dict[str, Any] = _load_yaml(path).get('services') or {}
        for name, spec in services.items():
            if 'image' in spec and (path.name, name) not in _NOT_IN_THE_LOCK:
                found.append((path.name, name, str(spec['image'])))
    return found


def test_the_table_and_the_compose_files_are_read() -> None:
    assert {'OP_API_IMAGE', 'MLFLOW_IMAGE'} <= set(_table())
    assert len(_compose_images()) > 30


@pytest.mark.parametrize(
    ('compose', 'service', 'image'),
    _compose_images(),
    ids=[f'{c}-{s}' for c, s, _ in _compose_images()],
)
def test_every_service_image_has_an_images_lock_key(compose: str, service: str, image: str) -> None:
    table = _table()
    m = _ENV_DEFAULT.match(image)
    assert m, (
        f'{compose}: {service} runs the literal image {image!r}; name it ${{ENV_VAR:-{image}}} and add a '
        'row for ENV_VAR to scripts/lib/image_keys.sh, or images.lock never pins it and the installer '
        'refuses to start the service'
    )
    assert m.group(1) in table, (
        f'{compose}: {service} reads {m.group(1)}, which has no row in scripts/lib/image_keys.sh'
    )


def test_a_third_party_default_is_the_upstream_ref_of_its_row() -> None:
    """The release resolves the row's source to a digest; a default naming another tag would be an image
    the lock never pinned."""
    table = _table()
    wrong = []
    for compose, service, image in _compose_images():
        m = _ENV_DEFAULT.match(image)
        if (
            m
            and m.group(1) in table
            and table[m.group(1)][0] == 'third'
            and _DIGEST.sub('', m.group(2)) != table[m.group(1)][1]
        ):
            wrong.append(f'{compose}: {service}')
    assert not wrong, wrong


def test_the_exceptions_are_real_services() -> None:
    for name, service in _NOT_IN_THE_LOCK:
        services = _load_yaml(Path(REPO_ROOT / name))['services']
        assert service in services, f'{name}: {service} is gone; drop it from the list'
