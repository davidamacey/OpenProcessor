"""A fresh install's first `compose up` must not name a path only Postgres creates.

`docker compose up` creates every container first and starts them in `depends_on` order. The Docker
daemon refuses a bind mount whose host source is missing when the container is CREATED
("invalid mount config for type bind: bind source path does not exist"; Docker bind mounts docs: a
`--mount` bind does not create a missing source, and Compose's `create_host_path: false` is the same
rule). `<OP_DATA_DIR>/postgres/18/docker/...` is made by `initdb` when the postgres container first
runs, so no other service may bind a path below the Postgres folder: on the first `up` it does not
exist yet, and `initdb` refuses a data directory that is not empty, so the installer cannot make it
either. A named volume's `subpath` is checked when the container STARTS (after postgres is healthy),
which is why the base file and the home overlay may keep theirs.

These tests parse the overlay files; no Docker runs.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from compose._helpers import REPO_ROOT


OVERLAYS = (
    'docker-compose.data-dir.yml',
    'docker-compose.home-data-dir.yml',
)
POSTGRES_FOLDER = '${OP_DATA_DIR:?set OP_DATA_DIR to an absolute host path}/postgres'


def _bind_sources(overlay: str) -> list[tuple[str, str, str]]:
    doc: dict[str, Any] = yaml.safe_load((REPO_ROOT / overlay).read_text())
    return [
        (service, entry['target'], entry['source'])
        for service, body in doc['services'].items()
        for entry in body.get('volumes') or []
        if isinstance(entry, dict) and entry.get('type') == 'bind'
    ]


@pytest.mark.parametrize('overlay', OVERLAYS)
def test_no_service_binds_a_path_inside_the_postgres_cluster_folder(overlay: str) -> None:
    inside = [
        f'{service}:{target} <- {source}'
        for service, target, source in _bind_sources(overlay)
        if source.startswith(f'{POSTGRES_FOLDER}/')
    ]
    assert not inside, (
        f'{overlay}: these sources exist only after initdb, so the first `up` fails at create: {inside}'
    )


@pytest.mark.parametrize('overlay', OVERLAYS)
def test_the_free_space_view_is_a_folder_the_installer_creates_beside_the_cluster(
    overlay: str,
) -> None:
    pgdata = [source for _s, target, source in _bind_sources(overlay) if target == '/pgdata']
    assert pgdata == [
        '${OP_DATA_DIR:?set OP_DATA_DIR to an absolute host path}/postgres-free-space'
    ]
