"""Every service that resolves a project file through the rooted store sees the same ``projects`` root.

An uploaded music track is written by ``api-py`` under ``projects/<slug>/library/music/`` (the
``projects`` root, ``OP_PROJECTS_DATA_ROOT``, default ``./data/projects`` = ``/app/data/projects``);
``library-render`` reads it back to analyse its beats and to render, and writes the beats file and
the mp4 there. A render worker that does not mount that root fails every track with
``source_unreadable`` (the c5 gate, 26 November). Read from the YAML alone, for the deploy compose
and the live harness.

Docs: https://docs.docker.com/reference/compose-file/services/#volumes (short syntax
``SOURCE:TARGET[:MODE]``, mounts read-write unless ``ro``).
"""

from __future__ import annotations

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml
from tests.compose.test_store_volume import env, mounts


# The default of ``projects_data_root()`` (src/config/projects.py) inside the image's /app.
DEFAULT_PROJECTS_ROOT = '/app/data/projects'
# file -> services that call ``build_rooted_store(storage_root_paths())`` on project files
CONSUMERS = {
    'docker-compose.yml': ('api-py', 'library-worker', 'library-scan-worker', 'library-render'),
    'docker/test/compose.yml': ('api', 'library-worker', 'library-scan-worker', 'library-render'),
}


def _projects_root_mount(service: dict, name: str) -> tuple[str, str, str, bool]:
    """``(projects root, mount source, mount target, read-only)`` of the mount holding the root."""
    root = env(service).get('OP_PROJECTS_DATA_ROOT', DEFAULT_PROJECTS_ROOT)
    holding = [
        (target, mount)
        for target, mount in mounts(service).items()
        if root == target or root.startswith(target.rstrip('/') + '/')
    ]
    assert holding, f'{name} mounts nothing that holds its projects root {root}'
    target, mount = max(holding, key=lambda pair: len(pair[0]))
    return root, mount['source'], target, mount['read_only']


@pytest.mark.parametrize('path', CONSUMERS)
def test_every_projects_root_consumer_mounts_the_same_writable_root(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    found = {name: _projects_root_mount(services[name], name) for name in CONSUMERS[path]}
    assert len(set(found.values())) == 1, f'{path}: the projects root differs per service: {found}'
    # the render writes its beats file and the mp4 there, the API writes the upload
    assert not next(iter(found.values()))[3], f'{path}: the projects root must be writable'
