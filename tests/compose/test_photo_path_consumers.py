"""Every Celery worker that consumes a queue whose jobs call the photo-path client has the front's address.

``get_photo_path_client()`` raises ``EnvError`` naming ``OP_PHOTO_PATH_URL`` when it is empty, so a
worker without it fails every such job at run time (the install of 24 November: the ``library`` queue's
source scan failed each hour). Read from the YAML alone, for the deploy compose and the live harness.

The queues are those with a job that reads or writes a photo through the front:

* ``jobs``: ingest, backfill, combine, erasure of derived files;
* ``interactive``, ``open_vocab``, ``autolabel``, ``assist_loop``: routes' follow-ups and the model workers;
* ``gpu_probe``: the probe job cuts the crops of each photo through the front;
* ``library``: the metadata scan, the source scan, sidecar export, send to project, erasure;
* ``backup``: the bucket presence check of a run reads the store's keys through the front.

``periodic`` ticks only start jobs, and ``cluster`` and the two ``media_*`` queues never call the front.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml


PHOTO_PATH_QUEUES = frozenset(
    {
        'jobs',
        'interactive',
        'open_vocab',
        'autolabel',
        'assist_loop',
        'library',
        'gpu_probe',
        'backup',
    }
)
FILES = ('docker-compose.yml', 'docker/test/compose.yml')


def _queues(service: dict[str, Any]) -> set[str]:
    """The ``-Q`` queues of a service whose command is a Celery worker of the Python app."""
    command = service.get('command')
    text = command if isinstance(command, str) else ' '.join(str(c) for c in command or [])
    match = re.search(r'celery -A src\.tasks\.app worker .*?-Q (\S+)', text)
    return set(match.group(1).split(',')) if match else set()


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get('environment') or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(e.split('=', 1) for e in env if '=' in e)


@pytest.mark.parametrize('path', FILES)
def test_every_worker_of_a_photo_path_queue_has_the_front_address(path: str) -> None:
    services = _load_yaml(REPO_ROOT / path)['services']
    consumers = {n: s for n, s in services.items() if _queues(s) & PHOTO_PATH_QUEUES}
    assert 'library-worker' in consumers
    missing = sorted(n for n, s in consumers.items() if not _env(s).get('OP_PHOTO_PATH_URL'))
    assert not missing, f'{path}: no OP_PHOTO_PATH_URL on {missing}'
