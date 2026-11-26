"""Every service that runs the start check of the front's settings (`require_front_settings`) is
given both settings: `api-py` and each Celery worker that consumes the `jobs` queue (ingest,
combine and project delete run there; `src/tasks/app.py`)."""

from __future__ import annotations

import re

from compose._helpers import _services


FRONT_URL = 'http://api:8001'
STORE_URL = '${OP_STORAGE_URL:-file:///data/store}'


def _env(service: dict) -> dict[str, str]:
    return dict(e.split('=', 1) for e in service['environment'] if '=' in e)


def _jobs_workers() -> set[str]:
    """Services whose command is a Celery worker with ``jobs`` among its ``-Q`` queues."""
    found = set()
    for name, service in _services().items():
        command = service.get('command')
        text = command if isinstance(command, str) else ' '.join(str(c) for c in command or [])
        match = re.search(r'celery .* worker .*-Q (\S+)', text)
        if match and 'jobs' in match.group(1).split(','):
            found.add(name)
    return found


def test_the_services_that_check_are_api_py_and_the_jobs_workers() -> None:
    assert _jobs_workers() == {'jobs-worker'}


def test_each_checking_service_has_both_settings() -> None:
    for name in ('api-py', *_jobs_workers()):
        env = _env(_services()[name])
        assert env.get('OP_PHOTO_PATH_URL') == FRONT_URL, name
        assert env.get('OP_STORAGE_URL') == STORE_URL, name
