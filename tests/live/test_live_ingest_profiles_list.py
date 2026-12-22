"""Live: the ingest profile list of a fresh workspace, through the front and on the Python API's own port.

A round saw the front answer 502 to this list after the seed had made its profile there (plan 32, lane
F4), and the front answers 502 only when the Python API breaks the connection without a valid answer. This
runs the seed's own calls: list, create the seed's profile with the seed's body, then list many times
through the front and once past it (``docker/test/compose.py-api.yml``). Pending the wave run.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from functools import lru_cache
from typing import Any

import httpx
import pytest

from .conftest import API_PREFIX, REPO_ROOT, create_project, live_sign_in_headers, request_when_free


pytestmark = pytest.mark.live

_LIVE_SEEDS = REPO_ROOT / 'frontend' / 'e2e' / 'fixtures' / 'live_seeds.py'
LISTS_THROUGH_THE_FRONT = 20


@lru_cache(maxsize=1)
def _live_seeds() -> Any:
    """The seed's documents, loaded by path (``frontend/e2e`` is not a package of this suite). Registered in
    ``sys.modules`` before it runs: ``dataclass`` reads its own module there."""
    spec = importlib.util.spec_from_file_location('live_seeds', _LIVE_SEEDS)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _names(response: httpx.Response) -> list[str]:
    assert response.status_code == 200, f'{response.status_code}: {response.text}'
    return [profile['name'] for profile in response.json()['profiles']]


def test_the_ingest_profile_list_answers_after_the_seeds_profile_is_made(api: Any) -> None:
    port = os.environ.get('VERIFY_PY_API_PORT')
    assert port, (
        'this test also asks the Python API itself: add compose.py-api.yml to VERIFY_COMPOSE_OVERLAYS '
        'and set VERIFY_PY_API_PORT'
    )
    seed = _live_seeds().INGEST_PROFILE
    slug = f'profiles{uuid.uuid4().hex[:6]}'
    create_project(api, slug, 'Ingest profile list live')
    path = f'{API_PREFIX}/projects/{slug}{seed.list_path}'
    try:
        assert seed.name not in _names(api.get(path))
        created = api.post(f'{API_PREFIX}/projects/{slug}{seed.create_path}', json=seed.body)
        assert created.status_code == 201, created.text

        for attempt in range(LISTS_THROUGH_THE_FRONT):
            assert seed.name in _names(api.get(path)), f'list {attempt + 1} through the front'
        with httpx.Client(
            base_url=f'http://127.0.0.1:{port}', headers=live_sign_in_headers(), timeout=60.0
        ) as direct:
            assert seed.name in _names(direct.get(path)), 'the list on the Python API itself'
    finally:
        deleted = request_when_free(
            lambda: api.delete(f'{API_PREFIX}/projects/{slug}', params={'confirm': slug}),
            busy='project_busy',
            timeout=150.0,
        )
        assert deleted.status_code == 202, deleted.text
