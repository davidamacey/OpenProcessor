"""``GET /region_profiles/active`` and ``/prompt_packs/active`` on a project
nobody activated through the store: ``source`` is ``env``. A prompt pack names
the default the worker really applies (the same resolver the worker and its
``applied[]`` row use); the app ships no region profile, so a never-activated
profile axis is nameless, as is an explicit deactivation (``off``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from curation.cross_project_leak._seeders import _clear_activations
from fastapi.testclient import TestClient

from src.domain.display_names import pack_display_name


if TYPE_CHECKING:
    from curation.cross_project_leak._env_types import LeakEnv


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]


BASE = '/curation/projects/alpha'


def _client(env: LeakEnv) -> TestClient:
    _clear_activations(env, 'alpha', 'detection_profile', 'prompt_pack')
    return TestClient(env.app, raise_server_exceptions=False)


def test_a_never_activated_profile_is_nameless_like_the_worker_names_it(leak_env: LeakEnv) -> None:
    from src.services.detection.profile_registry import get_active_region_profile

    body = _client(leak_env).get(f'{BASE}/region_profiles/active').json()
    assert get_active_region_profile() is None
    assert body['source'] == 'env'
    assert body['active'] == {'name': None, 'revision': None, 'display_name': None}


def test_env_prompt_pack_is_named_like_the_worker_names_it(leak_env: LeakEnv) -> None:
    from src.services.labeling.vlm_prompt_resolution import active_prompt_pack

    body = _client(leak_env).get(f'{BASE}/prompt_packs/active').json()
    assert body['source'] == 'env'
    assert body['active'] == {
        'name': active_prompt_pack().name,
        'revision': None,
        'display_name': pack_display_name(active_prompt_pack().name),
    }


def test_explicit_deactivation_stays_nameless(leak_env: LeakEnv) -> None:
    client = _client(leak_env)
    r = client.post(f'{BASE}/region_profiles/deactivate', json={'expected_active': None})
    assert r.status_code == 200, r.text
    assert r.json()['source'] == 'off'
    assert r.json()['active'] == {'name': None, 'revision': None, 'display_name': None}
