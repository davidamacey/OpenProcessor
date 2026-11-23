"""P3F item 1 (M4 retry): a failed finish (a model that did not unload) leaves the record
'deleting' (retryable), and a re-issued ``DELETE ?confirm=<slug>`` on it
must return 202 (not 409 invalid_transition), and the retried finish must
actually succeed -- through the real FastAPI app / TestClient, behind the
real guard, not a bare unit call.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.services.projects import delete as delete_mod


if TYPE_CHECKING:
    from curation.cross_project_leak._env_types import LeakEnv
    from fixtures.job_fixtures import FakeProducer


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'fake_photo_path')]


API = '/curation/projects'


def test_delete_retry_after_failed_finish_succeeds(
    leak_env: LeakEnv, producer: FakeProducer, monkeypatch: pytest.MonkeyPatch
) -> None:
    client_http = TestClient(leak_env.app, raise_server_exceptions=False)

    real_unload = delete_mod._unload_owned_models
    state = {'failed_once': False}

    async def _flaky_unload(record: Any) -> list[str]:
        if not state['failed_once']:
            state['failed_once'] = True
            return ['simulated transient unload failure']
        return await real_unload(record)

    monkeypatch.setattr(delete_mod, '_unload_owned_models', _flaky_unload)

    resp = client_http.delete(f'{API}/alpha', params={'confirm': 'alpha'})
    assert resp.status_code == 202, resp.text
    assert resp.json()['project']['status'] == 'deleting'

    # First real attempt at the finish hits the fault: record stays
    # 'deleting', never tombstoned.
    with pytest.raises(RequestRejectedError) as exc_info:
        asyncio.run(delete_mod.delete_project_finish(slug='alpha'))
    assert exc_info.value.detail['error'] == 'project_busy'

    get_resp = client_http.get(f'{API}/alpha')
    assert get_resp.status_code == 200, get_resp.text
    assert get_resp.json()['status'] == 'deleting'

    # The M4 fix under test: a re-issued DELETE on an already-'deleting'
    # record answers 202 (not 409 invalid_transition). The first finish job is still queued here
    # (the test drives the finish itself), so the retry reports that job instead of a second one.
    retry_resp = client_http.delete(f'{API}/alpha', params={'confirm': 'alpha'})
    assert retry_resp.status_code == 202, retry_resp.text
    assert retry_resp.json()['project']['status'] == 'deleting'
    assert retry_resp.json()['job_id'] == resp.json()['job_id']
    assert len(producer.sent()) == 1

    # The transient fault has cleared; the retried finish now succeeds.
    finished = asyncio.run(delete_mod.delete_project_finish(slug='alpha')).record
    assert finished.status == 'deleted'

    final = client_http.get(f'{API}/alpha')
    assert final.status_code == 404, final.text
