"""A restore, its undo and the discard of the kept library against a real stack (``-m live``, the gate's rollback).

Needs the harness's ``backup-worker`` and ``backup-verify-db`` (``docker/test/compose.yml``) and a target with at
least one restore point. It reaches the stack through the routes, under the live suite's guard
(``tests/live/conftest.py``: a local 147xx API, never a real deployment), and reads the table owners with ``psql``
in the harness's own database container. It is in ``_classes.STACK_ACTING``: a restore swaps the stack's database.
Every wait is bounded.

Run: ``VERIFY_API_URL=http://localhost:147xx .venv/bin/python -m pytest tests/live/test_live_restore.py -m live``.
"""

from __future__ import annotations

from typing import Any, Final

import httpx
import pytest

from tests.live._compose import psql
from tests.live.conftest import (
    API_URL,
    harness_safety_guard,
    live_sign_in_headers,
    wait_job,
    wait_until,
)


pytestmark = pytest.mark.live

__all__ = ['harness_safety_guard']

RESTORE_S: Final = 3600.0
"""The longest a restore of the gate's library may take, prepare and swap together."""
POLL_S: Final = 5.0


def signed_in_client() -> httpx.Client:
    """The stack's owner, as every live client is: its key or session (``tests/live/conftest.py``)."""
    return httpx.Client(base_url=API_URL, timeout=60.0, headers=live_sign_in_headers())


@pytest.fixture(scope='module')
def api(harness_safety_guard: None) -> Any:
    with signed_in_client() as client:
        try:
            client.get('/live').raise_for_status()
        except httpx.HTTPError as exc:
            pytest.exit(f'the stack API is not reachable at {API_URL}: {exc}', returncode=3)
        yield client


def _overview(api: Any) -> dict[str, Any]:
    resp = api.get('/curation/backup')
    assert resp.status_code == 200, resp.text
    return resp.json()


def _maintenance(api: Any) -> str:
    resp = api.get('/curation/maintenance')
    assert resp.status_code == 200, resp.text
    return str(resp.json()['level'])


def _wait_off(api: Any, seen: set[str]) -> None:
    def off() -> bool:
        level = _maintenance(api)
        seen.add(level)
        return level == 'off'

    assert wait_until(off, timeout=RESTORE_S, interval=POLL_S), f'maintenance still on; seen {seen}'


def _point(api: Any) -> tuple[str, dict[str, Any]]:
    for target in _overview(api)['targets']:
        resp = api.get(
            f'/curation/backup/targets/{target["target_id"]}/restore_points', params={'limit': 1}
        )
        assert resp.status_code == 200, resp.text
        points = resp.json()['points']
        if points:
            return str(target['target_id']), points[0]
    pytest.fail(
        'no target holds a restore point: run a backup first (the gate runbook)', pytrace=False
    )


def _restore(api: Any) -> set[str]:
    target_id, point = _point(api)
    body = {'target_id': target_id, 'run_id': point['run_id'], 'confirm': point['confirm_phrase']}
    resp = api.post('/curation/backup/restore', json=body)
    assert resp.status_code == 202, resp.text
    job = wait_job(
        api, resp.json()['id'], timeout=RESTORE_S, prefix='/curation', through_maintenance=True
    )
    assert job['status'] == 'completed', job
    seen: set[str] = set()
    _wait_off(api, seen)
    return seen


OWNERS_SQL: Final = """
SELECT n.nspname || '.' || c.relname || ' is owned by ' || c.relowner::regrole::text
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE c.relkind IN ('r', 'p')
   AND ((n.nspname = 'vec' AND c.relowner::regrole::text <> 'op_vector')
     OR (n.nspname = 'txt' AND c.relowner::regrole::text <> 'op_text_owner'))
"""
COUNT_SQL: Final = """
SELECT count(*) FILTER (WHERE n.nspname = 'vec'), count(*) FILTER (WHERE n.nspname = 'txt')
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE c.relkind IN ('r', 'p') AND n.nspname IN ('vec', 'txt')
"""


def _assert_vector_and_text_tables_have_their_owner() -> None:
    """The restore runs as the superuser and keeps the dump's owners (PostgreSQL 18 ``pg_restore`` keeps owners
    unless ``--no-owner``): every ``vec`` table belongs to ``op_vector`` and every ``txt`` table to
    ``op_text_owner``, so the application's grants and the definer functions still work on the restored copy."""
    vec, txt = (int(n) for n in psql(COUNT_SQL).split('|'))
    assert vec > 0, 'no table in schema vec: the check would pass on nothing'
    assert txt > 0, 'no table in schema txt: the check would pass on nothing'
    wrong = psql(OWNERS_SQL)
    assert wrong == '', f'after the restore:\n{wrong}'


def _finish(api: Any, action: str) -> None:
    resp = api.post(f'/curation/backup/restore/{action}')
    assert resp.status_code == 202, resp.text
    job = wait_job(
        api, resp.json()['id'], timeout=RESTORE_S, prefix='/curation', through_maintenance=True
    )
    assert job['status'] == 'completed', job
    _wait_off(api, set())


def test_a_wrong_confirmation_is_refused_and_changes_nothing(api: Any) -> None:
    target_id, point = _point(api)
    body = {'target_id': target_id, 'run_id': point['run_id'], 'confirm': 'not the phrase'}
    resp = api.post('/curation/backup/restore', json=body)
    assert resp.status_code == 422, resp.text
    assert _maintenance(api) == 'off'


def test_a_restore_keeps_the_library_before_it_and_undo_brings_it_back(api: Any) -> None:
    assert _overview(api)['kept_database'] is None, 'discard or undo the last restore first'
    seen = _restore(api)
    assert seen & {'read_only', 'offline'}, seen
    _assert_vector_and_text_tables_have_their_owner()
    kept = _overview(api)['kept_database']
    assert kept is not None
    assert kept['size_bytes'] > 0

    second = api.post(
        '/curation/backup/restore', json={'target_id': 'x', 'run_id': 'y', 'confirm': ''}
    )
    assert second.status_code in (404, 422), second.text

    _finish(api, 'undo')
    assert _overview(api)['kept_database'] is None


def test_discard_frees_the_kept_library(api: Any) -> None:
    _restore(api)
    assert _overview(api)['kept_database'] is not None
    _finish(api, 'discard_previous')
    assert _overview(api)['kept_database'] is None
    resp = api.post('/curation/backup/restore/undo')
    assert resp.status_code == 404, resp.text
