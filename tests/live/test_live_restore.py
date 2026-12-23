"""A restore, its undo and the discard of the kept library against a real stack (``-m live``, the gate's rollback).

Needs the harness's ``backup-worker`` and ``backup-verify-db`` (``docker/test/compose.yml``). The module first does
what an install does before anyone can restore: ``backup init`` (the default place and its repository, as
``./openprocessor backup init`` runs it in ``backup-worker``) and one backup through the route, so the restore
point is the stack as it is when the module starts and the tests after it keep their data. That backup and the
restores are also the ``backup`` queue's delivery check (``test_queue_delivery.PROVED_ELSEWHERE``). It reaches
the stack through the routes, under the live suite's guard
(``tests/live/conftest.py``: a local 147xx API, never a real deployment), and reads the table owners with ``psql``
in the harness's own database container. It is in ``_classes.STACK_ACTING``: a restore swaps the stack's database.
Every wait is bounded.

Run: ``VERIFY_API_URL=http://localhost:147xx .venv/bin/python -m pytest tests/live/test_live_restore.py -m live``.
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from tests.live._compose import compose, psql
from tests.live.conftest import VERIFY_DATA_DIR, request_when_free, wait_job, wait_until


ITEM_TIMEOUT_S: Final = 1800
"""One test may wait for a scheduled check, a restore and its undo. The check alone, which restores the same library
on the scratch server, took 132 s on a host at load 200 (rr20), so the live tier's 400 s do not hold all three."""

pytestmark = [pytest.mark.live, pytest.mark.timeout(ITEM_TIMEOUT_S)]

RESTORE_S: Final = 3600.0
"""The longest a restore of the gate's library may take, prepare and swap together."""
POLL_S: Final = 5.0
BACKUP_S: Final = 1800.0
"""The longest the module's own backup of the harness library may take."""
DEFAULT_TARGET: Final = 'local'
"""The place ``backup init`` makes (``scripts/backup/cli.py``)."""


def _overview(api: Any) -> dict[str, Any]:
    resp = api.get('/curation/backup')
    assert resp.status_code == 200, resp.text
    return resp.json()


def _start(api: Any, path: str, body: dict[str, Any] | None = None) -> Any:
    """Start a backup job, after the one that is running.

    Every job of the group excludes the others, and the ten-minute tick starts the check and the prune of a finished
    backup by itself (``src/services/backup/schedule.py``), so any start here can meet the documented 409
    ``job_busy``. The job it names must end well; then the start is sent again.
    """

    def follow_up_ends(job_id: str) -> None:
        job = wait_job(api, job_id, timeout=BACKUP_S, prefix='/curation', through_maintenance=True)
        assert job['status'] == 'completed', job

    return request_when_free(
        lambda: api.post(path, json=body),
        busy='job_busy',
        on_active=follow_up_ends,
        timeout=BACKUP_S,
    )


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


@pytest.fixture(scope='module', autouse=True)
def backed_up(api: Any) -> None:
    """The default backup place exists and holds a backup made now."""
    compose(
        'run', '--rm', '--no-deps', '-T', 'backup-worker',
        'python', '-m', 'scripts.backup.cli', 'init',
        '--host-dir', str(VERIFY_DATA_DIR / 'backup' / 'local'),
        timeout=600,
    )  # fmt: skip
    targets = {t['name']: t for t in _overview(api)['targets']}
    assert DEFAULT_TARGET in targets, (
        f'backup init made no place {DEFAULT_TARGET!r}: {sorted(targets)}'
    )
    resp = _start(api, f'/curation/backup/targets/{targets[DEFAULT_TARGET]["target_id"]}/run')
    assert resp.status_code == 202, resp.text
    job = wait_job(api, resp.json()['id'], timeout=BACKUP_S, prefix='/curation')
    assert job['status'] == 'completed', job


def _point(api: Any) -> tuple[str, dict[str, Any]]:
    for target in _overview(api)['targets']:
        resp = api.get(
            f'/curation/backup/targets/{target["target_id"]}/restore_points', params={'limit': 1}
        )
        assert resp.status_code == 200, resp.text
        points = resp.json()['points']
        if points:
            return str(target['target_id']), points[0]
    pytest.fail("no target holds a restore point after the module's own backup", pytrace=False)


def _restore(api: Any) -> set[str]:
    target_id, point = _point(api)
    body = {'target_id': target_id, 'run_id': point['run_id'], 'confirm': point['confirm_phrase']}
    resp = _start(api, '/curation/backup/restore', body)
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
    resp = _start(api, f'/curation/backup/restore/{action}')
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
