"""Live: an ingest while the frame engine cannot take a photo (plan 13a: 503 ``engine_unavailable``,
and a bulk run that waits instead of giving up).

Every photo of an ingest goes to the frame engine; the harness's engine (the native stub)
refuses on request (``tests/live/_engine.py``). What a user must never meet: a half-stored photo, a
duplicated object, or a bulk run that stops silently.

* An upload while the engine refuses answers 503 ``engine_unavailable`` with ``Retry-After``,
  stores nothing and claims nothing: the same upload after the engine is back stores the photo.
* A bulk run started while the engine refuses does not fail its files: they wait for their retry
  time (the run reports how many), no attempt is used, nothing is stored, and the run completes
  with every file stored after the engine is back.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from . import _compose
from ._engine import Refusal, engine_refuses
from ._ingest_support import IngestProject, ingest_project, picture
from .conftest import wait_for_state, wait_until


pytestmark = pytest.mark.live

FILES = 4
BULK_DONE = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
RED = (200, 30, 30)


@pytest.fixture
def project(api: Any) -> Any:
    """One project per test case: an ingest claims a photo by its content, so a photo stored by
    an earlier case would answer ``duplicate`` and need no engine."""
    with ingest_project(api, 'engdown') as handle:
        yield handle


def _upload(api: Any, project: IngestProject, colour: tuple[int, int, int]) -> Any:
    return api.post(
        f'{project.prefix}/ingest/upload',
        files=[('images', ('photo.jpg', picture(colour), 'image/jpeg'))],
        data={'image_paths': json.dumps(['phone/photo.jpg'])},
    )


@pytest.mark.parametrize('mode', ['not_ready', 'unavailable'])
def test_an_upload_while_the_engine_refuses_answers_503_and_stores_nothing(
    api: Any, project: IngestProject, mode: Refusal
) -> None:
    before = (project.count_rows('photos'), project.count_rows('items'))
    # the photo must be new to the project, or the upload needs no engine and answers 200
    assert before == (0, 0), 'the project already holds a photo'

    with engine_refuses(mode):
        refused = _upload(api, project, RED)

    assert refused.status_code == 503, refused.text
    assert refused.json()['code'] == 'engine_unavailable', refused.text
    assert int(refused.headers['Retry-After']) >= 1, dict(refused.headers)
    assert (
        project.count_rows('photos'),
        project.count_rows('items'),
    ) == before, 'a refused photo left rows behind'

    # resending is safe: the photo was not claimed, so it is stored, not a duplicate
    again = _upload(api, project, RED)
    assert again.status_code == 200, again.text
    assert [r['status'] for r in again.json()['results']] == ['success'], again.text
    assert project.count_rows('photos') == 1


def _ledger(run_id: str) -> list[tuple[str, int, bool]]:
    """``(status, attempts, has a retry time)`` of every file of the run's source."""
    out = _compose.psql(
        'SELECT f.status, f.attempts, f.retry_at IS NOT NULL FROM ingest_source_files f '
        "WHERE f.source_id = (SELECT (params->>'source_id')::uuid FROM jobs "
        f"WHERE id = '{run_id}') ORDER BY f.file_key"
    )
    rows = [line.split('|') for line in out.splitlines()]
    return [(status, int(attempts), retry == 't') for status, attempts, retry in rows]


def test_a_bulk_run_started_while_the_engine_refuses_waits_and_completes_when_it_is_back(
    api: Any,
) -> None:
    with ingest_project(api, 'engwait') as project:
        folder = project.host_dir / 'wait'
        folder.mkdir(parents=True)
        for i in range(FILES):
            (folder / f'{i}.jpg').write_bytes(picture((i * 50 + 10, 90, 200 - i * 40)))
        body = {
            'folder': f'{project.container_dir}/wait',
            'source': 'engine_wait',
            'batch_size': 2,
            # both batches are in flight together, so their files wait together: one after the other,
            # the first batch's retry time would pass while the sender still retries the second
            'concurrency': 2,
        }

        def fetch() -> dict[str, Any]:
            return api.get(f'{project.prefix}/ingest/bulk/{run_id}').json()

        with engine_refuses('not_ready'):
            started = api.post(f'{project.prefix}/ingest/bulk', json=body)
            assert started.status_code == 202, started.text
            run_id = started.json()['run_id']
            # the sender retries each batch's 503 ten times (``BUSY_MAX_ATTEMPTS``: the longer of the
            # 5 s ``Retry-After`` and a backoff doubling to 30 s, about 160 s in all), then records
            # the files as waiting for 60 s; the run reports them and goes on running
            if not wait_until(
                lambda: fetch()['progress'].get('waiting') == FILES, timeout=300, interval=2.0
            ):
                seen = fetch()
                pytest.fail(
                    f'progress.waiting never reached {FILES}; status {seen["status"]!r}\n'
                    f'progress: {json.dumps(seen["progress"], sort_keys=True)}\n'
                    f'ledger (status, attempts, has a retry time): {_ledger(run_id)}'
                )
            assert fetch()['status'] == 'running', fetch()
            assert _ledger(run_id) == [('failed', 0, True)] * FILES, (
                'a waiting file uses no attempt'
            )
            assert project.count_rows('photos') == 0

        run = wait_for_state(fetch, lambda r: r['status'] in BULK_DONE, timeout=300)

        assert run['status'] == 'completed', run
        assert project.count_rows('photos') == FILES
        assert _ledger(run_id) == [('done', 0, False)] * FILES
        failures = api.get(f'{project.prefix}/ingest/bulk/{run_id}/failures').json()
        assert failures['total'] == 0, failures
