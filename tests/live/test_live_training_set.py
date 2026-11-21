"""Live: the training-set detector choice is saved per project and survives an API restart.

Owed to the wave run on the harness stack (``docker/test/compose.yml``). With lane S7e the export
half is added: an export with one detector switched off holds none of its objects; switched on, it
does.
"""

from __future__ import annotations

from typing import Any

import pytest

from . import _compose
from ._ingest_support import IngestProject, ingest_project, picture
from .conftest import wait_until


pytestmark = pytest.mark.live


def _api_answers(api: Any) -> bool:
    try:
        return api.get('/live').status_code == 200
    except Exception:  # the API is still restarting
        return False


def test_a_detector_switched_off_stays_off_after_an_api_restart(api: Any, opensearch: Any) -> None:
    with ingest_project(api, opensearch, 'trainset') as project:
        _check(api, project)


def _check(api: Any, project: IngestProject) -> None:
    uploaded = api.post(
        f'{project.prefix}/ingest/upload',
        files=[('images', ('one.jpg', picture((200, 30, 30)), 'image/jpeg'))],
    )
    assert uploaded.status_code == 200, uploaded.text
    before = api.get(f'{project.prefix}/training_set').json()
    assert before['detectors'], before
    assert all(d['in_training_set'] for d in before['detectors'])
    off = before['detectors'][0]['id']
    saved = api.put(
        f'{project.prefix}/training_set/detectors',
        json={'excluded_detectors': [off], 'expected_revision': before['revision']},
    )
    assert saved.status_code == 200, saved.text
    _compose.compose('restart', 'api', timeout=240)
    wait_until(lambda: _api_answers(api), timeout=120.0)
    after = api.get(f'{project.prefix}/training_set').json()
    assert {d['id']: d['in_training_set'] for d in after['detectors']}[off] is False
    assert after['revision'] == saved.json()['revision']
    stale = api.put(
        f'{project.prefix}/training_set/detectors',
        json={'excluded_detectors': [], 'expected_revision': before['revision']},
    )
    assert stale.status_code == 409, stale.text
