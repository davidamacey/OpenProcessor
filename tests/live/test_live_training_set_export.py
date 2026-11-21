"""Live: the training-set choice decides what an export writes and what the readiness counts say.

Owed to the wave run on the harness stack (``docker/test/compose.yml``). One uploaded picture gives
one detector box; a person labels it, so it is exportable. With its detector switched off (saved, or
sent with the one request) the export holds none of it and the status says why; switched on the
export holds it and ``n_objects`` equals the export's ``object_count``. The choice itself surviving
an API restart is ``test_live_training_set.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from ._ingest_support import IngestProject, ingest_project, picture
from .conftest import wait_until


pytestmark = pytest.mark.live

DETECTORS_OFF = 'Every labelled object belongs to a detector that is switched off for training.'


def test_an_export_and_its_readiness_follow_the_detector_choice(api: Any, opensearch: Any) -> None:
    with ingest_project(api, opensearch, 'tsexport') as project:
        _check(api, project)


def _label_the_detected_object(api: Any, project: IngestProject) -> None:
    uploaded = api.post(
        f'{project.prefix}/ingest/upload',
        files=[('images', ('one.jpg', picture((30, 30, 200)), 'image/jpeg'))],
    )
    assert uploaded.status_code == 200, uploaded.text
    items = wait_until(
        lambda: api.get(f'{project.prefix}/crops', params={'limit': 10}).json().get('crops'),
        timeout=90.0,
    )
    assert items, 'the engine gave the picture no object'
    classes = api.get(f'{project.prefix}/classes').json()['classes']
    labelled = api.put(
        f'{project.prefix}/crops/{items[0]["id"]}/label',
        json={'class_id': int(classes[0]['class_id']), 'label_source': 'human'},
    )
    assert labelled.status_code == 200, labelled.text


def _status(api: Any, project: IngestProject) -> dict[str, Any]:
    resp = api.get(f'{project.prefix}/export/status')
    assert resp.status_code == 200, resp.text
    return resp.json()


def _check(api: Any, project: IngestProject) -> None:
    _label_the_detected_object(api, project)
    before = api.get(f'{project.prefix}/training_set').json()
    off = before['detectors'][0]['id']

    on = _status(api, project)
    assert (on['can_export'], on['n_objects'], on['n_objects_capped']) == (True, 1, False)
    exported = api.post(f'{project.prefix}/export/yolo', json={'excluded_detectors': []})
    assert exported.status_code == 200, exported.text
    assert exported.json()['object_count'] == on['n_objects']

    # one request's choice does not touch the saved one
    refused = api.post(f'{project.prefix}/export/yolo', json={'excluded_detectors': [off]})
    assert refused.status_code == 422, refused.text
    assert 'nothing to export' in str(refused.json()['detail'])
    assert _status(api, project)['n_objects'] == 1
    unknown = api.post(f'{project.prefix}/export/yolo', json={'excluded_detectors': ['ghost@9']})
    assert unknown.status_code == 422, unknown.text
    assert unknown.json()['detail']['valid_ids'], unknown.text

    saved = api.put(
        f'{project.prefix}/training_set/detectors',
        json={'excluded_detectors': [off], 'expected_revision': before['revision']},
    )
    assert saved.status_code == 200, saved.text
    now = _status(api, project)
    assert (now['can_export'], now['n_objects']) == (False, 0)
    assert now['blocking_reasons'] == [DETECTORS_OFF]
    assert api.post(f'{project.prefix}/export/yolo', json={}).status_code == 422

    # a request that sends [] puts every detector in for that export
    again = api.post(f'{project.prefix}/export/yolo', json={'excluded_detectors': []})
    assert again.status_code == 200, again.text
    assert again.json()['object_count'] == 1
