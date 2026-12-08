"""Live cohort-(c) scenarios: the VLM-backed write paths, plus the
restart-durability check.

What the fake VLM proves — and what it does not
-----------------------------------------------
The fake returns a **fixed** answer per prompt kind. That makes these
tests a proof of *wiring and persistence*: the router builds a
well-formed OpenAI request, the labeler's parser understands the reply,
and the parsed verdict reaches the record and is served under the documented field
names. It proves **nothing about label quality** — no real model is
involved anywhere in this file.

This module runs last in the package (alphabetically), which is
deliberate: its final test recreates the API container, so nothing may
depend on in-process state afterwards.
"""

from __future__ import annotations

from typing import Any

import pytest

from ._record import cohort_crop_ids, history, item_doc, newest_vlm_raw_label
from .conftest import API_URL, compose, wait_job, wait_until


pytestmark = pytest.mark.live

FAKE_CLASS = 'box'
FAKE_REGION_TEXT = 'FAKE-LABEL-0042'


def _batch(api_client: Any, route: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Start a VLM batch (202 with the job id) and return the finished job's ``result``.

    The outcome is on ``GET /jobs/{job_id}`` (docs/design/curation_api_contract.md, VLM routes).
    """
    resp = api_client.post(route, json=payload)
    assert resp.status_code == 202, resp.text
    job = wait_job(api_client, resp.json()['job_id'])
    assert job['status'] == 'completed', job
    result: dict[str, Any] = job['result']
    return result


def test_vlm_label_batch_persists_the_exact_fake_answer(api_client: Any, fake_vlm: Any) -> None:
    crop_ids = cohort_crop_ids('cnd10001', 4)
    assert len(crop_ids) == 4

    body = _batch(api_client, '/vlm/label_batch', {'crop_ids': crop_ids})
    assert body['predicted'] == len(crop_ids), body
    assert body['updated'] == len(crop_ids), body
    assert body['new_class_proposals'] == []

    for crop_id in crop_ids:
        src = item_doc(api_client, crop_id)
        assert src['class_name'] == FAKE_CLASS, crop_id
        assert src['class_source'] == 'vlm'
        # A VLM answer is a machine opinion, not a claim: it names its source, not a label source.
        assert src['label_source'] == ''
        assert src['vlm_confidence'] == 'high'
        # The raw answer is kept verbatim on every branch so the terms
        # aggregation can quantify what the model actually said. It is served as
        # ``vlm_raw_class`` only when it names no registry class, so a matched answer
        # is read from the opinion row.
        assert src['vlm_raw_class'] is None
        assert newest_vlm_raw_label(crop_id) == FAKE_CLASS
        # The history lists claims only: a machine opinion is no entry of it.
        assert all(e['label_source'] != 'vlm' for e in history(api_client, crop_id)), crop_id
        # A VLM write must never claim human validation.
        assert src.get('class_validated') is not True

    counts = fake_vlm.get('/__stats').json()['counts']
    assert counts.get('class_open', 0) >= 1, counts


def test_vlm_label_batch_leaves_human_owned_crops_alone(api_client: Any) -> None:
    listed = api_client.get('/crops', params={'class_source': 'human', 'limit': 2})
    assert listed.status_code == 200, listed.text
    human_ids = [c['crop_id'] for c in listed.json()['crops']]
    assert human_ids, 'precondition: human-labeled crops must exist'
    before = {cid: item_doc(api_client, cid)['class_id'] for cid in human_ids}

    body = _batch(api_client, '/vlm/label_batch', {'crop_ids': human_ids})
    assert body['updated'] == 0, body

    for cid, class_id in before.items():
        assert item_doc(api_client, cid)['class_id'] == class_id


def test_vlm_label_batch_caps_the_request_size(api_client: Any) -> None:
    resp = api_client.post('/vlm/label_batch', json={'crop_ids': [f'x{i}' for i in range(65)]})
    assert resp.status_code == 400, resp.text


def test_assist_verify_persists_the_verdict(api_client: Any, fake_vlm: Any) -> None:
    import time

    crop_ids = cohort_crop_ids('rgn', 40)[-3:]
    # One verdict per stored box, and a seeded crop holds several.
    n_boxes = sum(len(item_doc(api_client, cid)['region_boxes']) for cid in crop_ids)
    assert n_boxes > len(crop_ids)

    resp = api_client.post(
        '/assist/runs',
        json={
            'target': {'kind': 'crops', 'crop_ids': crop_ids},
            'actions': ['verify'],
            'dry_run': False,
        },
    )
    assert resp.status_code == 202, resp.text
    run_id = resp.json()['run_id']
    for _ in range(120):
        state = api_client.get(f'/assist/runs/{run_id}').json()
        if state['status'] not in ('queued', 'running'):
            break
        time.sleep(0.5)
    assert state['result']['verify']['boxes'] == n_boxes, state

    for crop_id in crop_ids:
        src = item_doc(api_client, crop_id)
        assert src['region_verified'] is True, crop_id
        assert src['region_reason'], crop_id


def test_state_survives_an_api_container_restart(api_client: Any) -> None:
    """Recreate ONLY the API container and re-read everything.

    Every write this suite made lives in the record or on a mounted
    volume, never in process memory — a restarted API must observe an
    identical world.
    """
    labelled = cohort_crop_ids('cnd10001', 4)
    before_docs = {cid: item_doc(api_client, cid)['class_name'] for cid in labelled}
    before_classes = api_client.get('/classes').json()['classes']
    before_holdout = api_client.get('/test_holdout/stats').json()['total']
    before_exports = api_client.get('/export/datasets').json()['count']

    compose('up', '-d', '--force-recreate', '--no-deps', 'api', timeout=600)

    import httpx

    ready = wait_until(lambda: _probe(httpx, f'{API_URL}/live'), timeout=180, interval=2.0)
    assert ready, 'the API container did not come back up'

    after_classes = api_client.get('/classes').json()['classes']
    assert [c['class_id'] for c in after_classes] == [c['class_id'] for c in before_classes]
    assert [c['class_name'] for c in after_classes] == [c['class_name'] for c in before_classes]
    assert api_client.get('/test_holdout/stats').json()['total'] == before_holdout
    assert api_client.get('/export/datasets').json()['count'] == before_exports
    for crop_id, class_name in before_docs.items():
        assert api_client.get(f'/crops/{crop_id}').json()['class_name'] == class_name


def _probe(httpx_module: Any, url: str) -> bool:
    try:
        return httpx_module.get(url, timeout=5.0).status_code == 200
    except Exception:
        return False
