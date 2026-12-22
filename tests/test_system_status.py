"""``GET {api_prefix}/system/status``: the rows the System status page lists, made from the
readiness payload of ``/ready`` (the probes are the readiness probes; these tests stub them)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.system_status import system_status


_VLM_OFF: dict[str, Any] = {'reachable': False, 'configured': False}


def _payload(**services: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'database': {'ok': True, 'detail': 'ok'},
        'queue': {'ok': True, 'detail': 'ok'},
        'frame_engine': {'ok': True, 'detail': 'is_server_live OK', 'url': 'frame-engine:4601'},
        'core_library': {'ok': True, 'detail': 'ok'},
        'models': {'ok': True, 'detail': '6 required models READY', 'not_ready': [], 'required': 6},
        'faces': {'enabled': True},
        'disk': {
            'ok': True,
            'status': 'ok',
            'volumes': {'data': {'free_ratio': 0.62, 'level': 'ok'}},
        },
    }
    base.update(services)
    return {'status': 'ready', 'version': '0.7.0', 'api_version': 'v1', 'services': base}


def _by_key(payload: dict[str, Any], vlm: dict[str, Any] = _VLM_OFF) -> dict[str, Any]:
    return {row.key: row for row in system_status(payload, vlm).services}


def test_every_service_has_a_row_in_the_order_the_page_lists_them() -> None:
    status = system_status(_payload(), _VLM_OFF)
    assert [r.key for r in status.services] == [
        'api',
        'database',
        'queue',
        'inference',
        'library',
        'models',
        'faces',
        'disk',
        'vlm',
    ]
    assert (status.status, status.version) == ('ready', '0.7.0')
    assert all(r.ok for r in status.services)
    rows = _by_key(_payload())
    assert rows['inference'].label == 'Inference server'
    assert rows['models'].detail == 'All 6 required models are ready.'
    assert rows['inference'].detail == 'The model server answers.'
    assert rows['disk'].detail == '62.0% of the data volume is free'
    assert (rows['api'].detail, rows['api'].label) == ('Version 0.7.0', 'API')


def test_a_healthy_service_has_one_word_whichever_service_it_is() -> None:
    rows = _by_key(_payload(), {'reachable': True, 'configured': True, 'model': 'qwen-vl'})
    assert {r.level_label for r in rows.values()} == {'OK'}
    assert rows['vlm'].detail == 'qwen-vl'


def test_a_labelling_model_that_is_not_set_up_is_off_not_a_fault() -> None:
    row = _by_key(_payload())['vlm']
    assert (row.ok, row.level, row.level_label) == (True, 'off', 'Not set up')
    assert 'Needed only for labeling' in row.detail


def test_a_configured_labelling_model_that_does_not_answer_is_not_reachable() -> None:
    vlm = {'reachable': False, 'configured': True, 'model': 'qwen-vl', 'last_error': 'timeout'}
    row = _by_key(_payload(), vlm)['vlm']
    assert (row.ok, row.level, row.level_label) == (False, 'error', 'Not reachable')
    assert row.detail == 'qwen-vl: timeout'


def test_a_down_service_is_down_with_what_the_probe_said() -> None:
    payload = _payload(
        database={'ok': False, 'detail': 'timeout after 2.0s'},
        disk={
            'ok': False,
            'status': 'critical',
            'volumes': {'data': {'free_ratio': 0.02, 'level': 'critical'}},
        },
    )
    payload['status'] = 'not_ready'
    rows = _by_key(payload)
    assert (rows['database'].ok, rows['database'].detail) == (False, 'timeout after 2.0s')
    assert rows['disk'].ok is False
    assert rows['disk'].detail == '2.0% of the data volume is free'
    assert system_status(payload, _VLM_OFF).status == 'not_ready'


@pytest.mark.parametrize(
    ('status', 'ratio', 'ok', 'level', 'label'),
    [
        ('ok', 0.62, True, 'ok', 'OK'),
        ('low', 0.064, True, 'warning', 'Low'),
        ('critical', 0.02, False, 'error', 'Critical'),
    ],
)
def test_the_disk_row_carries_its_level_and_the_word_for_it(
    status: str, ratio: float, ok: bool, level: str, label: str
) -> None:
    disk = {'ok': ok, 'status': status, 'volumes': {'data': {'free_ratio': ratio, 'level': status}}}
    row = _by_key(_payload(disk=disk))['disk']
    assert (row.level, row.level_label) == (level, label)


def test_a_probed_row_is_ok_or_a_problem() -> None:
    rows = _by_key(_payload(database={'ok': False, 'detail': 'down'}))
    assert (rows['database'].level, rows['database'].level_label) == ('error', 'Problem')
    assert (rows['queue'].level, rows['queue'].level_label) == ('ok', 'OK')
    assert rows['faces'].level == 'ok'


def test_a_service_readiness_did_not_judge_has_no_row() -> None:
    payload = _payload()
    for name in ('core_library', 'models'):
        del payload['services'][name]
    assert [r.key for r in system_status(payload, _VLM_OFF).services] == [
        'api',
        'database',
        'queue',
        'inference',
        'faces',
        'disk',
        'vlm',
    ]


def test_faces_only_inform_so_their_row_is_never_down() -> None:
    off = _by_key(
        _payload(faces={'enabled': False, 'detail': 'faces are off; no face data stored'})
    )
    assert off['faces'].ok is True
    assert off['faces'].detail == 'faces are off; no face data stored'
    assert _by_key(_payload())['faces'].detail == 'Face recognition is on.'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import global_status

    async def readiness() -> tuple[int, dict[str, Any]]:
        return 503, {**_payload(database={'ok': False, 'detail': 'down'}), 'status': 'not_ready'}

    async def vlm_status(*, scoped: bool = True) -> dict[str, Any]:
        assert scoped is False
        return _VLM_OFF

    monkeypatch.setattr(global_status, 'readiness_payload', readiness)
    monkeypatch.setattr(global_status, 'vlm_status', vlm_status)
    app = FastAPI()
    app.include_router(global_status.global_router, prefix='/curation')
    return TestClient(app)


def test_the_route_answers_200_with_the_rows_even_when_the_deployment_is_not_ready(
    client: TestClient,
) -> None:
    response = client.get('/curation/system/status')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'not_ready'
    assert next(r for r in body['services'] if r['key'] == 'database')['ok'] is False
