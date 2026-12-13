"""``GET`` and ``PUT {P}/privacy`` over a scripted service: the route's own work (the wire models, the refusals' status
and body, the old routes gone). The rules of the service are in ``tests/services/test_privacy_policy.py``."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.crops_route_fakes import crops_client
from src.core.db_session import get_db
from src.routers.curation import privacy as route
from src.schemas.curation.privacy import PrivacySettings, PrivacyUpdate, SurfaceActions
from src.services.curation import privacy_policy


BASE = '/curation/projects/default'
SHOW = {'in_app': 'show', 'shares': 'show', 'exports': 'show'}
BODY = {
    'plate_mode': 'raw',
    'raw_retention_days': 30,
    'faces': {'in_app': 'blur', 'shares': 'hide', 'exports': 'show'},
    'plates': SHOW,
    'expected_revision': 2,
}


def _settings(update: PrivacyUpdate | None = None) -> PrivacySettings:
    return PrivacySettings(
        plate_mode='raw',
        ceiling='raw',
        effective_mode='raw',
        modes_offered=['off', 'raw'],
        raw_retention_days=None if update is None else update.raw_retention_days,
        faces=SurfaceActions(**SHOW) if update is None else update.faces,
        plates=SurfaceActions(**SHOW) if update is None else update.plates,
        faces_enabled=True,
        outbound_covers=False,
        revision=0 if update is None else update.expected_revision + 1,
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    seen: list[PrivacyUpdate] = []
    state: dict[str, Any] = {'refuse': None}

    async def get_policy(_session: Any, _project: uuid.UUID) -> PrivacySettings:
        return _settings()

    async def change_policy(
        _session: Any, _project: uuid.UUID, body: PrivacyUpdate
    ) -> PrivacySettings:
        seen.append(body)
        if state['refuse'] is not None:
            raise state['refuse']
        return _settings(body)

    monkeypatch.setattr(route.privacy_policy, 'get_policy', get_policy)
    monkeypatch.setattr(route.privacy_policy, 'change_policy', change_policy)
    monkeypatch.setattr(route, 'current_project_id', lambda: uuid.UUID(int=77))
    api = crops_client()

    async def no_session() -> Any:
        yield object()

    api.app.dependency_overrides[get_db] = no_session
    api.seen = seen
    api.state = state
    return api


def test_get_serves_the_settings_with_every_action_and_the_face_switch(client: Any) -> None:
    res = client.get(f'{BASE}/privacy')

    assert res.status_code == 200
    body = res.json()
    assert body['plate_mode'] == 'raw'
    assert body['faces'] == SHOW
    assert body['plates'] == SHOW
    assert body['faces_enabled'] is True
    assert body['outbound_covers'] is False
    assert body['revision'] == 0
    assert PrivacySettings.model_validate(body)


def test_put_hands_the_service_the_whole_row_and_answers_the_new_settings(client: Any) -> None:
    res = client.put(f'{BASE}/privacy', json=BODY)

    assert res.status_code == 200
    (seen,) = client.seen
    assert seen.faces.shares == 'hide'
    assert seen.expected_revision == 2
    assert res.json()['revision'] == 3
    assert res.json()['faces']['in_app'] == 'blur'


@pytest.mark.parametrize(
    'broken',
    [
        {'plates': None},  # left out below
        {'plate_mode': 'keyed'},
        {'faces': {'in_app': 'cover', 'shares': 'show', 'exports': 'show'}},
        {'raw_retention_days': 0},
        {'expected_revision': -1},
        {'face_in_app': 'blur'},  # a column name is not a wire name
    ],
)
def test_a_body_the_model_refuses_is_a_422_and_reaches_no_service(
    client: Any, broken: dict[str, Any]
) -> None:
    body = {**BODY, **broken}
    body = {k: v for k, v in body.items() if v is not None}

    res = client.put(f'{BASE}/privacy', json=body)

    assert res.status_code == 422
    assert client.seen == []


@pytest.mark.parametrize(
    ('status', 'code'),
    [
        (409, 'revision_conflict'),
        (409, 'plate_text_unavailable'),
        (422, 'plate_text_mode_above_ceiling'),
    ],
)
def test_a_refusal_keeps_its_status_and_its_error_code(client: Any, status: int, code: str) -> None:
    client.state['refuse'] = privacy_policy.PolicyRefusedError(status, code, 'because')

    res = client.put(f'{BASE}/privacy', json=BODY)

    assert res.status_code == status
    assert res.json()['detail'] == {'error': code, 'message': 'because'}


def test_the_old_plate_text_policy_routes_are_gone(client: Any) -> None:
    assert client.get(f'{BASE}/plate_text/policy').status_code == 404
    assert client.put(f'{BASE}/plate_text/policy', json={'mode': 'raw'}).status_code in {404, 405}
