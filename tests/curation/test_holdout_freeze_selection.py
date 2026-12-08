"""``POST /curation/test_holdout/freeze``: the selection algorithm, the wire contract and the route's
answers to what the service raises. The statements and the writes: ``tests/db/test_holdout_freeze.py``;
the service's own decisions: ``tests/curation/test_holdout_freeze_errors.py``."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.curation import holdout as test_holdout_module, holdout_freeze as svc
from src.services.curation.holdout import compute_holdout_sha, select_test_holdout


URL = '/curation/projects/default/test_holdout/freeze'
RESULT = svc.FreezeResult(
    n_frozen=6,
    moved_by_near_dup=0,
    n_classes_covered=1,
    test_holdout_sha='abc',
    per_class_counts={'3': 6},
    percent=20,
    min_per_class=test_holdout_module.MIN_TEST_PER_CLASS,
)


def _crop_ids(prefix: str, n: int) -> list[str]:
    return [f'{prefix}_{i:03d}' for i in range(n)]


@pytest.fixture
def freeze(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The service, replaced: what the route does with its answer is what is tested."""
    fake = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(svc, 'freeze_test_holdout', fake)
    return fake


@pytest.fixture
def client() -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router
    from src.routers.curation.near_dup_gate import require_near_dup_freezable

    async def no_session() -> Any:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_session
    # a fresh near-duplicate state (the refusal itself is covered in tests/near_duplicates)
    app.dependency_overrides[require_near_dup_freezable] = lambda: None
    return TestClient(app)


def test_freeze_zero_rows_raises(client: TestClient, freeze: AsyncMock) -> None:
    """A cohort that resolves to zero crops answers 422, not 200 with ``sha256('')``."""
    freeze.side_effect = svc.EmptyHoldoutCohortError(0, 0)
    r = client.post(URL, json={'percent': 20})
    assert r.status_code == 422, r.text
    assert 'zero' in r.text.lower()


def test_freeze_answers_409_when_a_holdout_exists_and_when_another_request_writes_it(
    client: TestClient, freeze: AsyncMock
) -> None:
    freeze.side_effect = svc.HoldoutExistsError
    exists = client.post(URL, json={'percent': 20})
    freeze.side_effect = svc.FreezeInProgressError
    busy = client.post(URL, json={'percent': 20})

    assert (exists.status_code, busy.status_code) == (409, 409)
    assert 'force' in exists.text
    assert busy.json()['detail'] == 'freeze in progress'


def test_freeze_passes_percent_and_force_to_the_service(
    client: TestClient, freeze: AsyncMock
) -> None:
    r = client.post(f'{URL}?force=true', json={'percent': 20})
    assert r.status_code == 200, r.text
    freeze.assert_awaited_once()
    assert freeze.await_args_list[0].kwargs == {'percent': 20, 'force': True}


def test_single_holdout_implementation() -> None:
    """There is exactly one holdout-selection algorithm (Appendix C Decision 1): the freeze
    service's ``select_test_holdout`` is the canonical module's function object, not a copy."""
    assert svc.select_test_holdout is test_holdout_module.select_test_holdout


def test_select_test_holdout_min_five_floor_and_determinism() -> None:
    by_class = {1: _crop_ids('x', 3), 2: _crop_ids('y', 50)}
    chosen_a, per_class_a = select_test_holdout(by_class, fraction=0.1)
    chosen_b, per_class_b = select_test_holdout(by_class, fraction=0.1)

    assert chosen_a == chosen_b
    assert per_class_a == per_class_b
    # class 1 only has 3 candidates -- floor of 5 caps at the bucket size.
    assert per_class_a['1'] == 3
    # class 2 has 50 candidates at fraction 0.1 -> 5, at/above the floor.
    assert per_class_a['2'] == 5
    assert compute_holdout_sha(chosen_a) == compute_holdout_sha(list(reversed(chosen_a)))


def test_the_no_class_stratum_is_selected_like_any_class() -> None:
    chosen, per_class = select_test_holdout({-1: _crop_ids('n', 8), 1: _crop_ids('c', 8)})
    assert per_class == {'-1': 5, '1': 5}
    assert len(chosen) == 10


def test_freeze_rejects_a_seed_with_422(client: TestClient, freeze: AsyncMock) -> None:
    """A ``seed`` is an unknown field: ``422`` before the service runs."""
    r = client.post(URL, json={'percent': 20, 'seed': 42})
    assert r.status_code == 422, r.text
    assert 'seed' in r.text
    freeze.assert_not_called()


def test_freeze_response_names_the_selection_method(client: TestClient, freeze: AsyncMock) -> None:
    r = client.post(URL, json={'percent': 20})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['selection'] == 'sha1_per_class'
    assert body['min_per_class'] == test_holdout_module.MIN_TEST_PER_CLASS
    assert body['percent'] == 20
    assert body['per_class_counts'] == {'3': 6}


def test_freeze_contract_has_no_seed(client: TestClient) -> None:
    spec = client.get('/openapi.json').json()
    schemas = spec['components']['schemas']
    request = schemas['TestHoldoutFreezeRequest']
    assert 'seed' not in request['properties']
    assert request.get('additionalProperties') is False
    response = schemas['TestHoldoutFreezeResponse']
    selection = response['properties']['selection']
    assert selection.get('const') == 'sha1_per_class' or selection.get('enum') == ['sha1_per_class']
