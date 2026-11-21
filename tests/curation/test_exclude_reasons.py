"""The exclude reasons are a served vocabulary (`GET /exclude_reasons`), and the exclude
write accepts exactly those: an unknown reason is refused, `not_an_object` is a person's soft
delete of a box that was never an object."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config
from src.domain.exclude_reasons import ExcludeReason
from src.domain.item_geometry import NOT_AN_OBJECT
from src.routers.curation import crops_exclude
from src.services.curation.exclusion import ExclusionResult


ITEMS = base_curation_config().items_index
BASE = '/curation/projects/default'


def _client(fake: Any) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    async def no_session() -> Any:
        yield None  # explicit crop_ids resolve without a statement

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


def test_reasons_are_served() -> None:
    resp = _client(QueryFakeOpenSearch()).get(f'{BASE}/exclude_reasons')
    assert resp.status_code == 200
    reasons = resp.json()['reasons']
    assert [r['id'] for r in reasons] == list(get_args(ExcludeReason))
    assert all(r['label'].strip() for r in reasons)
    assert NOT_AN_OBJECT in {r['id'] for r in reasons}


def test_left_out_of_training_is_served_with_its_confirm_sentence() -> None:
    resp = _client(QueryFakeOpenSearch()).get(f'{BASE}/exclude_reasons')
    by_id = {r['id']: r for r in resp.json()['reasons']}
    assert by_id['left_out_of_training']['label'] == 'Left out of the training set'
    assert (
        by_id['left_out_of_training']['confirm']
        == 'It leaves the training set. You can put it back.'
    )
    assert {r['confirm'] for i, r in by_id.items() if i != 'left_out_of_training'} == {None}


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str]] = []

    async def exclude(self, ids: Any, *, reason: str, target: str) -> ExclusionResult:
        self.calls.append((list(ids), reason))
        return ExclusionResult(list(ids), [], 'op-1')


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr(crops_exclude, 'exclude_items', rec.exclude)
    return rec


def test_unknown_reason_is_refused(recorder: _Recorder) -> None:
    fake = QueryFakeOpenSearch({ITEMS: {'a': {'crop_id': 'a'}}})
    resp = _client(fake).post(
        f'{BASE}/crops/batch_exclude', json={'crop_ids': ['a'], 'reason': 'because'}
    )
    assert resp.status_code == 422
    assert recorder.calls == []


@pytest.mark.parametrize('reason', get_args(ExcludeReason))
def test_every_served_reason_is_accepted_and_recorded(reason: str, recorder: _Recorder) -> None:
    fake = QueryFakeOpenSearch({ITEMS: {'a': {'crop_id': 'a'}}})
    resp = _client(fake).post(
        f'{BASE}/crops/batch_exclude', json={'crop_ids': ['a'], 'reason': reason}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {'excluded': 1, 'updated_ids': ['a'], 'errors': 0, 'op_id': 'op-1'}
    assert recorder.calls == [(['a'], reason)]
