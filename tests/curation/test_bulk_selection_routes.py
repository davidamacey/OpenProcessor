"""Bulk item writes on a selection: exclude / unexclude / label by filter, with a
dry run that counts exactly what the write then changes."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config import get_curation_config
from src.core.db_session import get_db
from src.routers.curation import _common, crops_exclude
from src.services.curation import index_bootstrap
from src.services.curation.exclusion import ExclusionResult


pytestmark = pytest.mark.usefixtures('label_ops_state')


P = f'{_common.config.api_prefix}/projects/default'


pytest_plugins = ['_records_world', 'curation.jobs_a.optin_queue']


def _items() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i in range(6):
        out[f'p{i}'] = {
            'crop_id': f'p{i}',
            'proposal_name': 'person',
            'confidence': 0.3 + i / 10,
            'class_source': 'item_proposal',
            'cluster_id': 10_001,
        }
    out['c0'] = {'crop_id': 'c0', 'proposal_name': 'car', 'confidence': 0.9, 'cluster_id': 10_002}
    out['held'] = {
        'crop_id': 'held',
        'proposal_name': 'person',
        'confidence': 0.9,
        'test_holdout': True,
    }
    return out


class _Registry:
    class _Entry:
        class_name = 'widget'

    async def snapshot(self, *_a: Any, **_k: Any) -> Any:
        return self

    def validate_id(self, class_id: int) -> bool:
        return class_id == 1

    def get(self, class_id: int) -> Any:
        return self._Entry() if class_id == 1 else None


@pytest.fixture
def fake() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch({get_curation_config().items_index: _items()})


class _Exclusions:
    """Stands in for the claim write (``tests/db/test_label_writes.py`` covers the real one): it
    records what the route asked for and flags the fake index, which the selection reads (those
    reads move to the record in lane S2b)."""

    def __init__(self, fake: QueryFakeOpenSearch) -> None:
        self.fake = fake
        self.reasons: list[str] = []
        self.targets: list[str] = []

    def _flag(self, ids: Any, value: bool) -> None:
        docs = self.fake.docs(get_curation_config().items_index)
        for crop_id in ids:
            docs[crop_id]['class_excluded'] = value

    async def exclude(self, ids: Any, *, reason: str, target: str) -> ExclusionResult:
        self.reasons.append(reason)
        self.targets.append(target)
        self._flag(ids, True)
        return ExclusionResult(list(ids), [], 'op-exclude' if ids else None)

    async def restore(self, ids: Any, *, target: str) -> ExclusionResult:
        self.targets.append(target)
        wrote = [
            i
            for i in ids
            if self.fake.docs(get_curation_config().items_index)[i].get('class_excluded')
        ]
        self._flag(ids, False)
        return ExclusionResult(wrote, [], 'op-restore' if wrote else None)


@pytest.fixture
def exclusions(monkeypatch: pytest.MonkeyPatch, fake: QueryFakeOpenSearch) -> _Exclusions:
    stand_in = _Exclusions(fake)
    monkeypatch.setattr(crops_exclude, 'exclude_items', stand_in.exclude)
    monkeypatch.setattr(crops_exclude, 'restore_items', stand_in.restore)
    return stand_in


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch, fake: QueryFakeOpenSearch, exclusions: _Exclusions
) -> Any:
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    monkeypatch.setattr('src.routers.curation.crops_write.get_class_registry', _Registry)
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    app.dependency_overrides[get_db] = lambda: MagicMock()  # explicit ids read no row
    with TestClient(app) as c:
        yield c


def _excluded(fake: QueryFakeOpenSearch) -> set[str]:
    return {
        k
        for k, d in fake.docs(get_curation_config().items_index).items()
        if d.get('class_excluded')
    }


PEOPLE = {'filter': {'class_names': ['person'], 'conf_max': 0.55}}


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'crop_ids': ['p0'], 'selection': PEOPLE},
        {'selection': {'filter': {}}},
        {'selection': {'crop_ids': ['p0'], 'limit': 2}},
    ],
)
def test_exactly_one_target_form_and_no_unbounded_selection(
    client: TestClient, body: dict[str, Any]
) -> None:
    assert client.post(f'{P}/crops/batch_exclude', json=body).status_code == 422


def test_explicit_ids_still_work_unchanged(client: TestClient, fake: QueryFakeOpenSearch) -> None:
    r = client.post(f'{P}/crops/batch_exclude', json={'crop_ids': ['p0', 'c0']})
    assert r.json() == {
        'excluded': 2,
        'updated_ids': ['p0', 'c0'],
        'errors': 0,
        'op_id': 'op-exclude',
    }
    assert _excluded(fake) == {'p0', 'c0'}


def test_an_exclude_and_a_restore_serve_the_operation_to_undo(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    client.post(f'{P}/crops/batch_exclude', json={'crop_ids': ['p0', 'p1']})
    r = client.post(f'{P}/crops/batch_unexclude', json={'crop_ids': ['p0', 'p1', 'p2']})
    assert r.json() == {
        'unexcluded': 2,
        'updated_ids': ['p0', 'p1'],
        'errors': 0,
        'op_id': 'op-restore',
    }


def test_an_act_that_wrote_nothing_serves_a_null_operation(client: TestClient) -> None:
    again = client.post(f'{P}/crops/batch_unexclude', json={'crop_ids': ['p0']})
    assert again.json() == {'unexcluded': 0, 'updated_ids': [], 'errors': 0, 'op_id': None}
    nothing = client.post(f'{P}/crops/batch_exclude', json={'crop_ids': []})
    assert nothing.json()['op_id'] is None


def test_the_operation_records_whether_ids_or_a_selection_named_the_items(
    client: TestClient, exclusions: _Exclusions, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def resolved(_session: Any, _targets: Any) -> list[str]:
        return ['p0']  # resolving a selection reads the record (tests/db)

    monkeypatch.setattr(crops_exclude, 'selected_crop_ids', resolved)
    client.post(f'{P}/crops/batch_exclude', json={'crop_ids': ['p0']})
    client.post(f'{P}/crops/batch_exclude', json={'selection': PEOPLE})
    assert exclusions.targets == ['crop_ids', 'selection']
