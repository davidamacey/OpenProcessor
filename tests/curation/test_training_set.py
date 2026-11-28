"""``GET /training_set`` and ``PUT /training_set/detectors`` through the app, on a fake record.

The repository calls are replaced by one in-memory settings row so the routes, the service rules
(the list, the labels, the id check, the shared revision) are what the tests exercise; the
statements themselves are proven on PostgreSQL in ``tests/db/test_training_set*.py``.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.db.repos.config import RevisionConflictError
from src.db.repos.training_set import DetectorCount
from src.domain.training_choice import TrainingChoice, choice_from_document
from src.services.curation import training_set as service
from src.services.curation.ingest_detector import IngestProfileUnresolvedError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

URL = '/curation/projects/default/training_set'
PUT = f'{URL}/detectors'


class FakeStore:
    """The project's settings row (training_set and one shared revision) and its detectors."""

    def __init__(self) -> None:
        self.revision = 1
        self.document: dict[str, Any] | None = None
        self.counts: list[DetectorCount] = []
        self.profile: list[tuple[str, str | None]] = []
        self.unresolved = False

    async def profiles(self) -> Any:
        if self.unresolved:
            msg = 'the config store has not loaded'
            raise IngestProfileUnresolvedError(msg)
        return SimpleNamespace(
            detectors=[
                SimpleNamespace(detector_model=name, detector_version=version, name='item')
                for name, version in self.profile
            ]
        )

    async def detectors(self, _session: Any, _project: Any, _cap: int) -> list[DetectorCount]:
        return list(self.counts)

    async def read(self, _session: Any, _project: Any) -> TrainingChoice:
        return choice_from_document(self.document, self.revision)

    async def put(
        self, _session: Any, _project: Any, *, expected_revision: int, changes: Any
    ) -> Any:
        if expected_revision != self.revision:
            raise RevisionConflictError(self.revision)
        self.revision += 1
        self.document = changes['training_set']
        return SimpleNamespace(revision=self.revision, training_set=self.document)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> FakeStore:
    from src.routers.curation import training_set as route

    fake = FakeStore()

    @contextlib.asynccontextmanager
    async def no_transaction(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(service, 'refreshed_ingest_profiles', fake.profiles)
    monkeypatch.setattr(service, 'detectors_with_counts', fake.detectors)
    monkeypatch.setattr(service, 'read_choice', fake.read)
    monkeypatch.setattr(service, 'put_settings', fake.put)
    monkeypatch.setattr(service, 'project_tx', no_transaction)
    monkeypatch.setattr(route, 'current_project_id', lambda: 'project-id')
    return fake


@pytest.fixture
def client(store: FakeStore) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    async def no_database() -> AsyncIterator[None]:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


def _count(name: str, version: str, n: int = 10, labelled: int = 4, capped: bool = False) -> Any:
    return DetectorCount(name, version, n, labelled, capped)


def test_the_list_has_every_detector_in_by_default_with_its_counts(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '', 10, 4), _count('face', '2', 7, 0, capped=True)]
    body = client.get(URL).json()
    assert body['revision'] == 1
    assert body['detectors'] == [
        {'id': 'face@2', 'name': 'face', 'version': '2', 'label': 'Face', 'in_training_set': True,
         'n_objects': 7, 'n_labelled': 0, 'counts_capped': True},
        {'id': 'yolo', 'name': 'yolo', 'version': '', 'label': 'Yolo', 'in_training_set': True,
         'n_objects': 10, 'n_labelled': 4, 'counts_capped': False},
    ]  # fmt: skip


def test_two_versions_of_one_model_are_two_rows_labelled_with_their_version(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '1'), _count('yolo', '2'), _count('face', '1')]
    labels = {d['id']: d['label'] for d in client.get(URL).json()['detectors']}
    assert labels == {'face@1': 'Face', 'yolo@1': 'Yolo 1', 'yolo@2': 'Yolo 2'}


def test_a_profile_detector_with_no_object_yet_is_listed_with_zero(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '1')]
    store.profile = [('yolo', '1'), ('plate', None)]
    rows = {d['id']: d for d in client.get(URL).json()['detectors']}
    assert set(rows) == {'yolo@1', 'plate'}
    assert (rows['plate']['n_objects'], rows['plate']['n_labelled']) == (0, 0)
    assert rows['plate']['version'] == ''
    assert rows['yolo@1']['n_objects'] == 10


def test_a_saved_choice_switches_those_detectors_off_and_the_rest_stay_in(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '1'), _count('yolo', '2'), _count('plain', '')]
    saved = client.put(
        PUT, json={'excluded_detectors': ['yolo@1', 'plain'], 'expected_revision': 1}
    )
    assert saved.status_code == 200
    assert saved.json() == {'revision': 2, 'excluded_detectors': ['plain', 'yolo@1']}
    off = {d['id'] for d in client.get(URL).json()['detectors'] if not d['in_training_set']}
    assert off == {'yolo@1', 'plain'}
    assert client.get(URL).json()['revision'] == 2


def test_a_stale_revision_is_a_409_also_after_a_save_of_another_setting(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '1')]
    store.revision = 2  # another setting was saved since this client loaded revision 1
    refused = client.put(PUT, json={'excluded_detectors': [], 'expected_revision': 1})
    assert refused.status_code == 409
    assert refused.json()['detail']['error'] == 'revision_conflict'
    assert store.document is None


def test_an_unknown_id_is_a_422_that_names_it_and_the_valid_ids(
    store: FakeStore, client: TestClient
) -> None:
    store.counts = [_count('yolo', '1')]
    refused = client.put(
        PUT, json={'excluded_detectors': ['yolo@1', 'nope@9'], 'expected_revision': 1}
    )
    detail = refused.json()['detail']
    assert refused.status_code == 422
    assert detail['error'] == 'invalid_request'
    assert 'nope@9' in detail['message']
    assert detail['valid_ids'] == ['yolo@1']
    assert store.document is None


def test_an_id_known_only_from_the_profile_is_accepted(
    store: FakeStore, client: TestClient
) -> None:
    store.profile = [('plate', '3')]
    saved = client.put(PUT, json={'excluded_detectors': ['plate@3'], 'expected_revision': 1})
    assert saved.status_code == 200
    assert saved.json()['excluded_detectors'] == ['plate@3']


@pytest.mark.parametrize('method', ['get', 'put'])
def test_an_unresolved_profile_is_a_503_never_a_partial_list(
    method: str, store: FakeStore, client: TestClient
) -> None:
    store.unresolved = True
    store.counts = [_count('yolo', '1')]
    response = (
        client.get(URL)
        if method == 'get'
        else client.put(PUT, json={'excluded_detectors': [], 'expected_revision': 1})
    )
    assert response.status_code == 503
    assert response.json()['detail']['error'] == 'config_store_unavailable'
    assert store.document is None
