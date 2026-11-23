"""The stored ``/persons`` routes keep their wire and answer from the core people service."""

from __future__ import annotations

import asyncio
import base64
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.config.faces import require_faces
from src.core.db_session import get_db
from src.db.repos import library_people_reads as library_reads
from src.routers.core_binding import bind_core
from src.services import core_face_thumbs, core_people
from src.services.curation import derived_files
from src.services.library.people import faces as library_faces


PID = '0192f0a0-0000-7000-8000-000000000001'


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.main import app

    async def no_session() -> None:
        return None

    app.dependency_overrides[require_faces] = lambda: None
    app.dependency_overrides[bind_core] = lambda: None
    app.dependency_overrides[get_db] = no_session
    yield TestClient(app, raise_server_exceptions=False)
    for dep in (require_faces, bind_core, get_db):
        app.dependency_overrides.pop(dep, None)


def test_the_cluster_route_takes_no_parameters_and_queues_the_library_grouping(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def start() -> str:
        return 'job-1'

    monkeypatch.setattr(core_people, 'start_grouping', start)
    resp = client.post('/persons/cluster')
    assert resp.status_code == 202
    assert resp.json() == {'job_id': 'job-1'}


def test_the_cluster_result_comes_from_the_grouping_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def result(_session: object) -> core_people.GroupingResult:
        return core_people.GroupingResult(
            'job-9', 120, False, 7, 0.45, 3, '2026-11-23T10:00:00+00:00'
        )

    monkeypatch.setattr(core_people, 'grouping_result', result)
    body = client.get('/persons/cluster').json()
    assert body == {
        'partition_id': 'job-9',
        'n_faces': 120,
        'n_persons': 7,
        'similarity_threshold': 0.45,
        'min_faces_per_person': 3,
        'created_at': '2026-11-23T10:00:00+00:00',
    }


def test_the_cluster_result_is_404_before_the_first_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def result(_session: object) -> None:
        return None

    monkeypatch.setattr(core_people, 'grouping_result', result)
    assert client.get('/persons/cluster').status_code == 404


def test_the_cluster_route_no_longer_declares_the_two_query_parameters() -> None:
    from src.main import app

    schema = app.openapi()['paths']['/persons/cluster']['post']
    assert 'parameters' not in schema


def test_a_person_delete_is_a_queued_job_with_the_counts_known_before(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, bool]] = []

    async def delete(person_id: str, *, delete_faces: bool) -> core_people.DeleteOutcome:
        seen.append((person_id, delete_faces))
        return core_people.DeleteOutcome(PID, 12, delete_faces, 'job-3')

    monkeypatch.setattr(core_people, 'delete_person', delete)
    kept = client.delete(f'/persons/{PID}')
    erased = client.delete(f'/persons/{PID}', params={'delete_faces': 'true'})
    assert seen == [(PID, False), (PID, True)]
    assert kept.status_code == erased.status_code == 202
    assert kept.json() == {
        'status': 'success',
        'person_id': PID,
        'faces_deleted': None,
        'faces_unassigned': 12,
        'job_id': 'job-3',
        'error': None,
    }
    assert erased.json()['faces_deleted'] == 12
    assert erased.json()['faces_unassigned'] is None


def test_a_merge_of_a_person_into_itself_is_400(client: TestClient) -> None:
    resp = client.post('/persons/merge', json={'source_person_id': PID, 'target_person_id': PID})
    assert resp.status_code == 400


def test_the_merge_answer_carries_the_faces_moved(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def merge(source: str, target: str) -> tuple[str, str, int]:
        return source, target, 5

    monkeypatch.setattr(core_people, 'merge_persons', merge)
    body = client.post(
        '/persons/merge', json={'source_person_id': 'a', 'target_person_id': 'b'}
    ).json()
    assert (body['faces_merged'], body['source_person_id'], body['target_person_id']) == (
        5,
        'a',
        'b',
    )


def test_the_rename_answer_carries_the_face_count(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def rename(person_id: str, name: str) -> tuple[str, str, int]:
        return person_id, name, 9

    monkeypatch.setattr(core_people, 'rename_person', rename)
    body = client.put(f'/persons/{PID}/name', json={'name': 'Ana'}).json()
    assert (body['person_name'], body['faces_updated']) == ('Ana', 9)


BOX = (0.3, 0.1, 0.5, 0.4)
IMAGE = uuid.UUID(int=5).hex


@pytest.fixture
def project_key(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(core_face_thumbs, 'current_project_key', lambda: 7)
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 7)
    return 7


def test_the_thumbnail_key_is_the_one_the_library_face_route_stores_under(
    project_key: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(derived_files, '_exists_all', lambda keys: [True] * len(keys))
    asked: list[str] = []

    def read(key: str) -> bytes:
        asked.append(key)
        return b'jpeg'

    monkeypatch.setattr(core_face_thumbs, 'derived_bytes', read)
    found = asyncio.run(core_face_thumbs.stored_thumbnails([('f1', IMAGE, BOX)]))
    photo = derived_files.DerivedPhoto(IMAGE, '/x')
    route_key = asyncio.run(
        library_faces.crop_key(
            photo,
            library_reads.FaceForCrop(1, BOX, uuid.UUID(hex=IMAGE), 100, 100),
            core_face_thumbs.FACE_THUMBNAIL_SIDE,
        )
    )
    assert asked == [route_key]
    assert found == {'f1': base64.b64encode(b'jpeg').decode()}


def test_a_face_without_a_stored_crop_has_no_thumbnail_and_no_engine_call(
    project_key: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_key: str) -> bytes:
        raise FileNotFoundError

    monkeypatch.setattr(core_face_thumbs, 'derived_bytes', missing)
    assert asyncio.run(core_face_thumbs.stored_thumbnails([('f1', IMAGE, BOX)])) == {}
    assert asyncio.run(core_face_thumbs.stored_thumbnails([])) == {}
