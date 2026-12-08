"""The stored ``/persons`` routes keep their wire and answer from the core people service."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import datetime as dt
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.config.faces import require_faces
from src.core.db_session import get_db
from src.core.exceptions import RequestRejectedError
from src.db.repos import core_people_reads, core_reads, library_people_reads as library_reads
from src.routers.core_binding import bind_core
from src.services import core_face_thumbs, core_people
from src.services.curation import derived_files
from src.services.library.exclusion_filters import ViewFilter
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
    # the only parameter left is the header of an idempotent write
    assert [(p['in'], p['name']) for p in schema.get('parameters', [])] == [
        ('header', 'Idempotency-Key')
    ]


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


def _stub_delete(monkeypatch: pytest.MonkeyPatch, rules: tuple[Any, ...]) -> list[str]:
    """``delete_person`` around the person 5 under ``rules`` (the library's enabled rules); the
    jobs it started."""
    from src.db.queries.library_filter.objects import LibraryScope

    started: list[str] = []
    person = SimpleNamespace(entity_key=5, person_id=uuid.UUID(PID))

    async def live(_p: object, _ids: list[str]) -> list[Any]:
        return [person]

    async def count(_p: object, _k: int) -> int:
        return 3

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    @contextlib.asynccontextmanager
    async def tx(_s: object, _p: object) -> Any:
        yield

    async def scope(_s: object, project: uuid.UUID, **_k: Any) -> LibraryScope:
        return LibraryScope(project_id=project, location_policy='store', exclusion_rules=rules)

    async def start(_s: object, kind: str, *_a: Any, **_k: Any) -> Any:
        started.append(kind)
        return SimpleNamespace(job=SimpleNamespace(id='job-1'))

    monkeypatch.setattr(core_people, 'current_project_id', lambda: uuid.UUID(int=99))
    monkeypatch.setattr(core_people.edits, 'live_people', live)
    monkeypatch.setattr(core_people, '_face_count', count)
    monkeypatch.setattr(core_people, 'async_session_factory', lambda: session)
    monkeypatch.setattr(core_people, 'project_tx', tx)
    monkeypatch.setattr(core_people, 'library_scope', scope)
    monkeypatch.setattr(core_people, 'start_job', start)
    return started


@pytest.mark.parametrize('delete_faces', [False, True])
def test_a_person_a_rule_names_is_not_deleted(
    monkeypatch: pytest.MonkeyPatch, delete_faces: bool
) -> None:
    """With its faces kept the rule would cover nothing; with them erased the rule would name no
    person and still list itself: forget is the one act that removes a person and its rules."""
    from src.domain.library_visibility import ActiveRule

    rule = ActiveRule(1, 'person', 'block', {'entity_key': 4}, person_key=5)
    started = _stub_delete(monkeypatch, (rule,))
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(core_people.delete_person(PID, delete_faces=delete_faces))
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'person_has_exclusion_rules'
    assert started == []
    other = ActiveRule(2, 'person', 'hide', {'entity_key': 6}, person_key=6)
    _stub_delete(monkeypatch, (other,))
    assert asyncio.run(core_people.delete_person(PID, delete_faces=delete_faces)).job_id == 'job-1'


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
            library_faces.FACE_THUMBNAIL_SIDE,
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


HIDE_VIEW = ViewFilter(where=('s.hidden = false',), params={'xv_1': 1})


def _stub_detail(monkeypatch: pytest.MonkeyPatch, view: ViewFilter) -> list[Any]:
    """The reads of ``person_detail`` stubbed around the person 5 with two faces, on photos 10 and
    11 (only 10 is stored); the view arguments each count and page read got, in order."""
    person = SimpleNamespace(
        entity_key=5, person_id=uuid.UUID(int=5), name='Ana', cover_face_id=None
    )
    kept = core_people_reads.PersonFaceRow(uuid.UUID(int=1), BOX, 0.9, 0.7, 10)
    lost = core_people_reads.PersonFaceRow(uuid.UUID(int=2), BOX, 0.9, None, 11)
    photo = core_reads.PhotoRow(
        10, uuid.UUID(int=10), 'mine-10', {'image_path': '/a/10.jpg'}, 64, 48, 5,
        dt.datetime(2026, 1, 1, tzinfo=dt.UTC), b'', 'k',
    )  # fmt: skip
    seen: list[Any] = []

    @contextlib.asynccontextmanager
    async def tx(_s: object, _p: object) -> Any:
        yield

    async def require(_s: object, _p: object, _id: str) -> Any:
        return person

    async def counts(_s: object, _p: object, _k: list[int], *view: Any) -> dict[int, int]:
        seen.append(('counts', *view))
        return {5: 2}

    async def faces(*args: Any) -> list[Any]:
        seen.append(('faces', *args[4:]))
        return [kept, lost]

    async def photos(_s: object, _p: object, _k: list[int]) -> dict[int, Any]:
        return {10: photo}

    async def thumbs(_f: list[Any]) -> dict[str, str]:
        return {uuid.UUID(int=1).hex: 'dGh1bWI='}

    async def the_view(_s: object, _p: object) -> ViewFilter:
        return view

    monkeypatch.setattr(core_people, 'project_tx', tx)
    monkeypatch.setattr(core_people, 'current_project_id', lambda: uuid.UUID(int=99))
    monkeypatch.setattr(core_people, 'people_filter', the_view)
    monkeypatch.setattr(core_people.listing, 'require_person', require)
    monkeypatch.setattr(core_people.listing, 'person_wire', lambda p: str(p))
    monkeypatch.setattr(core_people.reads, 'face_counts_of_persons', counts)
    monkeypatch.setattr(core_people.reads, 'faces_of_person_page', faces)
    monkeypatch.setattr(core_people.photo_reads, 'photos_by_keys', photos)
    monkeypatch.setattr(core_people, 'stored_thumbnails', thumbs)
    return seen


def test_a_person_detail_names_each_face_by_the_client_id_with_its_stored_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_detail(monkeypatch, ViewFilter())
    detail = asyncio.run(core_people.person_detail(None, 'p'))  # type: ignore[arg-type]
    assert (detail.name, detail.face_count) == ('Ana', 2)
    [face] = detail.faces
    assert (face.image_id, face.image_path) == ('mine-10', '/a/10.jpg')
    assert (face.thumbnail_b64, face.quality) == ('dGh1bWI=', 0.7)


def test_a_person_detail_counts_and_lists_the_faces_through_the_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _stub_detail(monkeypatch, HIDE_VIEW)
    asyncio.run(core_people.person_detail(None, 'p'))  # type: ignore[arg-type]
    assert sorted(seen) == [
        ('counts', HIDE_VIEW.where, HIDE_VIEW.params),
        ('faces', HIDE_VIEW.where, HIDE_VIEW.params),
    ]


def test_a_person_a_hide_rule_names_is_404_as_in_the_people_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = ViewFilter(where=HIDE_VIEW.where, params={}, hidden_persons=frozenset({5}))
    seen = _stub_detail(monkeypatch, hidden)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(core_people.person_detail(None, 'p'))  # type: ignore[arg-type]
    assert raised.value.status_code == 404
    assert seen == []


def test_the_cluster_result_counts_no_person_a_hide_rule_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit L4: ``n_persons`` is the people list's count; the run's own stored statistics carry no
    id and stay as the run wrote them."""
    asked: list[Any] = []
    hidden = ViewFilter(hidden_persons=frozenset({9, 5}))

    @contextlib.asynccontextmanager
    async def tx(_s: object, _p: object) -> Any:
        yield

    async def status(_s: object, _p: object) -> Any:
        return SimpleNamespace(faces_total=40, faces_total_capped=False)

    async def last(*_a: Any) -> tuple[str, dt.datetime]:
        return 'job-9', dt.datetime(2026, 11, 23, 10, tzinfo=dt.UTC)

    async def persons(_s: object, _p: object, skipped: list[int]) -> int:
        asked.append(skipped)
        return 6

    async def the_view(_s: object, _p: object) -> ViewFilter:
        return hidden

    monkeypatch.setattr(core_people, 'project_tx', tx)
    monkeypatch.setattr(core_people, 'current_project_id', lambda: uuid.UUID(int=99))
    monkeypatch.setattr(core_people, 'view_filter', the_view)
    monkeypatch.setattr(core_people.grouping, 'status', status)
    monkeypatch.setattr(core_people.reads, 'last_grouping_job', last)
    monkeypatch.setattr(core_people.reads, 'persons_with_photos', persons)
    result = asyncio.run(core_people.grouping_result(None))  # type: ignore[arg-type]
    assert result is not None
    assert (result.n_persons, asked) == (6, [[5, 9]])


def test_the_person_list_takes_its_covers_and_counts_through_the_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    covered = uuid.UUID(int=8)
    row = {
        'entity_key': 5, 'entity_id': uuid.UUID(int=5), 'name': 'Ana', 'hidden': False,
        'member_count': 3, 'revision': 1, 'state': 'active', 'cover_face_id': covered, 'cover_sha256': None, 'cover_imohash': bytes(16),
        'pinned': False,
    }  # fmt: skip
    seen = _stub_detail(monkeypatch, HIDE_VIEW)

    async def page(*_a: Any, **_k: Any) -> list[Any]:
        return [row]

    async def viewed(_s: object, _p: object, view: ViewFilter, rows: list[Any]) -> list[Any]:
        assert view is HIDE_VIEW
        return [dataclasses.replace(r, cover_face_id=None) for r in rows]

    async def covers(_s: object, _p: object, ids: list[uuid.UUID]) -> dict[Any, Any]:
        assert ids == []
        return {}

    monkeypatch.setattr(core_people.library_reads, 'people_page', page)
    monkeypatch.setattr(core_people.listing, 'viewed_rows', viewed)
    monkeypatch.setattr(core_people.reads, 'faces_by_ids', covers)
    [person] = asyncio.run(core_people.list_persons(None, 10))  # type: ignore[arg-type]
    assert (person.reference_face_id, person.reference_thumbnail) == (None, None)
    assert seen == [('counts', HIDE_VIEW.where, HIDE_VIEW.params)]
