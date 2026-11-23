"""The wire of the core routes on the ``core`` library: one golden answer per route.

The services are replaced by fixed answers (the database and the engine are the wave run's), so
what is pinned here is the HTTP face of each route: its path, its parameters reaching the service,
and the exact set of fields of its answer. A field added or dropped fails the test; the generated
contract (``contracts/openapi/core.json``) pins the types.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.db.repos import core_cluster_reads
from src.schemas.query import (
    AllIndexStatsResponse,
    DeleteImageResponse,
    ImageQueryResponse,
    IndexStats,
    StoredImageMetadata,
)
from src.schemas.search import (
    FaceSearchResponse,
    FaceSearchResult,
    ObjectSearchResponse,
    ObjectSearchResult,
    OCRSearchResponse,
    OCRSearchResult,
    SearchResponse,
    SearchResult,
)
from src.services import (
    core_clusters,
    core_duplicates,
    core_face_search,
    core_people,
    core_query,
    core_search,
)


_HIT = {'image_id': 'a' * 32, 'image_path': 'p.jpg', 'score': 0.9, 'metadata': {'k': 1}}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.core.db_session import get_db
    from src.main import app
    from src.routers.core_binding import bind_core

    async def no_session():
        yield 'session'

    monkeypatch.setitem(app.dependency_overrides, bind_core, lambda: None)
    monkeypatch.setitem(app.dependency_overrides, get_db, no_session)
    return TestClient(app, raise_server_exceptions=False)


def _stub(monkeypatch: pytest.MonkeyPatch, module: Any, name: str, answer: Any) -> list[tuple]:
    calls: list[tuple] = []

    async def fake(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return answer

    monkeypatch.setattr(module, name, fake)
    return calls


def _body(response: Any) -> dict[str, Any]:
    """The answer without the two fields the app's middleware adds to every JSON body."""
    return {k: v for k, v in response.json().items() if k not in {'request_id', 'total_time_ms'}}


def _image_file() -> dict[str, tuple[str, bytes, str]]:
    return {'image': ('q.jpg', b'\xff\xd8bytes', 'image/jpeg')}


def test_search_image(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = SearchResponse(
        status='success',
        query_type='image',
        results=[SearchResult(**_HIT)],
        total_results=1,
        search_time_ms=1.5,
    )
    calls = _stub(monkeypatch, core_search, 'search_by_image', answer)
    response = client.post(
        '/search/image', files=_image_file(), params={'top_k': 3, 'min_score': 0.6}
    )
    assert response.status_code == 200
    assert _body(response) == {
        'status': 'success',
        'query_type': 'image',
        'results': [_HIT],
        'total_results': 1,
        'search_time_ms': 1.5,
    }
    assert calls[0][0][1:] == (b'\xff\xd8bytes', 3, 0.6)


def test_search_text(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = SearchResponse(
        status='success', query_type='text', results=[], total_results=0, search_time_ms=0.5
    )
    calls = _stub(monkeypatch, core_search, 'search_by_text', answer)
    response = client.post('/search/text', params={'text': ' red car ', 'top_k': 2})
    assert response.status_code == 200
    assert set(_body(response)) == {
        'status',
        'query_type',
        'results',
        'total_results',
        'search_time_ms',
    }
    assert calls[0][0][1:] == ('red car', 2, 0.2)
    assert calls[0][1] == {'use_cache': True}
    assert client.post('/search/text', params={'text': '   '}).status_code == 400


def test_search_face(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = FaceSearchResult(
        **_HIT,
        face_id='f' * 32,
        box=[0.1, 0.1, 0.5, 0.5],
        confidence=0.97,
        person_id=None,
        person_name=None,
    )
    answer = FaceSearchResponse(
        status='success',
        query_face={'box': [0, 0, 1, 1], 'landmarks': [0.0] * 10, 'score': 0.99, 'quality': 0.8},
        results=[hit],
        total_results=1,
        search_time_ms=2.0,
    )
    calls = _stub(monkeypatch, core_search, 'search_by_face', answer)
    response = client.post('/search/face', files=_image_file())
    assert response.status_code == 200
    body = _body(response)
    assert set(body) == {
        'status',
        'query_type',
        'query_face',
        'results',
        'total_results',
        'search_time_ms',
    }
    assert set(body['results'][0]) == {
        'image_id',
        'image_path',
        'score',
        'metadata',
        'face_id',
        'box',
        'confidence',
        'person_id',
        'person_name',
    }
    assert calls[0][0][2:] == (0, 10, 0.7)


def test_search_object(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = ObjectSearchResult(**_HIT, box=[0.1, 0.1, 0.5, 0.5], class_id=2, category='vehicle')
    answer = ObjectSearchResponse(
        status='success',
        query_object={'box': [0, 0, 1, 1], 'class_id': 2, 'category': 'vehicle', 'score': 0.9},
        results=[hit],
        total_results=1,
        search_time_ms=2.0,
    )
    calls = _stub(monkeypatch, core_search, 'search_by_object', answer)
    response = client.post('/search/object', files=_image_file(), params={'class_filter': [2, 7]})
    assert response.status_code == 200
    body = _body(response)
    assert set(body) == {
        'status',
        'query_type',
        'query_object',
        'results',
        'total_results',
        'search_time_ms',
    }
    assert set(body['results'][0]) == {
        'image_id',
        'image_path',
        'score',
        'metadata',
        'box',
        'class_id',
        'category',
    }
    assert calls[0][0][2:] == (0, 10, 0.5, [2, 7])


def test_search_ocr(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = OCRSearchResult(
        **{**_HIT, 'score': 0.06},
        matched_text='STOP',
        text_box=[0.1, 0.1, 0.2, 0.2],
        full_text=None,
    )
    answer = OCRSearchResponse(
        status='success',
        query_type='ocr',
        query_text='stop',
        results=[hit],
        total_results=41,
        search_time_ms=3.0,
    )
    calls = _stub(monkeypatch, core_search, 'search_by_ocr', answer)
    response = client.post('/search/ocr', params={'text': 'stop', 'page': 2, 'fuzzy': 'false'})
    assert response.status_code == 200
    body = _body(response)
    assert set(body) == {
        'status',
        'query_type',
        'query_text',
        'results',
        'total_results',
        'search_time_ms',
    }
    assert set(body['results'][0]) == {
        'image_id',
        'image_path',
        'score',
        'metadata',
        'matched_text',
        'text_box',
        'full_text',
    }
    assert calls[0][0][1:] == ('stop', 10, 0.0, 2)
    assert calls[0][1] == {'fuzzy': False}


def test_query_image(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = ImageQueryResponse(
        status='success',
        image_id='client-7',
        metadata=StoredImageMetadata(image_id='client-7', width=640, height=480),
        indexed_in=['global', 'faces'],
        num_faces=1,
    )
    calls = _stub(monkeypatch, core_query, 'image_data', answer)
    response = client.get('/query/image/client-7', params={'include_embedding': 'true'})
    assert response.status_code == 200
    assert set(_body(response)) == {
        'status',
        'image_id',
        'metadata',
        'indexed_in',
        'num_detections',
        'num_faces',
        'num_vehicle_detections',
        'num_person_detections',
        'has_ocr',
        'global_embedding',
        'error',
    }
    assert set(_body(response)['metadata']) == {
        'image_id',
        'image_path',
        'width',
        'height',
        'indexed_at',
        'imohash',
        'file_size_bytes',
        'duplicate_group_id',
        'is_duplicate_primary',
        'duplicate_score',
    }, 'no cluster_id / cluster_distance: nothing fills them (M15)'
    assert calls[0][0][1:] == ('client-7',)
    assert calls[0][1] == {'include_embedding': True}


def test_query_stats(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = AllIndexStatsResponse(
        status='success',
        indexes=[
            IndexStats(
                name='visual_search_global',
                doc_count=2,
                size_bytes=2048,
                size_human='2.0 KB',
                exists=True,
            )
        ],
        total_documents=2,
        total_size_bytes=2048,
        total_size_human='2.0 KB',
    )
    _stub(monkeypatch, core_query, 'index_stats', answer)
    response = client.get('/query/stats')
    assert response.status_code == 200
    body = _body(response)
    assert set(body) == {
        'status',
        'indexes',
        'total_documents',
        'total_size_bytes',
        'total_size_human',
        'error',
    }
    assert set(body['indexes'][0]) == {'name', 'doc_count', 'size_bytes', 'size_human', 'exists'}


def test_delete_image(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = DeleteImageResponse(
        status='success', image_id='client-7', deleted_from=['global', 'faces'], total_deleted=3
    )
    calls = _stub(monkeypatch, core_query, 'delete_image', answer)
    response = client.delete('/query/image/client-7')
    assert response.status_code == 200
    assert _body(response) == {
        'status': 'success',
        'image_id': 'client-7',
        'deleted_from': ['global', 'faces'],
        'total_deleted': 3,
        'error': None,
    }
    assert calls[0][0][1:] == ('client-7',)


_PERSON = uuid.UUID(int=21).hex
_WHEN = dt.datetime(2026, 11, 23, 10, 0, tzinfo=dt.UTC)


def test_persons_list(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    row = core_people.PersonSummaryRow(_PERSON, 'Ana', 4, 'f' * 32, 'dGh1bWI=')
    calls = _stub(monkeypatch, core_people, 'list_persons', [row])
    response = client.get('/persons', params={'limit': 5})
    assert response.status_code == 200
    assert _body(response) == {
        'status': 'success',
        'total_persons': 1,
        'error': None,
        'persons': [
            {
                'person_id': _PERSON,
                'person_name': 'Ana',
                'face_count': 4,
                'reference_face_id': 'f' * 32,
                'reference_thumbnail': 'dGh1bWI=',
            }
        ],
    }
    assert calls[0][0][1:] == (5,)


def test_persons_detail(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    face = core_people.PersonFaceView(
        'f' * 32,
        'client-1',
        '/a/1.jpg',
        [0.1, 0.1, 0.5, 0.5],
        0.97,
        0.8,
        True,
        None,
        _WHEN.isoformat(),
    )
    answer = core_people.PersonDetail(_PERSON, None, 1, [face])
    calls = _stub(monkeypatch, core_people, 'person_detail', answer)
    response = client.get(f'/persons/{_PERSON}')
    assert response.status_code == 200
    body = _body(response)
    assert body == {
        'status': 'success',
        'person_id': _PERSON,
        'person_name': None,
        'face_count': 1,
        'error': None,
        'faces': [
            {
                'face_id': 'f' * 32,
                'image_id': 'client-1',
                'image_path': '/a/1.jpg',
                'box': [0.1, 0.1, 0.5, 0.5],
                'confidence': 0.97,
                'quality_score': 0.8,
                'is_reference': True,
                'thumbnail_b64': None,
                'indexed_at': _WHEN.isoformat(),
            }
        ],
    }
    assert calls[0][0][1:] == (_PERSON,)


def test_persons_rename_merge_and_delete(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch, core_people, 'rename_person', (_PERSON, 'Ana', 9))
    renamed = client.put(f'/persons/{_PERSON}/name', json={'name': 'Ana'})
    assert renamed.status_code == 200
    assert set(_body(renamed)) == {
        'status',
        'person_id',
        'person_name',
        'faces_updated',
        'error',
    }
    _stub(monkeypatch, core_people, 'merge_persons', ('a', 'b', 5))
    merged = client.post('/persons/merge', json={'source_person_id': 'a', 'target_person_id': 'b'})
    assert merged.status_code == 200
    assert set(_body(merged)) == {
        'status',
        'source_person_id',
        'target_person_id',
        'faces_merged',
        'error',
    }
    _stub(
        monkeypatch, core_people, 'delete_person', core_people.DeleteOutcome(_PERSON, 3, True, 'j')
    )
    deleted = client.delete(f'/persons/{_PERSON}', params={'delete_faces': 'true'})
    assert deleted.status_code == 202
    assert _body(deleted) == {
        'status': 'success',
        'person_id': _PERSON,
        'faces_deleted': 3,
        'faces_unassigned': None,
        'job_id': 'j',
        'error': None,
    }


def test_persons_cluster(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, core_people, 'start_grouping', 'job-1')
    started = client.post('/persons/cluster')
    assert (started.status_code, _body(started)) == (202, {'job_id': 'job-1'})
    result = core_people.GroupingResult('job-9', 120, False, 7, 0.45, 3, _WHEN.isoformat())
    _stub(monkeypatch, core_people, 'grouping_result', result)
    status = client.get('/persons/cluster')
    assert status.status_code == 200
    assert set(_body(status)) == {
        'partition_id',
        'n_faces',
        'n_persons',
        'similarity_threshold',
        'min_faces_per_person',
        'created_at',
    }


def _run() -> core_cluster_reads.ServingRun:
    return core_cluster_reads.ServingRun(uuid.UUID(int=1), 3, _WHEN, _WHEN, False)


def test_clusters_stats_balance_and_members(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats = core_clusters.ClusterStats(_run(), [(4, 30), (1, 10)], 40, 10)
    _stub(monkeypatch, core_clusters, 'cluster_stats', stats)
    response = client.get('/clusters/stats/vehicles')
    assert response.status_code == 200
    body = _body(response)
    assert set(body) == {
        'status',
        'index_name',
        'faiss',
        'opensearch_clusters',
        'total_clusters_in_opensearch',
        'error',
    }
    assert set(body['faiss']) == {
        'is_trained',
        'n_clusters',
        'n_vectors',
        'avg_cluster_size',
        'min_cluster_size',
        'max_cluster_size',
        'empty_clusters',
        'trained_at',
    }
    assert body['opensearch_clusters'] == [
        {'cluster_id': 4, 'count': 30},
        {'cluster_id': 1, 'count': 10},
    ]
    balance = client.get('/clusters/balance/vehicles')
    assert balance.status_code == 200
    assert set(_body(balance)) == {
        'status',
        'index_name',
        'is_balanced',
        'imbalance_ratio',
        'empty_ratio',
        'vectors_since_training',
        'needs_rebalance',
        'reason',
        'error',
    }
    member = core_clusters.MemberView('client-1', '/a/1.jpg', 0.12, 0.9, 2)
    calls = _stub(monkeypatch, core_clusters, 'cluster_members', [member])
    members = client.get('/clusters/vehicles/4', params={'page': 1, 'size': 20})
    assert members.status_code == 200
    assert _body(members) == {
        'status': 'success',
        'index_name': 'vehicles',
        'cluster_id': 4,
        'page': 1,
        'size': 20,
        'count': 1,
        'members': [
            {
                'image_id': 'client-1',
                'image_path': '/a/1.jpg',
                'cluster_distance': 0.12,
                'score': 0.9,
                'class_id': 2,
            }
        ],
        'error': None,
    }
    assert calls[0][0][1:] == ('vehicles', 4, 1, 20)


def test_query_duplicates(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    group = uuid.UUID(int=77)
    _stub(monkeypatch, core_duplicates, 'stats', core_duplicates.DuplicateStats(100, 9, 3))
    calls = _stub(
        monkeypatch,
        core_duplicates,
        'groups',
        [core_duplicates.GroupView(str(group), 'client-1', '/a/1.jpg', 4)],
    )
    listed = client.get('/query/duplicates', params={'page': 0, 'size': 10, 'min_size': 3})
    assert listed.status_code == 200
    assert _body(listed) == {
        'status': 'success',
        'total_groups': 3,
        'total_duplicates': 9,
        'page': 0,
        'size': 10,
        'error': None,
        'groups': [
            {
                'group_id': str(group),
                'primary_image_id': 'client-1',
                'primary_image_path': '/a/1.jpg',
                'member_count': 4,
            }
        ],
    }
    assert calls[0][0][1:] == (0, 10, 3)
    stats = client.get('/query/duplicates/stats')
    assert stats.status_code == 200
    assert _body(stats) == {
        'status': 'success',
        'total_images': 100,
        'grouped_images': 9,
        'ungrouped_images': 91,
        'duplicate_groups': 3,
        'average_group_size': 3.0,
        'error': None,
    }
    member = core_duplicates.MemberView(
        'client-1', '/a/1.jpg', True, 1.0, 640, 480, _WHEN.isoformat()
    )
    _stub(monkeypatch, core_duplicates, 'group_members', [member])
    detail = client.get(f'/query/duplicates/{group}')
    assert detail.status_code == 200
    assert _body(detail) == {
        'status': 'success',
        'group_id': str(group),
        'member_count': 1,
        'members': [
            {
                'image_id': 'client-1',
                'image_path': '/a/1.jpg',
                'is_primary': True,
                'duplicate_score': 1.0,
                'width': 640,
                'height': 480,
                'indexed_at': _WHEN.isoformat(),
            }
        ],
        'error': None,
    }


_QUERY_FACE = {'box': [0.1, 0.1, 0.5, 0.5], 'landmarks': [0.0] * 10, 'score': 0.99, 'quality': 0.8}
_FACE_MATCH = core_face_search.FaceMatch(
    'f' * 32, 'client-1', '/a/1.jpg', 0.91, _PERSON, 'Ana', [0.2, 0.2, 0.4, 0.4], 0.95
)


def test_faces_search(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = core_face_search.QueryFace(_QUERY_FACE, [_FACE_MATCH])
    calls = _stub(monkeypatch, core_face_search, 'search_by_face', answer)
    response = client.post('/faces/search', files=_image_file())
    assert response.status_code == 200
    assert _body(response) == {
        'search_time_ms': None,
        'query_face': _QUERY_FACE,
        'results': [
            {
                'face_id': 'f' * 32,
                'image_id': 'client-1',
                'image_path': '/a/1.jpg',
                'score': 0.91,
                'person_id': _PERSON,
                'person_name': 'Ana',
                'box': [0.2, 0.2, 0.4, 0.4],
                'confidence': 0.95,
            }
        ],
        'total_results': 1,
    }
    assert calls[0][1] == {'face_index': 0, 'top_k': 10, 'min_score': 0.7, 'confidence': 0.5}


def test_faces_identify(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = [core_face_search.QueryFace(_QUERY_FACE, [_FACE_MATCH])]
    calls = _stub(monkeypatch, core_face_search, 'identify_faces', answer)
    response = client.post('/faces/identify', files=_image_file())
    assert response.status_code == 200
    match = {
        'face_id': 'f' * 32,
        'image_id': 'client-1',
        'image_path': '/a/1.jpg',
        'score': 0.91,
        'person_id': _PERSON,
        'person_name': 'Ana',
    }
    assert _body(response) == {
        'num_faces': 1,
        'results': [
            {
                'query_face': _QUERY_FACE,
                'identified': True,
                'best_match': match,
                'all_matches': [match],
            }
        ],
    }
    assert calls[0][1] == {'top_k': 5, 'threshold': 0.6, 'confidence': 0.5}
