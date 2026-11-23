"""``/faces/search`` and ``/faces/identify`` keep their wire and answer from the core face space."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi.testclient import TestClient

from src.config.faces import require_faces
from src.core.db_session import get_db
from src.core.exceptions import RequestRejectedError
from src.routers.core_binding import bind_core
from src.services import core_face_search, engine_inference


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

FACE = {'box': [0.1, 0.1, 0.4, 0.5], 'landmarks': [0.2] * 10, 'score': 0.97, 'quality': 0.8}
MATCH = core_face_search.FaceMatch(
    face_id='f' * 32,
    image_id='mine-1',
    image_path='/p/a.jpg',
    score=0.83,
    person_id='0192f0a0-0000-7000-8000-000000000001',
    person_name='Ana',
    box=[0.2, 0.2, 0.4, 0.4],
    confidence=0.9,
)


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


def _upload() -> dict[str, Any]:
    return {'files': {'image': ('q.jpg', b'bytes', 'image/jpeg')}}


def test_search_keeps_its_wire_and_passes_the_query_parameters(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def search(_session: object, _image: bytes, **kw: Any) -> core_face_search.QueryFace:
        seen.update(kw)
        return core_face_search.QueryFace(FACE, [MATCH])

    monkeypatch.setattr(core_face_search, 'search_by_face', search)
    body = client.post('/faces/search', params={'face_index': 1, 'top_k': 3}, **_upload()).json()
    assert seen == {'face_index': 1, 'top_k': 3, 'min_score': 0.7, 'confidence': 0.5}
    assert body['query_face']['box'] == FACE['box']
    assert body['total_results'] == 1
    assert body['results'][0] == {
        'face_id': 'f' * 32,
        'image_id': 'mine-1',
        'image_path': '/p/a.jpg',
        'score': 0.83,
        'person_id': '0192f0a0-0000-7000-8000-000000000001',
        'person_name': 'Ana',
        'box': [0.2, 0.2, 0.4, 0.4],
        'confidence': 0.9,
    }


def test_identify_names_the_best_match_and_all_matches(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def identify(_session: object, _image: bytes, **_kw: Any) -> list[Any]:
        return [
            core_face_search.QueryFace(FACE, [MATCH]),
            core_face_search.QueryFace(FACE, []),
        ]

    monkeypatch.setattr(core_face_search, 'identify_faces', identify)
    body = client.post('/faces/identify', **_upload()).json()
    assert body['num_faces'] == 2
    first, second = body['results']
    assert first['identified'] is True
    assert first['best_match']['person_name'] == 'Ana'
    assert 'box' not in first['best_match']
    assert (second['identified'], second['best_match'], second['all_matches']) == (False, None, [])


def test_a_photo_with_no_face_is_a_400_from_the_engine_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none(_image: bytes, _confidence: float) -> dict[str, Any]:
        return {'num_faces': 0, 'faces': [], 'embeddings': []}

    monkeypatch.setattr(engine_inference, 'detect_faces', none)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(
            core_face_search.search_by_face(
                cast('AsyncSession', None),
                b'x',
                face_index=0,
                top_k=5,
                min_score=0.7,
                confidence=0.5,
            )
        )
    assert raised.value.status_code == 400
