"""The default ``min_score`` of every ``/search/*`` and ``/faces/*`` route is on the cosine scale.

A hit's score is the pure cosine of the two vectors (``src/services/core_search.py``). The k-NN
index these routes read before answered ``(1 + cosine) / 2``, so a default written for that scale
(0.2 for a text query, 0.5 for a picture, 0.7 for a face) cut almost every real hit once the score
became the cosine: a PE text query scores 0.1 to 0.3, a different photo of the same scene is far
below 0.5. Each test sends the request with no ``min_score`` and checks what the default keeps.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config.faces import require_faces
from src.core.db_session import get_db
from src.db.repos import core_reads
from src.routers.core_binding import bind_core
from src.services import core_face_search, core_search, engine_inference
from src.services.inference import InferenceService
from src.services.library.exclusion_filters import ViewFilter


FACE = {'box': [0.1, 0.1, 0.4, 0.5], 'landmarks': [0.2] * 10, 'score': 0.97, 'quality': 0.8}
#: Raw cosines of real PE text-to-image hits (a "photo of a dog" query scored 0.208 and 0.203 on
#: the live stack) and weaker ones, all below the old defaults of the transformed scale.
WEAK_COSINES = [0.25, 0.15, 0.05]


def _photo(key: int) -> core_reads.PhotoRow:
    return core_reads.PhotoRow(
        key,
        uuid.UUID(int=key),
        f'mine-{key}',
        None,
        640,
        480,
        5,
        dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        b'',
        'k',
    )


def _upload() -> dict[str, Any]:
    return {'files': {'image': ('q.jpg', b'\xff\xd8bytes', 'image/jpeg')}}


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


def _stub_space_reads(monkeypatch: pytest.MonkeyPatch, scores: list[float]) -> None:
    """Every vector search of the two services answers ``scores`` (item keys 1, 2, ...), and the
    rows behind the keys exist and are visible."""
    keys = list(range(1, len(scores) + 1))

    @contextlib.asynccontextmanager
    async def tx(_session: object, _project: object) -> Any:
        yield

    async def space(_target: object) -> object:
        return object()

    async def found(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(
            hits=[SimpleNamespace(item_key=k, score=s) for k, s in zip(keys, scores, strict=True)]
        )

    async def faces(_s: object, _p: object, wanted: list[int]) -> dict[int, Any]:
        return {
            k: core_reads.FaceRow(
                k, uuid.UUID(int=k), 100 + k, [0.1, 0.1, 0.5, 0.5], 0.9, None, None
            )
            for k in wanted
        }

    async def items(_s: object, _p: object, wanted: list[int]) -> dict[int, Any]:
        return {k: core_reads.ItemRow(k, 100 + k, [0.1, 0.1, 0.5, 0.5], 'car') for k in wanted}

    async def photos(_s: object, _p: object, wanted: list[int]) -> dict[int, Any]:
        return {k: _photo(k) for k in wanted}

    async def object_filter(*_a: Any, **_k: Any) -> object:
        return object()

    for module in (core_search, core_face_search):
        monkeypatch.setattr(module, 'project_tx', tx)
        monkeypatch.setattr(module, 'current_project_id', lambda: uuid.UUID(int=99))
        monkeypatch.setattr(module, 'embedding_space', space)
        monkeypatch.setattr(module, 'search_space', found)
    monkeypatch.setattr(core_search, 'object_filter', object_filter)

    # no hide-level exclusion rule in these libraries: the searches read an empty view
    async def no_view(*_a: Any, **_k: Any) -> ViewFilter:
        return ViewFilter()

    for module in (core_search, core_face_search):
        monkeypatch.setattr(module, 'view_filter', no_view)
    monkeypatch.setattr(core_reads, 'faces_by_keys', faces)
    monkeypatch.setattr(core_reads, 'items_by_keys', items)
    monkeypatch.setattr(core_reads, 'photos_by_keys', photos)


def _stub_frame_matches(monkeypatch: pytest.MonkeyPatch, scores: list[float]) -> None:
    async def matches(*_a: Any, **_k: Any) -> list[tuple[core_reads.PhotoRow, float]]:
        return [(_photo(k), s) for k, s in enumerate(scores, start=1)]

    async def encode_image(_bytes: bytes) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(core_search, '_frame_matches', matches)
    monkeypatch.setattr(engine_inference, 'encode_image', encode_image)
    monkeypatch.setattr(
        InferenceService, 'encode_text', lambda _self, _t, _c: np.zeros(4, dtype=np.float32)
    )


def _stub_faces_in_query(monkeypatch: pytest.MonkeyPatch) -> None:
    async def detect(_bytes: bytes, _confidence: float) -> dict[str, Any]:
        return {
            'num_faces': 1,
            'faces': [FACE],
            'embeddings': [np.zeros(4, dtype=np.float32)],
        }

    monkeypatch.setattr(engine_inference, 'detect_faces', detect)


def test_text_search_keeps_every_hit_the_default_when_cosines_are_low(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_frame_matches(monkeypatch, WEAK_COSINES)
    body = client.post('/search/text', params={'text': 'a photo of a dog'}).json()
    assert [r['score'] for r in body['results']] == WEAK_COSINES


def test_image_search_keeps_every_hit_the_default_when_cosines_are_low(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_frame_matches(monkeypatch, WEAK_COSINES)
    body = client.post('/search/image', **_upload()).json()
    assert [r['score'] for r in body['results']] == WEAK_COSINES


def test_object_search_keeps_every_hit_the_default_when_cosines_are_low(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_space_reads(monkeypatch, WEAK_COSINES)

    async def detect(_bytes: bytes) -> dict[str, Any]:
        return {
            'num_dets': 1,
            'classes': [2],
            'scores': [0.9],
            'normalized_boxes': [np.array([0.1, 0.1, 0.5, 0.5])],
            'box_embeddings': [np.zeros(4, dtype=np.float32)],
        }

    monkeypatch.setattr(core_search, '_detect_objects', detect)
    body = client.post('/search/object', **_upload()).json()
    assert [r['score'] for r in body['results']] == WEAK_COSINES


# The face default is the library's own automatic-assignment cosine (0.45, precision 0.995 on held
# out identities, docs/research/face_identity_eval.md): a same-person pair of ArcFace scores 0.45 to
# 0.9, an unrelated pair stays under 0.3, so the old 0.7 was a cosine of 0.4 on the transformed scale.
FACE_COSINES = [0.62, 0.46, 0.3, 0.1]


@pytest.mark.parametrize('path', ['/search/face', '/faces/search'])
def test_face_search_default_keeps_a_same_person_cosine_and_drops_a_stranger(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    _stub_space_reads(monkeypatch, FACE_COSINES)
    _stub_faces_in_query(monkeypatch)
    body = client.post(path, **_upload()).json()
    assert [r['score'] for r in body['results']] == [0.62, 0.46]


def test_face_identify_default_keeps_a_same_person_cosine_and_drops_a_stranger(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_space_reads(monkeypatch, FACE_COSINES)
    _stub_faces_in_query(monkeypatch)
    body = client.post('/faces/identify', **_upload()).json()
    assert [m['score'] for m in body['results'][0]['all_matches']] == [0.62, 0.46]
