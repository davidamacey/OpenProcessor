"""The per-index create bodies carry the shared knn settings and the per-index HNSW vector field."""

from __future__ import annotations

from typing import Any

import pytest

from src.clients.opensearch.indexes import FACE_DIM, CoreIndexSpec, IndexesMixin
from src.config.settings import TritonModelConfig
from src.services.core_encoder import core_index_spec


class _Indices:
    async def put_mapping(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class _Client:
    indices = _Indices()


class _Recorder(IndexesMixin):
    client = _Client()  # type: ignore[assignment]

    def __init__(self, core: CoreIndexSpec | None = None) -> None:
        self.core = core
        self.bodies: dict[str, dict[str, Any]] = {}

    async def _create_index(
        self, index_name: str, index_body: dict, force_recreate: bool = False
    ) -> bool:
        self.bodies[index_name] = index_body
        return True


@pytest.mark.asyncio
async def test_vehicle_and_face_indexes_use_their_own_hnsw_parameters() -> None:
    rec = _Recorder(core_index_spec())
    await rec.create_vehicles_index()
    await rec.create_faces_index()
    veh, face = rec.bodies.values()
    for body in (veh, face):
        assert body['settings']['index'] == {
            'number_of_shards': 1,
            'number_of_replicas': 0,
            'knn': True,
        }
    vec = veh['mappings']['properties']['embedding']
    assert vec['type'] == 'knn_vector'
    assert vec['dimension'] == core_index_spec().crop_width
    assert vec['method']['space_type'] == 'cosinesimil'
    assert vec['method']['parameters'] == {'ef_construction': 256, 'm': 12}
    assert face['mappings']['properties']['embedding']['method']['parameters'] == {
        'ef_construction': 1024,
        'm': 32,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(('key', 'width'), [('pe', 1024), ('mobileclip', 512)])
async def test_core_indexes_follow_the_encoder_and_faces_stay_512(
    monkeypatch: pytest.MonkeyPatch, key: str, width: int
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    rec = _Recorder(core_index_spec())
    for create in (
        rec.create_global_index,
        rec.create_vehicles_index,
        rec.create_people_index,
        rec.create_faces_index,
    ):
        await create()
    props = {name: body['mappings']['properties'] for name, body in rec.bodies.items()}
    assert props['visual_search_global']['global_embedding']['dimension'] == width
    assert props['visual_search_vehicles']['embedding']['dimension'] == width
    assert props['visual_search_people']['embedding']['dimension'] == width
    assert props['visual_search_faces']['embedding']['dimension'] == FACE_DIM == 512


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
async def test_core_index_bodies_carry_the_space_of_their_vectors(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    spec = core_index_spec()
    rec = _Recorder(spec)
    for create in (rec.create_global_index, rec.create_vehicles_index, rec.create_people_index):
        await create()
    metas = {name: body['mappings']['_meta']['space'] for name, body in rec.bodies.items()}
    assert metas == {
        'visual_search_global': spec.frame_stamp,
        'visual_search_vehicles': spec.crop_stamp,
        'visual_search_people': spec.crop_stamp,
    }
    assert spec.frame_stamp.endswith('@core:global_embedding')
    assert spec.crop_stamp.endswith('@core:embedding')


@pytest.mark.asyncio
async def test_a_core_index_without_the_core_encoder_is_refused() -> None:
    with pytest.raises(RuntimeError, match='core=CoreIndexSpec'):
        await _Recorder().create_global_index()
