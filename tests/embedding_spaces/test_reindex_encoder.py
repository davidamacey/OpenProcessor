"""The re-index encoder: one decode per image, fail closed on a model it cannot serve."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config.projects import CORE_SLUG
from src.config.settings import TritonModelConfig
from src.db.repos import embedding_spaces as repo
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import (
    EmbeddingSpaceError,
    EncoderBuild,
    Role,
    Status,
    Target,
    VectorIndexSpec,
)
from src.services import core_encoder as ce
from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute
from src.services.embedding_spaces import reindex_encoder as mod
from src.services.embedding_spaces.encoder_guard import served_build_for
from src.services.embedding_spaces.reindex import DocRef


pytestmark = pytest.mark.asyncio


def _space(target: Target = Target.ITEM) -> repo.SpaceRow:
    return repo.SpaceRow(
        id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        space_key='k',
        model_version_id=uuid.uuid4(),
        target=target,
        dim=2,
        role=Role.CANDIDATE,
        status=Status.BUILDING,
        vector_field='vec_k',
        vector_table='vec.v1_i_pe_core_l14_336_v1',
        vector_index=VectorIndexSpec(),
        revision=1,
        built_by_job_id=None,
        ready_at=None,
        retired_at=None,
        created_at=dt.datetime.now(dt.UTC),
        created_by='t',
    )


def _photo(name: str = 'img1') -> PhotoFile:
    return PhotoFile(f'source/{name}.jpg', ContentRef(10, 'b' * 32, 'a' * 64))


def _doc(
    key: int, box: tuple[float, ...] | None = (0.0, 0.0, 0.5, 0.5), photo: str = 'img1'
) -> DocRef:
    return DocRef(key, box, 0, _photo(photo))


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'decodes': [],
        'slug': 'default',
        'build': served_build_for(Target.ITEM, core=False),
    }

    @asynccontextmanager
    async def fake_session():
        yield object()

    async def fake_version(_s: Any, _id: Any) -> Any:
        build = state['build']
        return SimpleNamespace(
            triton_image_model=build.model, input_spec={'image': {'size': [build.size, build.size]}}
        )

    async def fake_vectors(_gpu, photo, crops, regions, *, frame):
        state['decodes'].append(photo.key)
        return SimpleNamespace(
            frame=np.array([1.0, 0.0]) if frame else None,
            crops=[np.array([float(i), 1.0]) for i, _ in enumerate(crops)],
            regions=[np.array([float(i), 2.0]) for i, _ in enumerate(regions)],
        )

    async def fake_project(_s: Any, _id: Any) -> Any:
        return SimpleNamespace(slug=state['slug'])

    class _Factory:
        def __call__(self) -> Any:
            return fake_session()

    monkeypatch.setattr(mod, 'async_session_factory', _Factory)
    monkeypatch.setattr(mod, 'project_tx', lambda _s, _p: fake_session())
    monkeypatch.setattr(mod.repo, 'get_model_version_by_id', fake_version)
    monkeypatch.setattr(mod.projects_repo, 'get_by_id', fake_project)
    monkeypatch.setattr(mod, '_target_vectors', fake_vectors)
    return state


async def test_two_items_of_one_image_decode_once(wired: dict[str, Any]) -> None:
    enc = mod.ReindexEncoder(GpuEmbedRoute(None))
    got = await enc.encode(_space(), [_doc(1), _doc(2, (0.5, 0.5, 1.0, 1.0))])
    assert wired['decodes'] == ['source/img1.jpg']
    assert set(got) == {1, 2}
    assert got[2] == [1.0, 1.0]


async def test_two_photos_decode_separately(wired: dict[str, Any]) -> None:
    enc = mod.ReindexEncoder(GpuEmbedRoute(None))
    got = await enc.encode(_space(), [_doc(1), _doc(2, photo='img2')])
    assert sorted(wired['decodes']) == ['source/img1.jpg', 'source/img2.jpg']
    assert set(got) == {1, 2}


async def test_box_documents_use_the_region_slots(wired: dict[str, Any]) -> None:
    enc = mod.ReindexEncoder(GpuEmbedRoute(None))
    got = await enc.encode(_space(Target.BOX), [_doc(7)])
    assert got == {7: [0.0, 2.0]}


async def test_frame_document_is_its_own_image(wired: dict[str, Any]) -> None:
    wired['build'] = served_build_for(Target.FRAME, core=False)
    got = await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(
        _space(Target.FRAME), [_doc(1, None)]
    )
    assert got == {1: [1.0, 0.0]}


@pytest.mark.parametrize(
    ('target', 'wrong'),
    [(Target.ITEM, Target.FRAME), (Target.BOX, Target.FRAME), (Target.FRAME, Target.ITEM)],
)
async def test_each_target_is_built_by_its_own_encoder_only(
    wired: dict[str, Any], target: Target, wrong: Target
) -> None:
    """Frame vectors come from the frame encoder, item and box vectors from the crop encoder: a
    space of one is refused the other's model (a vector of the wrong space is never written)."""
    assert served_build_for(target, core=False) != served_build_for(wrong, core=False)
    wired['build'] = served_build_for(wrong, core=False)
    with pytest.raises(EmbeddingSpaceError) as exc:
        await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(_space(target), [_doc(1)])
    assert exc.value.code == 'embedding_model_unavailable'


async def test_another_model_is_refused(wired: dict[str, Any]) -> None:
    wired['build'] = EncoderBuild('some_other_encoder', 224)
    with pytest.raises(EmbeddingSpaceError) as exc:
        await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(_space(), [_doc(1)])
    assert exc.value.code == 'embedding_model_unavailable'


@pytest.mark.parametrize('target', [Target.ITEM, Target.BOX])
async def test_the_same_model_built_at_another_size_is_refused(
    wired: dict[str, Any], target: Target
) -> None:
    """Vectors of one set of weights at two input sizes cannot be compared: the space was built
    at the size the deployment serves, the version row says another."""
    served = served_build_for(target, core=False)
    wired['build'] = EncoderBuild(served.model, 336 if served.size != 336 else 224)
    with pytest.raises(EmbeddingSpaceError) as exc:
        await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(_space(target), [_doc(1)])
    assert exc.value.code == 'embedding_model_unavailable'
    assert str(served.size) in exc.value.detail


async def test_a_document_without_a_photo_is_absent(wired: dict[str, Any]) -> None:
    got = await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(
        _space(), [DocRef(1, (0.0, 0.0, 1.0, 1.0), 0, None)]
    )
    assert got == {}


@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
@pytest.mark.parametrize('target', [Target.FRAME, Target.ITEM, Target.BOX])
async def test_the_core_project_is_built_by_the_core_encoder(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch, key: str, target: Target
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    enc = ce.core_encoder()
    use = enc.frame if target is Target.FRAME else enc.crop
    wired['slug'] = CORE_SLUG
    wired['build'] = EncoderBuild(use.model, use.size)
    got = await mod.ReindexEncoder(GpuEmbedRoute(None)).encode(
        _space(target), [_doc(1, None if target is Target.FRAME else (0.0, 0.0, 0.5, 0.5))]
    )
    assert set(got) == {1}
