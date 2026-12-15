"""A library's engine plan and writer guard follow the library's encoder.

A library that never chose takes ``OP_CORE_ENCODER`` (these libraries; the per-library choice is
``tests/library/test_per_library_encoder.py``); a workspace is PE whatever it says. The specs and
the guard read the bound project: ingest, reprocess, a box edit, a region refresh and search by
picture all run inside a bound project.
"""

from __future__ import annotations

import dataclasses
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _embedding_registry_fake import default_space
from _switch_sets import faces_switch

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.config.settings import TritonModelConfig
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.embedding_spaces import EmbeddingSpaceError, ResolvedSpace, Target
from src.domain.processing_choice import resolve_choice
from src.services import core_encoder as ce
from src.services.curation import ingest_gpu_decode, reprocess_gpu_embed, semantic_search_image
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_recipe import curation_recipe
from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.library import encoder_choice
from src.services.library.settings import LibraryValues
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Iterator

MOBILE_SPACE = 'mobileclip2_s2_v2'
FACE_SPACE = 'arcface_w600k_r50_v1'
BOX = (0.1, 0.1, 0.6, 0.6)


@pytest.fixture(autouse=True)
def _no_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every library here never chose: it takes the install's encoder."""

    async def library_values(_project: uuid.UUID) -> LibraryValues:
        return LibraryValues()

    monkeypatch.setattr(encoder_choice, 'library_values', library_values)


@pytest.fixture
def mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')


@pytest.fixture
def library() -> Iterator[None]:
    record = dataclasses.replace(
        new_project_record('shots', base_curation_config()), kind='library', id=uuid.uuid4()
    )
    with bind_project(record):
        yield


def _mobile_space(target: Target) -> ResolvedSpace:
    return dataclasses.replace(
        default_space(target, key=MOBILE_SPACE, dim=512),
        triton_image_model=TritonModelConfig.CLIP_IMAGE_MODEL,
        input_size=256,
    )


@pytest.fixture
def mobile_spaces(embedding_registry: Any) -> None:
    for target in (Target.ITEM, Target.BOX, Target.FRAME):
        embedding_registry.add(_mobile_space(target), primary=True)


def test_a_mobileclip_librarys_specs_are_the_mobileclip_ones(
    mobileclip: None, library: None
) -> None:
    frame = ingest_gpu_decode.embed_spec(ce.install_encoder())
    crop = ingest_gpu_decode.crop_embed_spec(ce.install_encoder())
    assert (frame.model, frame.size, frame.frame_recipe) == (
        TritonModelConfig.CLIP_IMAGE_MODEL,
        256,
        'whole_frame_bilinear',
    )
    assert (crop.model, crop.size, crop.crop_recipe) == (
        TritonModelConfig.CLIP_IMAGE_MODEL,
        256,
        'center_crop_bilinear',
    )


def test_a_workspace_under_mobileclip_keeps_the_pe_specs(mobileclip: None) -> None:
    frame = ingest_gpu_decode.embed_spec(None)
    crop = ingest_gpu_decode.crop_embed_spec(None)
    assert (frame.model, frame.size) == (TritonModelConfig.PE_IMAGE_MODEL, 336)
    assert (crop.model, crop.size) == (
        TritonModelConfig.PE_CROP_MODEL,
        TritonModelConfig.PE_CROP_SIZE,
    )


def test_a_library_under_pe_plans_the_same_specs_as_before(
    monkeypatch: pytest.MonkeyPatch, library: None
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    pe = ce.install_encoder()
    assert ingest_gpu_decode.embed_spec(pe) == wire.EmbedSpec(TritonModelConfig.PE_IMAGE_MODEL, 336)
    assert ingest_gpu_decode.crop_embed_spec(pe) == wire.CropEmbedSpec(
        TritonModelConfig.PE_CROP_MODEL, TritonModelConfig.PE_CROP_SIZE, 32
    )


def test_a_mobileclip_librarys_ingest_plan_names_the_mobileclip_encoders(
    mobileclip: None, library: None
) -> None:
    from src.config import DetectionProfile
    from src.services.curation.ingest_policy import IngestPolicy

    service = fake_as(
        CurationIngestService,
        SimpleNamespace(
            profile=DetectionProfile(
                name='primary',
                detector_model='det-a',
                detector_version='1',
                assigns_class=True,
                input_size=640,
                confidence_floor=0.25,
            ),
            later_profiles=(),
            suppression={},
            policy=IngestPolicy(),
            recipe=curation_recipe(
                ce.install_encoder(),
                resolve_choice('library', preset='full', allowed=faces_switch(True)),
            ),
        ),
    )
    plan = ingest_gpu_decode.ingest_engine_plan(service, library=True)
    assert plan.embed is not None
    assert (plan.embed.model, plan.embed.size, plan.embed.frame_recipe) == (
        'mobileclip2_s2_image_encoder',
        256,
        'whole_frame_bilinear',
    )
    assert plan.crop_embed is not None
    assert (plan.crop_embed.model, plan.crop_embed.crop_recipe) == (
        'mobileclip2_s2_image_encoder',
        'center_crop_bilinear',
    )


@pytest.mark.asyncio
async def test_a_box_edit_embeds_with_the_mobileclip_crop_spec_and_passes_the_guard(
    mobileclip: None, library: None, mobile_spaces: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box edit and the region refresh each call ``require_encoder_for`` and then
    ``embed_on_gpu`` for stored boxes: both must agree with the MobileCLIP spaces."""
    sent: list[wire.EnginePlan] = []

    async def call_engine(_route: Any, _data: Any, plan: wire.EnginePlan, *_a: Any, **_k: Any):
        sent.append(plan)
        return SimpleNamespace(outputs={engine_out.CROP_EMBEDDINGS: np.ones((1, 512), np.float32)})

    monkeypatch.setattr(reprocess_gpu_embed, 'call_engine', call_engine)
    await require_encoder_for(Target.ITEM)
    await require_encoder_for(Target.BOX)
    route = fake_as(GpuEmbedRoute, SimpleNamespace(frame_engine=object()))
    found = await reprocess_gpu_embed.embed_on_gpu(
        route,
        b'jpeg',
        [BOX],
        frame=False,
    )
    assert found is not None
    (plan,) = sent
    assert plan.crop_embed is not None
    assert (plan.crop_embed.model, plan.crop_embed.size) == ('mobileclip2_s2_image_encoder', 256)


@pytest.mark.asyncio
async def test_a_call_whose_specs_lack_the_encoder_it_needs_is_refused() -> None:
    """The re-index job names one spec per space; asking for the other embeds nothing."""
    crop_only = reprocess_gpu_embed.EmbedSpecs(
        crop=wire.CropEmbedSpec('mobileclip2_s2_image_encoder', 256, 32)
    )
    with pytest.raises(ValueError, match='do not name the encoder'):
        await reprocess_gpu_embed.embed_on_gpu(
            fake_as(GpuEmbedRoute, SimpleNamespace(frame_engine=object())),
            b'jpeg',
            [],
            frame=True,
            specs=crop_only,
        )


@pytest.mark.asyncio
async def test_a_mobileclip_library_passes_the_guard_for_every_target(  # smoke: a mobileclip library passes the guard for every target
    mobileclip: None, library: None, mobile_spaces: None
) -> None:
    await require_encoder_for(Target.ITEM, Target.BOX, Target.FRAME)


@pytest.mark.asyncio
async def test_core_under_mobileclip_passes_the_guard_finish_photos_makes(  # smoke: core under mobileclip passes the guard finish photos makes
    mobileclip: None, mobile_spaces: None, embedding_registry: Any
) -> None:
    """``finish_photos`` asks ``require_encoder_for(*encoder_targets())``. On the base commit this
    refused ``core`` under ``mobileclip`` (its item space is MobileCLIP, the guard served PE)."""
    from src.clients.pe_encoder import served_encoder_for
    from src.services.curation.ingest_library import encoder_targets

    face = dataclasses.replace(
        default_space(Target.FACE, FACE_SPACE, 512),
        triton_image_model=served_encoder_for(Target.FACE).model,
        input_size=served_encoder_for(Target.FACE).size,
    )
    embedding_registry.add(face, primary=True)
    core = dataclasses.replace(
        new_project_record('core', base_curation_config()), kind='library', reserved=True
    )
    with bind_project(core):
        await require_encoder_for(*encoder_targets())


@pytest.mark.asyncio
async def test_a_pe_library_under_mobileclip_is_refused_with_the_re_embed_sentence(
    mobileclip: None, library: None
) -> None:
    with pytest.raises(EmbeddingSpaceError) as err:
        await require_encoder_for(Target.ITEM)
    assert (err.value.code, err.value.status) == ('library_encoder_switching', 503)
    assert 'POST /curation/projects/shots/library/encoder/re_embed' in err.value.detail
    assert 're-ingest' not in err.value.detail


@pytest.mark.asyncio
async def test_a_workspace_under_mobileclip_passes_the_guard_on_its_pe_spaces(  # smoke: a workspace under mobileclip passes the guard on its pe spaces
    mobileclip: None,
) -> None:
    await require_encoder_for(Target.ITEM, Target.BOX, Target.FRAME)


@pytest.mark.asyncio
@pytest.mark.parametrize('encoder', ['pe', 'mobileclip'])
async def test_the_project_record_of_a_library_on_the_other_encoder_names_the_re_embed_route(
    monkeypatch: pytest.MonkeyPatch, embedding_registry: Any, encoder: str
) -> None:
    from src.services.embedding_spaces.encoder_guard import encoder_mismatch_of

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', encoder)
    embedding_registry.kind = 'library'
    if encoder == 'pe':  # a library made under mobileclip, the install switched back to PE
        for target in (Target.ITEM, Target.BOX):
            embedding_registry.add(_mobile_space(target), primary=True)
    found = await encoder_mismatch_of('shots')  # under mobileclip the registry's PE spaces differ
    assert found is not None
    assert 'POST /curation/projects/shots/library/encoder/re_embed' in found.message


@pytest.mark.asyncio
async def test_the_project_record_of_a_mobileclip_library_under_mobileclip_has_no_mismatch(
    mobileclip: None, embedding_registry: Any, mobile_spaces: None
) -> None:
    from src.services.embedding_spaces.encoder_guard import encoder_mismatch_of

    embedding_registry.kind = 'library'
    assert await encoder_mismatch_of('shots') is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('encoder', 'kind', 'reads'), [('mobileclip', 'workspace', 1), ('pe', 'workspace', 1)]
)
async def test_the_project_record_reads_the_projects_kind_once(
    monkeypatch: pytest.MonkeyPatch, embedding_registry: Any, encoder: str, kind: str, reads: int
) -> None:
    """The kind (and for a library its own encoder) picks the encoder to compare with, so the
    project's row is read once, whatever the install's encoder is."""
    from src.services.embedding_spaces import encoder_guard

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', encoder)
    embedding_registry.kind = kind
    if (
        encoder == 'mobileclip'
    ):  # a workspace holding MobileCLIP vectors: a mismatch under any install
        for target in (Target.ITEM, Target.BOX):
            embedding_registry.add(_mobile_space(target), primary=True)
    seen: list[str] = []
    original = encoder_guard.find_row

    async def counting(slug: str) -> Any:
        seen.append(slug)
        return await original(slug)

    monkeypatch.setattr(encoder_guard, 'find_row', counting)
    await encoder_guard.encoder_mismatch_of('shots')
    assert len(seen) == reads


def test_search_by_picture_on_a_mobileclip_library_passes_its_guard(  # smoke: search by picture on a mobileclip library passes its guard
    mobileclip: None, library: None
) -> None:
    semantic_search_image.require_crop_encoder(
        [_mobile_space(Target.ITEM), _mobile_space(Target.BOX)], ce.install_encoder()
    )


def test_search_by_picture_on_a_pe_library_under_mobileclip_is_refused_with_the_re_embed_sentence(
    mobileclip: None, library: None
) -> None:
    with pytest.raises(EmbeddingSpaceError) as err:
        semantic_search_image.require_crop_encoder(
            [default_space(Target.ITEM)], ce.install_encoder()
        )
    assert err.value.status == 422
    assert 'library/encoder/re_embed' in err.value.detail


def test_search_by_picture_on_a_workspace_is_still_pe(mobileclip: None) -> None:
    semantic_search_image.require_crop_encoder([default_space(Target.ITEM)], None)
    with pytest.raises(EmbeddingSpaceError) as err:
        semantic_search_image.require_crop_encoder([_mobile_space(Target.ITEM)], None)
    assert 'new project' in err.value.detail
