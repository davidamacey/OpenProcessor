"""One check: the encoder that makes a vector must be the model its space is registered for.

A project created before the crop encoder has item and box spaces of the old encoder
(`pe_core_l14_336`); vectors of `pe_crop_encoder` written into them would sit beside vectors they
cannot be compared with. Every writer asks :func:`require_encoder_for` before it writes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _embedding_registry_fake import new_space

from src.clients.pe_encoder import PE_CROP_MODEL, PE_CROP_SIZE, PE_IMAGE_MODEL, served_encoder_for
from src.config.projects import CORE_SLUG
from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import (
    EmbeddingSpaceError,
    EncoderBuild,
    ResolvedSpace,
    Target,
    image_input_size,
    require_encoder,
)
from src.services import core_encoder as ce
from src.services.embedding_spaces import encoder_guard
from src.services.embedding_spaces.catalog import load_catalog
from src.services.embedding_spaces.encoder_guard import require_encoder_for, served_build_for


CROP = EncoderBuild(PE_CROP_MODEL, PE_CROP_SIZE)


def test_a_space_of_the_serving_encoder_passes() -> (
    None
):  # smoke: a space of the serving encoder passes
    require_encoder(
        project='p',
        space_key='k',
        target=Target.ITEM,
        space_build=CROP,
        served_build=CROP,
    )


def test_the_refusal_names_project_space_and_both_models_and_the_remedy() -> None:
    with pytest.raises(EmbeddingSpaceError) as err:
        require_encoder(
            project='old-cars',
            space_key='pe_core_l14_336_v1',
            target=Target.BOX,
            space_build=EncoderBuild(PE_IMAGE_MODEL, 336),
            served_build=CROP,
        )
    assert err.value.code == 'embedding_model_unavailable'
    text = err.value.detail
    for part in ('old-cars', 'pe_core_l14_336_v1', PE_IMAGE_MODEL, PE_CROP_MODEL, 're-ingest'):
        assert part in text, part
    assert 'new project' in text


def test_a_space_with_no_registered_model_is_refused() -> None:
    with pytest.raises(EmbeddingSpaceError):
        require_encoder(
            project='p',
            space_key='k',
            target=Target.ITEM,
            space_build=None,
            served_build=CROP,
        )


@pytest.mark.asyncio
async def test_the_default_spaces_of_a_new_project_pass_for_every_target() -> (
    None
):  # smoke: the default spaces of a new project pass for every target
    await require_encoder_for(Target.ITEM, Target.BOX, Target.FRAME)


@pytest.mark.asyncio
@pytest.mark.parametrize('target', [Target.ITEM, Target.BOX])
async def test_a_primary_space_of_another_model_is_refused(
    embedding_registry, target: Target
) -> None:
    embedding_registry.add(new_space(target, 'older_encoder'), primary=True)
    with pytest.raises(EmbeddingSpaceError) as err:
        await require_encoder_for(target)
    assert 'older_encoder_image' in err.value.detail
    assert 'default' in err.value.detail  # the bound project's name


@pytest.mark.asyncio
async def test_only_the_asked_targets_are_checked(embedding_registry) -> None:
    embedding_registry.add(new_space(Target.BOX, 'older_encoder'), primary=True)
    await require_encoder_for(Target.ITEM)
    with pytest.raises(EmbeddingSpaceError):
        await require_encoder_for(Target.ITEM, Target.BOX)


def _core_space(target: Target) -> ResolvedSpace:
    """The space ``db-migrate`` registers for core's ``target`` from ``install_encoder()``."""
    enc = ce.install_encoder()
    key = enc.frame.space if target is Target.FRAME else enc.crop.space
    row = next(r for r in load_catalog() if f'{r.model_key}_v{r.version}' == key)
    return ResolvedSpace(
        space_key=key,
        target=target,
        vector_field='v',
        dim=row.native_dim,
        model_key=row.model_key,
        model_version=row.version,
        triton_image_model=row.triton_image_model,
        triton_text_model=row.triton_text_model,
        vector_table='t',
        input_size=image_input_size(row.input_spec),
    )


def _bind(
    monkeypatch: pytest.MonkeyPatch, slug: str, space: ResolvedSpace | None, *, library: bool = True
) -> None:
    async def embedding_space(_target: Target) -> ResolvedSpace:
        assert space is not None
        return space

    monkeypatch.setattr(encoder_guard, 'embedding_space', embedding_space)
    monkeypatch.setattr(
        encoder_guard, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug=slug))
    )

    async def project_encoder() -> ce.CoreEncoder | None:
        return ce.install_encoder() if library else None

    monkeypatch.setattr(encoder_guard, 'project_encoder', project_encoder)


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
@pytest.mark.parametrize('target', [Target.FRAME, Target.ITEM, Target.BOX])
async def test_core_accepts_the_space_aligned_to_the_served_core_encoder(
    monkeypatch: pytest.MonkeyPatch, key: str, target: Target
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    _bind(monkeypatch, CORE_SLUG, _core_space(target))
    await require_encoder_for(target)


@pytest.mark.asyncio
async def test_core_refuses_a_pe_space_once_the_core_encoder_is_mobileclip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pe_space = _core_space(Target.ITEM)  # built under pe
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _bind(monkeypatch, CORE_SLUG, pe_space)
    with pytest.raises(EmbeddingSpaceError):
        await require_encoder_for(Target.ITEM)


@pytest.mark.parametrize('target', [Target.FRAME, Target.ITEM, Target.BOX, Target.FACE])
def test_workspaces_and_face_stay_pe_under_mobileclip(
    monkeypatch: pytest.MonkeyPatch, target: Target
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    mobile = ce.install_encoder()
    assert served_build_for(target, None) == served_encoder_for(target)
    if target is Target.FACE:
        assert served_build_for(target, mobile) == served_encoder_for(target)
    else:
        assert served_build_for(target, mobile) != served_encoder_for(target)


@pytest.mark.asyncio
async def test_a_workspace_keeps_its_pe_spaces_under_mobileclip(  # smoke: a workspace keeps its pe spaces under mobileclip
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    await require_encoder_for(Target.ITEM, Target.BOX, Target.FRAME)
