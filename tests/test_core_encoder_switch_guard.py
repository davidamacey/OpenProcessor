"""A switch of ``OP_CORE_ENCODER`` is refused, before anything changes, while the target encoder's
Triton engines are not READY (offline: Triton's repository index is a stub)."""

from __future__ import annotations

from typing import Any

import pytest

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services import core_library
from src.services.models.triton_control import TritonControlService
from src.utils.upstream_errors import UpstreamError


pytestmark = pytest.mark.asyncio

MOBILECLIP = ('mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder')


def _index(monkeypatch: pytest.MonkeyPatch, entries: list[dict[str, str]]) -> None:
    async def index(_self: TritonControlService) -> list[dict[str, str]]:
        return entries

    monkeypatch.setattr(TritonControlService, 'get_repository_index', index)


@pytest.fixture(autouse=True)
def _mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)


async def test_engines_with_no_loadable_version_refuse_and_name_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Triton lists a model that has a config.pbtxt but no version folder without a state.
    _index(monkeypatch, [{'name': n} for n in MOBILECLIP])
    encoder = core_library.core_encoder()
    with pytest.raises(EmbeddingSpaceError) as raised:
        await core_library._require_engines_ready(encoder)
    detail = raised.value.detail
    assert all(n in detail for n in MOBILECLIP)
    assert './openprocessor models install --only mobileclip' in detail
    assert raised.value.code == 'embedding_model_unavailable'


async def test_an_unreachable_triton_refuses_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    async def down(_self: TritonControlService) -> Any:
        raise UpstreamError('triton', 'triton_unavailable')

    monkeypatch.setattr(TritonControlService, 'get_repository_index', down)
    with pytest.raises(EmbeddingSpaceError, match='Triton did not answer'):
        await core_library._require_engines_ready(core_library.core_encoder())


async def test_ready_engines_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    _index(monkeypatch, [{'name': n, 'version': '1', 'state': 'READY'} for n in MOBILECLIP])
    await core_library._require_engines_ready(core_library.core_encoder())
