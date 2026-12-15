"""A core search whose serving encoder differs from the encoder of the stored vectors is refused.

The stored frame space of ``core`` follows the encoder the ``db-migrate`` step was run with; the API
encodes the query with the encoder it was started with (``OP_CORE_ENCODER``). A stack where the two
disagree (a half-finished switch) must answer 409 ``encoder_mismatch`` naming both, never a 500 from
a vector of the wrong width or a ranking of vectors of two spaces.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services import core_encoder, core_search
from tests._fake_args import fake_as, fake_session


if TYPE_CHECKING:
    from collections.abc import Callable

PE_SPACE = 'pe_core_l14_336_v1'


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def _set(key: str) -> None:
        monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)

    return _set


def _mobileclip_space() -> str:
    return core_encoder._use(core_encoder._row(core_encoder.MOBILECLIP_KEY), 'm', 'frame').space


def test_the_stored_space_of_the_served_encoder_passes(
    serve: Callable[[str], None],
) -> None:  # smoke: the stored space of the served encoder passes
    serve('pe')
    core_encoder.require_frame_space(PE_SPACE)
    serve('mobileclip')
    core_encoder.require_frame_space(_mobileclip_space())


@pytest.mark.parametrize(('serving', 'stored'), [('pe', 'mobileclip'), ('mobileclip', 'pe')])
def test_vectors_of_the_other_encoder_are_a_409_naming_both_and_the_remedy(
    serve: Callable[[str], None], serving: str, stored: str
) -> None:
    serve(serving)
    space = PE_SPACE if stored == 'pe' else _mobileclip_space()
    with pytest.raises(EmbeddingSpaceError) as refused:
        core_encoder.require_frame_space(space)
    assert refused.value.status == 409
    assert refused.value.code == 'encoder_mismatch'
    detail = refused.value.detail
    assert f'OP_CORE_ENCODER={serving}' in detail
    assert f'the {stored} encoder ({space})' in detail
    assert 'db-migrate' in detail
    assert 'api-py, jobs-worker and periodic-worker' in detail


@pytest.mark.asyncio
async def test_a_search_refuses_before_any_vector_query_when_the_encoders_differ(
    monkeypatch: pytest.MonkeyPatch, serve: Callable[[str], None]
) -> None:
    serve('pe')

    async def space(_target: Any) -> Any:
        return SimpleNamespace(space_key=_mobileclip_space())

    async def must_not_search(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('a vector query ran against vectors of another encoder')

    monkeypatch.setattr(core_search, 'embedding_space', space)
    monkeypatch.setattr(core_search, 'search_space', must_not_search)
    monkeypatch.setattr(core_search, 'current_project_id', lambda: None)
    with pytest.raises(EmbeddingSpaceError) as refused:
        await core_search._frame_matches(
            fake_session(), fake_as(np.ndarray, SimpleNamespace(tolist=lambda: [0.0])), 10
        )
    assert refused.value.code == 'encoder_mismatch'
