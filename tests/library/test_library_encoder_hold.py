"""A library mid-switch holds new photos (503 with ``Retry-After``); it never fails them (409).

``PUT {L}/encoder`` saves the choice at once, but the library's primary spaces flip to the chosen
encoder only when the builds end, and a process learns of the flip from the epoch poll. A writer that
sees the choice and the old spaces in between is not facing a wrong project: the library is moving.
It answers 503 ``library_encoder_switching`` with ``Retry-After`` (a bulk run waits and resends, see
``src/services/curation/bulk_ingest/sender.py``), and a space read from a stale process cache is read
again before anything is refused. A workspace, which has no switch, keeps its 409.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.project_context import bind_project
from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError, ResolvedSpace, Target
from src.services.embedding_spaces import encoder_guard, resolve
from src.services.library import encoder_choice
from src.services.library.settings import LibraryValues
from tests.embedding_spaces.test_encoder_guard import _core_space


if TYPE_CHECKING:
    from src.services.core_encoder import CoreKey


CARS = uuid.uuid4()


def _record(*, kind: str = 'library') -> Any:
    return SimpleNamespace(id=CARS, slug=str(CARS)[:8], kind=kind, reserved=False, lock_key=1)


def _space_of(key: CoreKey, target: Target) -> ResolvedSpace:
    """The crop space (or frame space) the install makes under encoder ``key``."""
    saved = TritonModelConfig.CORE_ENCODER
    TritonModelConfig.CORE_ENCODER = key
    try:
        return _core_space(target)
    finally:
        TritonModelConfig.CORE_ENCODER = saved


@pytest.fixture(autouse=True)
def _cars_chose_mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')

    async def library_values(_project_id: uuid.UUID) -> LibraryValues:
        return LibraryValues(encoder='mobileclip')

    monkeypatch.setattr(encoder_choice, 'library_values', library_values)


@pytest.mark.asyncio
async def test_a_library_still_on_its_old_spaces_is_held_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pe_space = _space_of('pe', Target.ITEM)

    async def embedding_space(_target: Target) -> ResolvedSpace:
        return pe_space

    monkeypatch.setattr(encoder_guard, 'embedding_space', embedding_space)
    with bind_project(_record()), pytest.raises(EmbeddingSpaceError) as err:
        await encoder_guard.require_encoder_for(Target.ITEM)
    assert err.value.status == 503
    assert err.value.code == 'library_encoder_switching'
    assert err.value.retry_after is not None
    assert 'library/encoder/re_embed' in err.value.detail


@pytest.mark.asyncio
async def test_a_workspace_of_another_encoder_is_still_a_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pe_space = _space_of('pe', Target.ITEM)

    async def embedding_space(_target: Target) -> ResolvedSpace:
        return ResolvedSpace(**{**pe_space.__dict__, 'triton_image_model': 'older_image'})

    monkeypatch.setattr(encoder_guard, 'embedding_space', embedding_space)
    with bind_project(_record(kind='workspace')), pytest.raises(EmbeddingSpaceError) as err:
        await encoder_guard.require_encoder_for(Target.ITEM)
    assert err.value.status == 409
    assert err.value.code == 'embedding_model_unavailable'
    assert err.value.retry_after is None


@pytest.mark.asyncio
async def test_a_process_that_missed_the_flip_reads_the_spaces_again_before_refusing(  # smoke: a process that missed the flip reads the spaces again before refusing
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The epoch poll has not reached this process, so its cache still holds the PE spaces after
    the flip; the library chose MobileCLIP and its spaces now are. Nothing may be refused."""
    stale = _space_of('pe', Target.ITEM)
    fresh = _space_of('mobileclip', Target.ITEM)
    truth = {'space': fresh}

    def entry(space: ResolvedSpace) -> resolve._Entry:
        return resolve._Entry(CARS, 7, (space,), ((Target.ITEM, space.space_key),))

    async def load(_slug: str) -> resolve._Entry:
        return entry(truth['space'])

    async def epoch(_slug: str) -> int:
        return 7  # the poll has not moved: the cache looks current

    resolve.clear_cache()
    resolve._cache[_record().slug] = entry(stale)
    monkeypatch.setattr(resolve, '_load', load)
    monkeypatch.setattr(resolve, '_current_epoch', epoch)
    try:
        with bind_project(_record()):
            await encoder_guard.require_encoder_for(Target.ITEM)
    finally:
        resolve.clear_cache()
