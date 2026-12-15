"""Where a space's status may go: ``retired`` is left only by a revive, and the generic build still
refuses a retired space (so no existing route brings one back)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain.embedding_spaces import TRANSITIONS, EmbeddingSpaceError, Status, Target
from src.services.embedding_spaces import start
from tests._fake_args import fake_session
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, space


if TYPE_CHECKING:
    from src.services.embedding_spaces.capacity import SpaceCapacity


def test_a_retired_space_can_only_become_pending() -> None:
    assert TRANSITIONS[Status.RETIRED] == frozenset({Status.PENDING})


def test_no_other_status_leads_back_to_pending() -> None:
    assert [s for s, to in TRANSITIONS.items() if Status.PENDING in to] == [Status.RETIRED]


@pytest.mark.asyncio
async def test_the_generic_build_still_refuses_a_retired_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retired = space(Target.FRAME, KEY_CLIP, status=Status.RETIRED)

    async def get_space(*_a: Any, **_k: Any) -> Any:
        return retired

    @asynccontextmanager
    async def project_tx(*_a: Any, **_k: Any) -> Any:
        yield

    monkeypatch.setattr(start.repo, 'get_space', get_space)
    monkeypatch.setattr(start, 'project_tx', project_tx)
    with pytest.raises(EmbeddingSpaceError) as err:
        await start.build_again(
            fake_session(object()),
            PROJECT,
            cast('SpaceCapacity', object()),
            target=Target.FRAME,
            key=KEY_CLIP,
            mode=start.ReindexMode.BUILD,
            batch_size=64,
            idempotency_key=None,
            requested_by='t',
        )
    assert err.value.code == 'embedding_space_state'
