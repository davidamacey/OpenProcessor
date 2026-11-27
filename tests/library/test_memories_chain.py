"""The memories job runs the daily pick after the build and the clean-up, and before the featured photos."""

from __future__ import annotations

from typing import Any

import pytest

from src.services.library.memories import featured, job, surfacing
from src.tasks import library_memories


pytestmark = pytest.mark.asyncio


class Ctx:
    """The parts of a job context the chain passes along."""


@pytest.fixture
def order(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def build(_ctx: Any) -> dict[str, Any]:
        calls.append('build')
        return {'created': 1, 'cleaned': {}}

    async def feature(_ctx: Any, _result: Any) -> None:
        calls.append('featured')

    monkeypatch.setattr(job, 'run_memories_job', build)
    monkeypatch.setattr(featured, 'start_after_build', feature)
    return calls


async def test_the_pick_runs_between_the_build_and_the_featured_photos(
    order: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def pick(_ctx: Any, result: Any) -> int | None:
        assert 'cleaned' in result  # the clean-up has run
        order.append('pick')
        return 3

    monkeypatch.setattr(surfacing, 'pick_after_build', pick)
    result = await library_memories.build_then_feature(Ctx())  # type: ignore[arg-type]
    assert order == ['build', 'pick', 'featured']
    assert result['surfaced'] == 3


async def test_a_build_that_did_not_pick_adds_nothing_to_its_result(
    order: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def pick(_ctx: Any, _result: Any) -> int | None:
        order.append('pick')
        return None

    monkeypatch.setattr(surfacing, 'pick_after_build', pick)
    result = await library_memories.build_then_feature(Ctx())  # type: ignore[arg-type]
    assert order == ['build', 'pick', 'featured']
    assert 'surfaced' not in result
