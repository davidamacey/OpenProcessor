"""The vote job asks for its plan again before every page of groups, so a library set to ``off``
while the job runs gets no further vote row (the mode was read once at the start before).

The repository calls are replaced by recorders; the page and group counts show where the job stopped.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.curation import region_text_vote as vote


PROJECT = uuid.UUID(int=7)
PLAN = vote.VotePlan('best_frame', 'capture_window', 5.0, 2, 0.0)


class FakeCtx:
    job_id = uuid.UUID(int=1)

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None

    @asynccontextmanager
    async def session(self):
        yield object()


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'plans': [PLAN, PLAN, None],
        'pages': [[SimpleNamespace(item_keys=[1], member_count=2, lineage_id=uuid.UUID(int=2))]]
        * 3,
        'voted_groups': 0,
        'finished': 0,
        'recorded': 0,
    }

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def plan_now(_session: Any, _project: uuid.UUID) -> Any:
        return state['plans'].pop(0)

    async def mark(*_a: Any, **_k: Any) -> Any:
        return None

    async def analyser(*_a: Any, **_k: Any) -> int:
        return 1

    async def open_run(*_a: Any, **_k: Any) -> uuid.UUID:
        return uuid.UUID(int=3)

    async def page(*_a: Any, **_k: Any) -> list[Any]:
        return state['pages'].pop(0)

    async def group(*_a: Any, **_k: Any) -> vote.GroupOutcome:
        state['voted_groups'] += 1
        return vote.GroupOutcome()

    async def finish(*_a: Any, **_k: Any) -> None:
        state['finished'] += 1

    async def record(*_a: Any, **_k: Any) -> None:
        state['recorded'] += 1

    monkeypatch.setattr(vote, 'bound_job_project', bound)
    monkeypatch.setattr(vote, '_plan_now', plan_now)
    monkeypatch.setattr(vote.vote_results, 'readings_mark', mark)
    monkeypatch.setattr(vote.vote_results, 'group_page', page)
    monkeypatch.setattr(vote, 'get_or_create_analyser', analyser)
    monkeypatch.setattr(vote, 'open_run', open_run)
    monkeypatch.setattr(vote, 'vote_group', group)
    monkeypatch.setattr(vote, 'finish_run', finish)
    monkeypatch.setattr(vote, '_record_voted', record)
    return state


@pytest.mark.asyncio
async def test_a_mode_set_to_off_mid_job_stops_the_next_page_and_records_no_vote(
    run: dict[str, Any],
) -> None:
    totals = await vote.run_vote_job(FakeCtx())  # type: ignore[arg-type]
    # the start plan, then one page voted, then the plan was gone: the second page was never read
    assert run['voted_groups'] == 1
    assert totals['skipped'] == 1
    assert run['finished'] == 1
    assert run['recorded'] == 0


@pytest.mark.asyncio
async def test_a_job_whose_plan_holds_votes_every_page_and_records_the_mark(
    run: dict[str, Any],
) -> None:
    run['plans'] = [PLAN] * 4
    run['pages'] = [*run['pages'][:2], []]
    totals = await vote.run_vote_job(FakeCtx())  # type: ignore[arg-type]
    assert run['voted_groups'] == 2
    assert 'skipped' not in totals
    assert run['recorded'] == 1
