"""On a home footprint the export and promote jobs hold the worker's card around their engine build.

The build runs in the export worker's own child process, which no model eviction reaches, so the job claims the card
the way the other GPU jobs do (``src/tasks/runtime/gpu_claim.py``): the home sequencer takes the served models off it
and they come back on their next call. Claim, release and build are stand-ins here; no database and no card.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.clients import engine_needs
from src.domain.job_failure import JobFailedError
from src.services.models import convert_run, engine_card
from src.services.models.engine_build import EngineBuildFailedError
from src.tasks.runtime.gpu_claim import GpuBusyError
from tests._fake_args import fake_job_context


@dataclass
class Card:
    """What happened, in order, and what the stand-ins answer."""

    events: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=lambda: ['{"precision": "fp16"}'])
    exit_code: int = 0
    busy: bool = False
    home: bool = True
    cancelled: bool = False

    def builder(self) -> Any:
        ctx = SimpleNamespace(job_id='job-1', cancelled=lambda: self.cancelled)
        return engine_card.engine_builder(fake_job_context(ctx))

    def build(self) -> Any:
        return asyncio.run(
            self.builder()('wheels', Path('/models'), cancelled=lambda: self.cancelled)
        )


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> Card:
    state = Card()

    async def needed(_name: str) -> list[str]:
        return state.lines

    async def run_convert(_cmd: Any, **_kw: Any) -> SimpleNamespace:
        state.events.append('build')
        return SimpleNamespace(cancelled=False, returncode=state.exit_code, tail=['failed'])

    async def claim(_ctx: Any, _find: Any) -> list[str]:
        if state.busy:
            raise GpuBusyError('gpu_busy: the card is held')
        state.events.append('claim')
        return ['GPU-0']

    async def release(_ctx: Any) -> None:
        state.events.append('release')

    monkeypatch.setattr(engine_needs, 'needed_lines', needed)
    monkeypatch.setattr(convert_run, 'run_convert', run_convert)
    monkeypatch.setattr(engine_card, 'claim_cards', claim)
    monkeypatch.setattr(engine_card, 'release_cards', release)
    monkeypatch.setattr(engine_card, 'sequencer_enabled', lambda: state.home)
    return state


def test_the_card_is_claimed_before_the_build_and_released_after_it(card: Card) -> None:
    card.build()

    assert card.events == ['claim', 'build', 'release']


def test_the_card_is_released_after_a_build_that_failed(card: Card) -> None:
    card.exit_code = 1

    with pytest.raises(EngineBuildFailedError):
        card.build()

    assert card.events == ['claim', 'build', 'release']


def test_a_release_that_fails_does_not_lose_the_engine_that_was_built(
    card: Card, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reservation that stays behind ends with the job; the finished build must not."""

    async def release(_ctx: Any) -> None:
        raise SQLAlchemyError('the database went away')

    monkeypatch.setattr(engine_card, 'release_cards', release)

    assert card.build() is not None
    assert card.events == ['claim', 'build']


def test_a_card_that_stays_busy_starts_no_build(card: Card) -> None:
    card.busy = True

    with pytest.raises(JobFailedError) as failed:
        card.build()

    assert failed.value.code == 'gpu_busy'
    assert card.events == ['release']


def test_a_cancel_while_waiting_starts_no_build_for_a_caller_that_passes_no_cancel(
    card: Card,
) -> None:
    """A promote hands the builder no cancel of its own; the card is still not confirmed free."""
    card.cancelled = True

    assert asyncio.run(card.builder()('wheels', Path('/models'))) is None
    assert card.events == ['claim', 'release']


def test_the_builder_of_a_job_stops_at_the_jobs_own_cancel(
    card: Card, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A promote passes no ``cancelled``: its build must still end when the job is cancelled."""
    asked: list[bool] = []

    async def run_convert(_cmd: Any, *, cancelled: Any, **_kw: Any) -> SimpleNamespace:
        card.cancelled = True
        asked.append(cancelled())
        return SimpleNamespace(cancelled=True, returncode=-1, tail=[])

    monkeypatch.setattr(convert_run, 'run_convert', run_convert)
    assert asyncio.run(card.builder()('wheels', Path('/models'))) is None
    assert asked == [True]


def test_a_cancel_while_waiting_for_the_card_starts_no_build(card: Card) -> None:
    card.cancelled = True

    assert card.build() is None
    assert card.events == ['claim', 'release']


def test_a_model_that_needs_no_engine_claims_no_card(card: Card) -> None:
    card.lines = []

    card.build()

    assert card.events == []


def test_without_the_home_sequencer_nothing_is_claimed(card: Card) -> None:
    """A claim would otherwise reach the Docker arbiter, which stops every service it lists."""
    card.home = False

    card.build()

    assert card.events == ['build']


def test_the_card_claimed_is_the_one_this_worker_recorded(
    card: Card, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    async def claim(_ctx: Any, find: Any) -> list[str]:
        find(None)
        return ['GPU-0']

    monkeypatch.setattr(engine_card, 'claim_cards', claim)

    def on_host(_session: Any, host: str) -> list[Any]:
        asked.append(host)
        return []

    monkeypatch.setattr(engine_card.gpu_devices, 'on_host', on_host)
    monkeypatch.setattr(engine_card.socket, 'gethostname', lambda: 'export-worker-1')

    card.build()

    assert asked == ['export-worker-1']
