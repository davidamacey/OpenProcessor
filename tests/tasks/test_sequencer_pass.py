"""The home sequencer is asked for a pass the moment a job lets go of the card, and when a pass stopped at its time
budget: the models come back with no idle card in between (rr19: 15 s were lost before the crop encoder's load)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from celery import Celery
from kombu.exceptions import OperationalError

from src.config.task_routes import ROUTES
from src.domain import gpu_arbiter_state as state
from src.services.models import idle_unload as rules
from src.services.periodic import home_sequencer
from src.tasks.runtime import gpu_claim, sequencer_pass


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.tasks.runtime.context import JobContext


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What happened, in order: the tasks sent and (:class:`_Ctx`) the end of the job's transaction."""
    events: list[str] = []

    def send_task(name: str, *, expires: float) -> None:
        assert 0 < expires <= 15
        events.append(name)

    monkeypatch.setattr(sequencer_pass, 'current_app', SimpleNamespace(send_task=send_task))
    monkeypatch.setattr(sequencer_pass, 'sequencer_enabled', lambda: True)
    return events


class _Ctx:
    job_id = 'job'

    def __init__(self, events: list[str]) -> None:
        self.events = events

    @contextlib.asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        async def run_sync(_work: object) -> None:
            return None

        yield SimpleNamespace(run_sync=run_sync)
        self.events.append('committed')


def test_the_task_is_the_sequencers_own() -> None:
    assert sequencer_pass.TASK in ROUTES


@pytest.mark.asyncio
async def test_a_released_card_asks_for_a_pass_after_the_release_is_committed(
    sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_claim, 'claims_served', lambda: True)

    await gpu_claim.release_cards(cast('JobContext', _Ctx(sent)))

    assert sent == ['committed', sequencer_pass.TASK]


@pytest.mark.asyncio
async def test_nothing_is_sent_without_the_home_sequencer(
    sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sequencer_pass, 'sequencer_enabled', lambda: False)
    await sequencer_pass.ask_for_pass()
    assert sent == []


@pytest.mark.asyncio
async def test_a_broker_that_is_away_does_not_fail_the_job(
    sent: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(_name: str, **_kw: object) -> None:
        raise OperationalError('no broker')

    monkeypatch.setattr(sequencer_pass, 'current_app', SimpleNamespace(send_task=refuse))
    await sequencer_pass.ask_for_pass()
    assert sent == []
    assert 'sequencer_pass_not_asked error=no broker' in caplog.text


def _serve_with(
    monkeypatch: pytest.MonkeyPatch, report: rules.ClaimReport, claims: tuple[object, ...] = ()
) -> None:
    intent = SimpleNamespace(
        claims=claims, record=state.SequencerRecord(held_queues=(), unloaded=('a', 'b'))
    )

    @contextlib.asynccontextmanager
    async def nothing(*_a: object, **_kw: object) -> AsyncIterator[Any]:
        async def run_sync(work: object) -> object:
            return intent if work is home_sequencer._read_intent else None

        yield SimpleNamespace(run_sync=run_sync)

    async def serve_claims(*_a: object, **_kw: object) -> rules.ClaimReport:
        return report

    monkeypatch.setattr(home_sequencer, 'tick_lock', nothing)
    monkeypatch.setattr(home_sequencer, 'deployment_tx', nothing)
    monkeypatch.setattr(home_sequencer, 'async_session_factory', lambda: nothing)
    monkeypatch.setattr(home_sequencer.rules, 'serve_claims', serve_claims)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('report', 'claims', 'asked'),
    [
        (rules.ClaimReport(loaded=['a'], off=('b',)), (), True),
        (rules.ClaimReport(loaded=['a', 'b']), (), False),
        (rules.ClaimReport(off=('a', 'b')), (), False),
        (rules.ClaimReport(unloaded=['a'], off=('a', 'b')), ('job',), False),
    ],
    ids=['stopped at its budget', 'all back', 'nothing loaded', 'a job holds the card'],
)
async def test_a_pass_that_left_models_off_is_followed_at_once(
    sent: list[str],
    monkeypatch: pytest.MonkeyPatch,
    report: rules.ClaimReport,
    claims: tuple[object, ...],
    asked: bool,
) -> None:
    _serve_with(monkeypatch, report, claims)
    await home_sequencer.serve(cast('rules.SequencedServer', object()), put_back=['a', 'b'])
    assert sent == ([sequencer_pass.TASK] if asked else [])


@pytest.mark.asyncio
async def test_the_message_goes_through_the_app_of_the_running_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GPU images have no producer; ``send_task`` of a real app takes the call as it is made."""
    app = Celery('t', broker='memory://', set_as_current=False)
    published: list[str] = []
    monkeypatch.setattr(
        app.amqp, 'send_task_message', lambda _p, name, _m, **_kw: published.append(name)
    )
    monkeypatch.setattr(sequencer_pass, 'current_app', app)
    monkeypatch.setattr(sequencer_pass, 'sequencer_enabled', lambda: True)
    await sequencer_pass.ask_for_pass()
    assert published == [sequencer_pass.TASK]
