"""The two media queues are liveness-gated; the transcode worker states its encoder self-test."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.config.queue import TaskQueues
from src.db.repos import worker_liveness
from src.db.session import async_session_factory, deployment_tx
from src.tasks import queue_liveness


def worker(*queues: str) -> SimpleNamespace:
    amqp = SimpleNamespace(queues=SimpleNamespace(consume_from={q: object() for q in queues}))
    return SimpleNamespace(app=SimpleNamespace(amqp=amqp))


def test_both_media_queues_are_gated_and_the_other_queues_are_untouched() -> None:
    assert queue_liveness.consumed(worker('media_remux', 'media_transcode', 'jobs')) == (
        'media_remux',
        'media_transcode',
    )
    assert queue_liveness.consumed(worker('cluster', 'arbiter')) == ('cluster', 'arbiter')


def test_the_render_queue_is_gated_without_stating_a_capability() -> None:
    assert queue_liveness.consumed(worker('media_render', 'jobs')) == ('media_render',)
    assert TaskQueues.MEDIA_RENDER not in queue_liveness.CAPABILITY_PROVIDERS


def test_the_analysis_queue_is_gated_without_stating_a_capability() -> None:
    assert queue_liveness.consumed(worker('media_analyse', 'jobs')) == ('media_analyse',)
    assert TaskQueues.MEDIA_ANALYSE not in queue_liveness.CAPABILITY_PROVIDERS


def test_only_the_two_queues_that_hold_the_card_state_a_capability() -> None:
    """The transcode worker encodes and decodes on it; the remux worker decodes the storyboard's key frames on it."""
    assert set(queue_liveness.CAPABILITY_PROVIDERS) == {
        TaskQueues.MEDIA_TRANSCODE,
        TaskQueues.MEDIA_REMUX,
    }


def test_the_beat_asks_the_provider_once_and_writes_it_on_every_touch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    written: list[tuple[str, dict[str, Any]]] = []
    answer = {'ffmpeg': 'v', 'nvenc': True, 'nvdec': True}

    def provider() -> dict[str, Any]:
        asked.append('x')
        return answer

    monkeypatch.setitem(queue_liveness.CAPABILITY_PROVIDERS, TaskQueues.MEDIA_TRANSCODE, provider)
    monkeypatch.setitem(queue_liveness.CAPABILITY_PROVIDERS, TaskQueues.MEDIA_REMUX, dict)
    monkeypatch.setattr(
        queue_liveness,
        'touch',
        lambda queue, capabilities=None: written.append((queue, capabilities)),
    )
    ticks = iter([False, False])  # stop after the second round

    class Stop:
        def wait(self, _timeout: float) -> bool:
            return next(ticks, True)

    monkeypatch.setattr(queue_liveness, '_stop', Stop())
    queue_liveness._beat(('media_remux', 'media_transcode'))
    assert asked == ['x']
    assert written == [('media_remux', {}), ('media_transcode', answer)] * 3


@pytest.mark.db
@pytest.mark.usefixtures('pg_env')
def test_the_capabilities_are_written_and_replaced_on_conflict(pg) -> None:
    sql(pg, 'DELETE FROM worker_capabilities')
    queue_liveness.touch('media_transcode', {'nvenc': True})
    queue_liveness.touch('media_transcode', {'nvenc': False, 'nvdec': False})
    [(queue, capabilities)] = sql(pg, 'SELECT queue, capabilities FROM worker_capabilities')
    assert (queue, capabilities) == ('media_transcode', {'nvenc': False, 'nvdec': False})


async def _capable(queue: str, key: str, within_s: float = 60.0) -> bool:
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        return await worker_liveness.live_capable(session, queue, key, within_s)


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'bound_async_engine')
def test_live_capable_is_false_for_a_stale_row_a_false_flag_and_a_missing_key(pg) -> None:
    sql(pg, 'DELETE FROM worker_capabilities')
    assert asyncio.run(_capable('media_transcode', 'nvenc')) is False  # no row at all
    queue_liveness.touch('media_transcode', {'nvenc': True, 'note': 'true'})
    assert asyncio.run(_capable('media_transcode', 'nvenc')) is True
    assert asyncio.run(_capable('media_transcode', 'nvdec')) is False  # key missing
    assert (
        asyncio.run(_capable('media_transcode', 'note')) is False
    )  # the string "true" is not JSON true
    assert asyncio.run(_capable('media_remux', 'nvenc')) is False  # another queue
    sql(pg, "UPDATE worker_capabilities SET seen_at = now() - interval '5 minutes'")
    assert asyncio.run(_capable('media_transcode', 'nvenc')) is False  # stale
    queue_liveness.touch('media_transcode', {'nvenc': False})
    assert asyncio.run(_capable('media_transcode', 'nvenc')) is False  # fresh but false
