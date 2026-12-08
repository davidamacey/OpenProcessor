"""The lifecycle of a prepared video version, against a database and the real job service.

Only the broker is replaced: every start inserts a real ``jobs`` row (idempotency key, exclusive
group) and records the dispatch it would have sent.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _playables import playable_row, seed_playable, seed_video
from fixtures.job_rows import make_project, sql

from src.clients.storage.roots import RootedStore
from src.db.session import async_session_factory, project_tx
from src.domain import prepare_retry, video_keys
from src.domain.video_codec import VideoFacts
from src.services.jobs import service as job_service
from src.services.library.video import lifecycle


if TYPE_CHECKING:
    from pathlib import Path


KIND = 'library_video_remux'
PROJECT_KEY = 7
GB = 1024**3


def facts(**overrides: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov', 'codec': 'hev1', 'codec_string': 'hev1.1.6.L93.B0',
        'audio_codec': 'lpcm', 'bit_depth': 8, 'transfer': 'sdr', 'width': 1920,
        'height': 1080, 'rotation_deg': 0, 'frame_rate': 30.0, 'size_bytes': 5_000_000,
        'duration_s': 60.0,
    }  # fmt: skip
    values.update(overrides)
    return VideoFacts(**values)


# --- the pure rules -----------------------------------------------------------------------------


def test_a_remux_over_half_the_bound_is_refused() -> None:
    assert lifecycle.refuse_size(facts(size_bytes=GB // 2 + 1), 'remux', GB)
    assert not lifecycle.refuse_size(facts(size_bytes=GB // 2), 'remux', GB)


def test_a_transcode_is_sized_from_its_duration_at_twelve_megabit() -> None:
    per_hour = 3600 * 12_000_000 // 8
    assert lifecycle.refuse_size(facts(duration_s=3600.0), 'transcode', per_hour * 2 - 2)
    assert not lifecycle.refuse_size(facts(duration_s=3600.0), 'transcode', per_hour * 2)
    # the original's size does not matter for a transcode
    assert not lifecycle.refuse_size(facts(size_bytes=10 * GB, duration_s=10.0), 'transcode', GB)


def test_a_preview_counts_its_few_seconds_not_the_original_or_the_whole_duration() -> None:
    six_seconds = 6 * 1_500_000 // 8
    big = facts(size_bytes=10 * GB, duration_s=7200.0)
    assert six_seconds == lifecycle.PREVIEW_BYTES_MAX
    assert lifecycle.refuse_size(big, 'preview', six_seconds * 2 - 2)
    assert not lifecycle.refuse_size(big, 'preview', six_seconds * 2)


def test_the_retryable_reasons_are_the_five_a_new_attempt_can_fix() -> None:
    assert {
        'job_lost',
        'timeout',
        'cancelled',
        'out_of_space',
        'store_unavailable',
    } == lifecycle.RETRYABLE
    assert (lifecycle.PLAYABLE_START_GRACE_S, lifecycle.PLAYABLE_RETRY_AFTER_S) == (60, 600)


# --- against a database -------------------------------------------------------------------------


class Broker:
    def __init__(self) -> None:
        self.sent: list[uuid.UUID] = []

    def dispatch(self, _kind: str, job_id: uuid.UUID) -> None:
        self.sent.append(job_id)


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> Broker:
    fake = Broker()
    monkeypatch.setattr(job_service.dispatching, 'dispatch', fake.dispatch)
    monkeypatch.setattr(job_service, 'wake', lambda _project: None)
    return fake


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    return RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path})


@pytest.fixture
def world(pg_env, bound_async_engine, broker):
    project = make_project(pg_env)
    photo_key, image_id = seed_video(pg_env, project)
    return pg_env, project, lifecycle.PlayableSource(photo_key, image_id, facts())


def run_prepare(world: Any, store: RootedStore, source: Any = None, mode: str = 'remux') -> Any:
    _pg, project, default_source = world
    return asyncio.run(
        lifecycle.prepare(
            async_session_factory(), project, source or default_source, mode, KIND,
            project_key=PROJECT_KEY, store=store,
        )
    )  # fmt: skip


def run_view(world: Any, mode: str = 'remux', source: Any = None) -> Any:
    _pg, project, default_source = world
    source = source or default_source

    async def read() -> Any:
        async with async_session_factory()() as session, project_tx(session, project):
            return await lifecycle.view(session, project, source.photo_key, mode)

    return asyncio.run(read())


def jobs(pg: Any, project: uuid.UUID) -> list[tuple[Any, ...]]:
    return sql(
        pg,
        'SELECT idempotency_key, params, status, id FROM jobs WHERE project_id = %s AND kind = %s '
        'ORDER BY created_at',
        project,
        KIND,
    )


def folder(store: RootedStore, source: Any, key: int) -> Path:
    return store.local_path_for(
        video_keys.playable_folder(PROJECT_KEY, source.image_id, 'remux', key), write=True
    )


@pytest.mark.db
def test_a_first_prepare_inserts_the_row_and_starts_one_job_with_the_identity_key(
    world, store, broker
) -> None:
    pg, project, source = world
    view = run_prepare(world, store)
    assert (view.state, view.dead, view.can_retry, view.refused) == (
        'preparing',
        False,
        False,
        False,
    )
    [(key, params, status, job_id)] = jobs(pg, project)
    assert key == f'video-playable:{view.playable_key}'
    assert params == {'image_id': str(source.image_id), 'mode': 'remux'}
    assert status == 'queued'
    assert playable_row(pg, view.playable_key)['job_id'] == job_id
    assert broker.sent == [job_id]


@pytest.mark.db
def test_a_repeat_joins_the_same_job(world, store, broker) -> None:
    pg, project, _source = world
    first = run_prepare(world, store)
    second = run_prepare(world, store)
    assert second.playable_key == first.playable_key
    assert len(jobs(pg, project)) == 1
    assert len(broker.sent) == 1


@pytest.mark.db
def test_two_concurrent_first_calls_make_one_row_and_one_job(world, store, broker) -> None:
    pg, project, source = world

    async def both() -> list[Any]:
        async with asyncio.TaskGroup() as group:
            calls = [
                group.create_task(
                    lifecycle.prepare(
                        async_session_factory(), project, source, 'remux', KIND,
                        project_key=PROJECT_KEY, store=store,
                    )
                )
                for _ in range(2)
            ]  # fmt: skip
        return [call.result() for call in calls]

    one, two = asyncio.run(both())
    assert one.playable_key == two.playable_key
    assert len(jobs(pg, project)) == 1
    assert sql(pg, 'SELECT count(*) FROM video_playables WHERE project_id = %s', project) == [(1,)]


@pytest.mark.db
def test_a_second_video_starts_a_second_job(world, store) -> None:
    pg, project, _source = world
    other_key, other_id = seed_video(pg, project)
    run_prepare(world, store)
    run_prepare(world, store, lifecycle.PlayableSource(other_key, other_id, facts()))
    assert len(jobs(pg, project)) == 2


@pytest.mark.db
def test_a_recent_unsupported_failure_is_served_and_not_restarted(world, store, broker) -> None:
    pg, project, source = world
    # a failure at the facts the video has now (a row with no digest counts as made at other facts)
    key = seed_playable(
        pg, project, source.photo_key, state='failed', failure='unsupported_input',
        facts_digest=prepare_retry.facts_digest(source.facts),
    )  # fmt: skip
    view = run_prepare(world, store)
    assert (view.state, view.failure, view.can_retry, view.playable_key) == (
        'failed', 'unsupported_input', False, key,
    )  # fmt: skip
    assert jobs(pg, project) == []
    assert broker.sent == []


@pytest.mark.db
def test_an_old_unsupported_failure_is_replaced(world, store) -> None:
    pg, project, source = world
    key = seed_playable(pg, project, source.photo_key, state='failed', failure='unsupported_input')
    sql(
        pg,
        "UPDATE video_playables SET updated_at = now() - interval '11 minutes' WHERE project_id = %s",
        project,
    )
    assert run_view(world).can_retry is True
    view = run_prepare(world, store)
    assert view.state == 'preparing'
    assert view.playable_key != key
    assert playable_row(pg, key) is None


@pytest.mark.db
def test_a_retryable_failure_is_replaced_with_a_new_key_after_its_folder_is_removed(
    world, store
) -> None:
    pg, project, source = world
    old = run_prepare(world, store)
    sql(pg, "UPDATE jobs SET status = 'failed', finished_at = now() WHERE project_id = %s", project)
    sql(
        pg,
        "UPDATE video_playables SET state = 'failed', failure = 'timeout' WHERE playable_key = %s",
        old.playable_key,
    )
    leftover = folder(store, source, old.playable_key)
    leftover.mkdir(parents=True)
    (leftover / 'remux.mp4.part').write_bytes(b'half')
    view = run_prepare(world, store)
    assert view.state == 'preparing'
    assert view.playable_key != old.playable_key
    assert not leftover.exists()
    assert playable_row(pg, old.playable_key) is None
    keys = [row[0] for row in jobs(pg, project)]
    assert keys == [f'video-playable:{old.playable_key}', f'video-playable:{view.playable_key}']


@pytest.mark.db
@pytest.mark.parametrize('job_status', ['failed', 'cancelled', 'interrupted'])
def test_a_preparing_row_whose_job_died_is_failed_job_lost_and_replaced(
    world, store, job_status: str
) -> None:
    pg, project, _source = world
    first = run_prepare(world, store)
    if job_status == 'interrupted':
        sql(
            pg,
            "UPDATE jobs SET status = 'running', owner = 'w', lease_expires_at = now() "
            'WHERE project_id = %s',
            project,
        )
    finished = 'NULL' if job_status == 'interrupted' else 'now()'
    sql(
        pg,
        f"UPDATE jobs SET status = '{job_status}', finished_at = {finished} WHERE project_id = %s",
        project,
    )
    seen = run_view(world)
    assert (seen.state, seen.failure, seen.dead, seen.can_retry) == (
        'failed',
        'job_lost',
        True,
        True,
    )
    assert seen.bytes == 0
    again = run_prepare(world, store)
    assert (again.state, again.dead) == ('preparing', False)
    assert again.playable_key != first.playable_key


@pytest.mark.db
def test_a_row_with_no_job_is_dead_only_after_the_grace(world) -> None:
    pg, project, source = world
    seed_playable(pg, project, source.photo_key, age_s=30)
    assert run_view(world).state == 'preparing'
    sql(
        pg,
        "UPDATE video_playables SET created_at = now() - interval '61 seconds' WHERE project_id = %s",
        project,
    )
    seen = run_view(world)
    assert (seen.state, seen.failure, seen.dead) == ('failed', 'job_lost', True)


@pytest.mark.db
def test_a_live_or_finished_job_never_makes_a_row_dead(world, store) -> None:
    pg, project, _source = world
    first = run_prepare(world, store)
    sql(
        pg,
        "UPDATE video_playables SET created_at = now() - interval '1 hour' WHERE project_id = %s",
        project,
    )
    assert run_view(world).dead is False
    assert run_prepare(world, store).playable_key == first.playable_key


@pytest.mark.db
def test_a_busy_group_is_answered_by_the_row_that_was_read_again(world, store, broker) -> None:
    pg, project, _source = world
    first = run_prepare(world, store)
    # the first attempt lost its job id: dead after the grace, yet its job is still active
    sql(pg, 'UPDATE video_playables SET job_id = NULL WHERE project_id = %s', project)
    sql(
        pg,
        "UPDATE video_playables SET created_at = now() - interval '2 minutes' WHERE project_id = %s",
        project,
    )
    view = run_prepare(world, store)
    assert view.state == 'preparing'
    assert view.playable_key != first.playable_key
    assert len(jobs(pg, project)) == 1
    assert len(broker.sent) == 1


@pytest.mark.db
def test_touch_sets_last_played_at_and_nothing_else(world) -> None:
    pg, project, source = world
    key = seed_playable(pg, project, source.photo_key, state='ready', played_ago_s=7200)
    before = sql(
        pg, 'SELECT updated_at, state, bytes FROM video_playables WHERE playable_key = %s', key
    )

    async def touch() -> bool:
        async with async_session_factory()() as session, project_tx(session, project):
            return await lifecycle.record_play(session, project, source.photo_key, 'remux')

    assert asyncio.run(touch()) is True
    after = sql(
        pg,
        "SELECT updated_at, state, bytes, now() - last_played_at < interval '1 minute' "
        'FROM video_playables WHERE playable_key = %s',
        key,
    )
    assert after[0][:3] == before[0]
    assert after[0][3] is True


@pytest.mark.db
def test_a_version_over_half_the_cache_is_refused_and_starts_nothing(
    world, store, broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg, project, source = world
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '1')
    big = lifecycle.PlayableSource(source.photo_key, source.image_id, facts(size_bytes=GB))
    view = run_prepare(world, store, big)
    assert (view.state, view.refused) == ('none', True)
    assert jobs(pg, project) == []
    assert sql(pg, 'SELECT count(*) FROM video_playables WHERE project_id = %s', project) == [(0,)]
    assert broker.sent == []


@pytest.mark.db
def test_a_ready_version_is_returned_even_when_its_size_is_over_the_bound(
    world, store, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg, project, source = world
    key = seed_playable(pg, project, source.photo_key, state='ready', size_bytes=100)
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '1')
    big = lifecycle.PlayableSource(source.photo_key, source.image_id, facts(size_bytes=GB))
    view = run_prepare(world, store, big)
    assert (view.state, view.playable_key, view.refused) == ('ready', key, False)
