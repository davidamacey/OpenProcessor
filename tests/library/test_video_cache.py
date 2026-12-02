"""The cache bound of prepared versions, the dead-preparation reaper and the tick, against a database."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _playables import FakeJobContext, playable_row, seed_playable, seed_video
from fixtures.job_rows import make_project, sql

from src.clients.storage.roots import RootedStore
from src.db.session import async_session_factory
from src.domain import video_keys
from src.services.library.video import cache, cache_job
from src.services.periodic import video_cache as tick_module


if TYPE_CHECKING:
    from pathlib import Path

CAP = 1000


@pytest.fixture
def _empty_table(pg_env) -> None:
    """The database is this module's own: every test starts with no prepared versions."""
    sql(pg_env, 'DELETE FROM video_playables')


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    return RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path})


class Library:
    """Projects, videos and rows with their folders on disk."""

    def __init__(self, pg: Any, store: RootedStore) -> None:
        self.pg = pg
        self.store = store
        self.videos: dict[uuid.UUID, list[tuple[int, uuid.UUID]]] = {}
        self.keys: dict[uuid.UUID, int] = {}

    def project(self) -> uuid.UUID:
        project = make_project(self.pg)
        [(self.keys[project],)] = sql(
            self.pg, 'SELECT lock_key FROM projects WHERE id = %s', project
        )
        return project

    def row(self, project: uuid.UUID, **columns: Any) -> int:
        """A row with its video and a folder holding one file; returns the playable key."""
        video_key, video_id = seed_video(self.pg, project)
        key = seed_playable(self.pg, project, video_key, **columns)
        folder = self.folder(project, video_id, columns.get('mode', 'remux'), key)
        folder.mkdir(parents=True)
        (folder / 'remux.mp4').write_bytes(b'x')
        self.videos.setdefault(project, []).append((video_key, video_id))
        return key

    def folder(self, project: uuid.UUID, video_id: uuid.UUID, mode: str, key: int) -> Path:
        name = video_keys.playable_folder(self.keys[project], video_id, mode, key)
        return self.store.local_path_for(name, write=True)

    def folder_of(self, project: uuid.UUID, key: int) -> Path:
        [(video_id,)] = sql(
            self.pg,
            'SELECT ph.image_id FROM video_playables p JOIN library_videos v '
            'ON v.video_key = p.video_key JOIN photos ph ON ph.photo_key = v.photo_key '
            'WHERE p.playable_key = %s',
            key,
        )
        return self.folder(project, video_id, 'remux', key)


@pytest.fixture
def library(pg_env, bound_async_engine, store, _empty_table) -> Library:
    return Library(pg_env, store)


def evict(store: Any, cap: int = CAP) -> cache.CacheReport:
    return asyncio.run(
        cache.evict_over_bound(async_session_factory(), cap, dt.datetime.now(dt.UTC), store=store)
    )


HOUR = 3600


@pytest.mark.db
def test_over_the_bound_the_least_recently_played_go_first_down_to_ninety_percent(
    library, store
) -> None:
    project = library.project()
    ready = [
        library.row(project, state='ready', size_bytes=200, played_ago_s=(6 - n) * HOUR)
        for n in range(5)
    ]  # played 6, 5, 4, 3, 2 hours ago
    preparing = library.row(project, state='preparing', size_bytes=350)
    folders = {key: library.folder_of(project, key) for key in ready}

    report = evict(store)

    assert (report.bytes_before, report.bytes_after, report.evicted) == (1350, 750, 3)
    assert [playable_row(library.pg, key) is None for key in ready] == [
        True, True, True, False, False,
    ]  # fmt: skip
    assert [folders[key].exists() for key in ready] == [False, False, False, True, True]
    assert playable_row(library.pg, preparing)['state'] == 'preparing'
    assert cache.OP_MEDIA_CACHE_BYTES._value.get() == 750


@pytest.mark.db
def test_a_preparing_row_counts_toward_the_total_and_is_never_evicted(library, store) -> None:
    project = library.project()
    only_preparing = library.row(project, state='preparing', size_bytes=CAP * 2)
    report = evict(store)
    assert (report.bytes_before, report.evicted) == (CAP * 2, 0)
    assert playable_row(library.pg, only_preparing) is not None
    assert library.folder_of(project, only_preparing).exists()


@pytest.mark.db
def test_under_the_bound_nothing_happens_and_the_gauge_is_set(library, store) -> None:
    project = library.project()
    key = library.row(project, state='ready', size_bytes=CAP, played_ago_s=5 * HOUR)
    report = evict(store)
    assert (report.evicted, report.bytes_after) == (0, CAP)
    assert playable_row(library.pg, key) is not None
    assert cache.OP_MEDIA_CACHE_BYTES._value.get() == CAP


@pytest.mark.db
def test_a_row_played_thirty_minutes_ago_is_kept_even_over_the_bound(library, store) -> None:
    project = library.project()
    recent = library.row(project, state='ready', size_bytes=950, played_ago_s=1800)
    old = library.row(project, state='ready', size_bytes=100, played_ago_s=2 * HOUR)
    report = evict(store)
    assert report.evicted == 1
    assert playable_row(library.pg, old) is None
    assert playable_row(library.pg, recent) is not None
    assert library.folder_of(project, recent).exists()


@pytest.mark.db
def test_files_are_removed_before_the_row_and_a_failed_removal_keeps_the_row(
    library, store
) -> None:
    project = library.project()
    stuck = library.row(project, state='ready', size_bytes=600, played_ago_s=5 * HOUR)
    gone = library.row(project, state='ready', size_bytes=600, played_ago_s=4 * HOUR)
    seen: list[bool] = []

    class Wrapper:
        def delete_prefix(self, prefix: str) -> int:
            if prefix.endswith(f'-{stuck}'):
                raise OSError('read-only')
            seen.append(playable_row(library.pg, gone) is not None)
            return store.delete_prefix(prefix)

    report = evict(Wrapper())
    assert seen == [True]  # the row still existed when its files were removed
    assert (report.evicted, report.kept_after_error) == (1, 1)
    assert playable_row(library.pg, stuck) is not None
    assert playable_row(library.pg, gone) is None


@pytest.mark.db
def test_the_tick_sees_every_projects_rows(library, store) -> None:
    mine, neighbour = library.project(), library.project()
    older = library.row(neighbour, state='ready', size_bytes=600, played_ago_s=6 * HOUR)
    newer = library.row(mine, state='ready', size_bytes=600, played_ago_s=3 * HOUR)
    evict(store)
    assert playable_row(library.pg, older) is None
    assert playable_row(library.pg, newer) is not None
    assert not library.folder(
        neighbour, sql(
            library.pg,
            'SELECT ph.image_id FROM library_videos v JOIN photos ph ON ph.photo_key = v.photo_key '
            'WHERE v.project_id = %s',
            neighbour,
        )[0][0],
        'remux', older,
    ).exists()  # fmt: skip


@pytest.mark.db
def test_more_pages_are_read_until_the_target_is_reached(
    library, store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, 'PAGE_SIZE', 2)
    project = library.project()
    keys = [
        library.row(project, state='ready', size_bytes=100, played_ago_s=(9 - n) * HOUR)
        for n in range(6)
    ]
    report = evict(store, cap=200)  # 600 over 200: down to 180 takes five rows, three pages of two
    assert (report.evicted, report.bytes_after) == (5, 100)
    assert [playable_row(library.pg, key) is None for key in keys] == [True] * 5 + [False]


# --- the reaper of dead preparations ------------------------------------------------------------


def reap(store: RootedStore) -> int:
    return asyncio.run(cache.reap_dead(async_session_factory(), 60, store=store))


@pytest.mark.db
def test_a_dead_preparation_is_failed_job_lost_and_its_folder_removed(library, store) -> None:
    project = library.project()
    job = uuid.uuid4()
    sql(
        library.pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, finished_at, requested_by, scope, max_queue_wait) '
        "VALUES (%s, %s, 'library_video_remux', 'media_remux', 'failed', now(), 'test', '', interval '15 minutes')",
        job,
        project,
    )
    dead = library.row(project, state='preparing', job_id=job, size_bytes=700)
    young = library.row(project, state='preparing', size_bytes=50, age_s=10)
    folder = library.folder_of(project, dead)
    assert reap(store) == 1
    assert not folder.exists()
    row = playable_row(library.pg, dead)
    assert (row['state'], row['failure'], row['bytes']) == ('failed', 'job_lost', 0)
    assert playable_row(library.pg, young)['state'] == 'preparing'


@pytest.mark.db
def test_a_row_without_a_job_past_the_grace_is_reaped_but_a_completed_job_is_not(
    library, store
) -> None:
    project = library.project()
    stray = library.row(project, state='preparing', age_s=120)
    done = uuid.uuid4()
    sql(
        library.pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, finished_at, requested_by, scope, max_queue_wait) '
        "VALUES (%s, %s, 'library_video_remux', 'media_remux', 'completed', now(), 'test', '', interval '15 minutes')",
        done,
        project,
    )
    fine = library.row(project, state='preparing', job_id=done, age_s=600)
    assert reap(store) == 1
    assert playable_row(library.pg, stray)['failure'] == 'job_lost'
    assert playable_row(library.pg, fine)['state'] == 'preparing'


# --- the folders of videos that are gone --------------------------------------------------------


def reap_orphans(store: RootedStore) -> int:
    return asyncio.run(cache.reap_orphans(async_session_factory(), store=store))


@pytest.mark.db
def test_the_folders_of_a_video_that_became_a_live_photo_clip_are_removed(library, store) -> None:
    from src.db.repos.library_files import delete_videos
    from src.db.session import project_tx

    project = library.project()
    clip = library.row(project, state='ready', size_bytes=700)
    kept = library.row(project, state='ready', size_bytes=300)
    clip_folder, kept_folder = library.folder_of(project, clip), library.folder_of(project, kept)
    (clip_video_key, _), _ = library.videos[project]

    async def adopt() -> None:  # what adopt_clips does with the rows of the clip
        async with async_session_factory()() as session, project_tx(session, project):
            await delete_videos(session, [clip_video_key])

    asyncio.run(adopt())
    assert playable_row(library.pg, clip) is None, 'the rows went with the video'
    assert clip_folder.exists(), 'the library worker cannot touch the store'

    assert reap_orphans(store) == 1
    assert not clip_folder.parent.exists(), 'every version of the video is gone'
    assert kept_folder.exists()
    assert reap_orphans(store) == 0


@pytest.mark.db
def test_a_folder_that_is_not_a_video_id_and_another_projects_video_are_left(
    library, store
) -> None:
    mine, other = library.project(), library.project()
    row = library.row(other, state='ready', size_bytes=10)
    stray = store.local_path_for(
        video_keys.videos_root(library.keys[mine]) + '/not-a-video', write=True
    )
    stray.mkdir(parents=True)
    (stray / 'x').write_bytes(b'x')
    moved = library.folder_of(other, row).parent
    # the same folder name under another project's key names no video of that project
    foreign = store.local_path_for(
        video_keys.video_folder(library.keys[mine], uuid.UUID(moved.name)), write=True
    )
    foreign.mkdir(parents=True)
    (foreign / 'y').write_bytes(b'y')

    assert reap_orphans(store) == 1
    assert not foreign.exists()
    assert moved.exists()
    assert stray.exists()


# --- the job and the tick ----------------------------------------------------------------------


@pytest.mark.db
def test_the_job_reaps_then_evicts_with_the_configured_bound(
    library, store, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = library.project()
    stray = library.row(project, state='preparing', age_s=300, size_bytes=900)
    old = library.row(project, state='ready', size_bytes=1024**3 + 1000, played_ago_s=5 * HOUR)
    monkeypatch.setattr(cache_job, 'build_rooted_store', lambda _roots: store)
    monkeypatch.setattr(cache_job, 'storage_root_paths', dict)
    outcome = asyncio.run(
        cache_job.run(FakeJobContext(project, uuid.uuid4(), {'cap_bytes': str(1024**3)}))
    )
    assert playable_row(library.pg, stray)['failure'] == 'job_lost'
    assert playable_row(library.pg, old) is None
    assert outcome == {
        'reaped': 1, 'orphaned': 0, 'evicted': 1, 'kept_after_error': 0,
        'bytes_before': 1024**3 + 1000, 'bytes_after': 0,
    }  # fmt: skip


def test_the_tick_starts_the_deployment_job_with_the_slot_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, ...]] = []

    async def start(project: Any, kind: str, key: str, *, params: Any) -> bool:
        seen.append((project, kind, key, params))
        return True

    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '3')
    monkeypatch.setattr(tick_module, 'start_job_or_busy', start)
    assert asyncio.run(tick_module.tick(now=1200.0)) is True
    asyncio.run(tick_module.tick(now=1799.0))
    asyncio.run(tick_module.tick(now=1800.0))
    cap = {'cap_bytes': str(3 * 1024**3)}
    assert seen == [
        (None, 'library_video_cache', 'video_cache:2', cap),
        (None, 'library_video_cache', 'video_cache:2', cap),
        (None, 'library_video_cache', 'video_cache:3', cap),
    ]


def test_the_cache_job_is_a_deployment_wide_singleton_on_the_remux_queue() -> None:
    from src.config.job_kinds import KINDS
    from src.config.queue import TaskQueues

    kind = KINDS['library_video_cache']
    assert (kind.queue, kind.project_scope) == (TaskQueues.MEDIA_REMUX, 'deployment')
    assert kind.exclusive_group == 'library_video_cache'
    assert kind.maintenance is True
