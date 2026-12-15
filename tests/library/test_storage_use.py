"""The storage bars (lane L-ST, chapter 14): the walk of a store by kind, the snapshot the statistics job
keeps, and the route that serves it without touching a store.

The offline groups run anywhere; the plan test of the two statements is in ``tests/db/test_video_plans.py``
(``db``, run at the stage 2 wave).
"""

from __future__ import annotations

import datetime as dt
import os
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.clients.storage.roots import RootedStore
from src.config.storage import S3StoreSettings, StorageRootPaths
from src.db.repos import library_statistics as stats_repo, library_storage_use as repo
from src.domain import video_words
from src.schemas.curation.library_storage import StorageUse
from src.services.library import statistics, storage_use
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from pathlib import Path

PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')
PROJECT_KEY = 7
DERIVED = f'projects/{PROJECT_KEY}/derived'


def _file(root: Path, relative: str, size: int) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)


@pytest.fixture
def store_tree(tmp_path: Path) -> Path:
    """A store of known sizes: thumbs 300, video 5,000 (one prepared folder and its stills), exports 40,
    crops 7 (a folder with no bar), and another project's thumbs that must not be counted."""
    store = tmp_path / 'store'
    _file(store, f'{DERIVED}/thumbs/aa/one.jpg', 100)
    _file(store, f'{DERIVED}/thumbs/bb/two.jpg', 200)
    _file(store, f'{DERIVED}/video/v1/remux-1/remux.mp4', 4_000)
    _file(store, f'{DERIVED}/video/v1/stills/000000000.jpg', 1_000)
    _file(store, f'{DERIVED}/exports/library_zip/a.zip', 40)
    _file(store, f'{DERIVED}/crops/c1/box.jpg', 7)
    _file(store, 'projects/8/derived/thumbs/zz/other.jpg', 99_999)
    return store


def _rooted(store: Path) -> RootedStore:
    return RootedStore({'store': store})


def _paths(tmp_path: Path, store: Path | None, **extra: Any) -> StorageRootPaths:
    return StorageRootPaths(
        source_roots=extra.pop('source_roots', {}),
        projects=tmp_path / 'p',
        models=tmp_path / 'm',
        staging=tmp_path / 's',
        upgrade=tmp_path / 'u',
        bakeoff_results=tmp_path / 'b',
        pytorch_models=tmp_path / 'pm',
        store=store,
        **extra,
    )


class _Clock:
    """A clock that moves one second each time it is read."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


# --- step 1: the walk by kind ----------------------------------------------------------------------


def test_a_tree_is_summed_by_its_files_and_a_symlink_is_not_followed(tmp_path: Path) -> None:
    _file(tmp_path, 'a/one', 10)
    _file(tmp_path, 'a/b/two', 20)
    (tmp_path / 'link').symlink_to(tmp_path / 'a')
    assert storage_use.tree_bytes(tmp_path, float('inf'), _Clock()) == 30


def test_a_missing_folder_is_zero_bytes(tmp_path: Path) -> None:
    assert storage_use.tree_bytes(tmp_path / 'nothing', float('inf'), _Clock()) == 0


def test_a_walk_past_its_deadline_gives_no_figure_instead_of_a_partial_one(tmp_path: Path) -> None:
    _file(tmp_path, 'a/b/c/deep', 10)
    assert storage_use.tree_bytes(tmp_path, 2.0, _Clock()) is None


def test_the_derived_folders_of_the_project_are_walked_by_kind(
    tmp_path: Path, store_tree: Path
) -> None:
    derived, resume = storage_use.walk_derived(
        _rooted(store_tree), PROJECT_KEY, {}, None, float('inf'), _Clock()
    )
    assert derived == {'crops': 7, 'exports': 40, 'thumbs': 300, 'video': 5_000}
    assert resume is None


def test_a_walk_that_runs_out_of_time_keeps_the_old_figure_and_resumes_at_that_folder(
    store_tree: Path,
) -> None:
    previous = {'crops': 1, 'exports': 2, 'thumbs': 3, 'video': 4}
    # a clock that reads 1, 2, 3, ...: the deadline of 4 allows the first two folders
    derived, resume = storage_use.walk_derived(
        _rooted(store_tree), PROJECT_KEY, previous, None, 4.0, _Clock()
    )
    assert resume is not None
    assert derived[resume] == previous[resume]
    assert derived != previous

    again, done = storage_use.walk_derived(
        _rooted(store_tree), PROJECT_KEY, derived, resume, float('inf'), _Clock()
    )
    assert done is None
    assert again == {'crops': 7, 'exports': 40, 'thumbs': 300, 'video': 5_000}


def test_a_folder_that_is_gone_leaves_the_figures(store_tree: Path) -> None:
    derived, _ = storage_use.walk_derived(
        _rooted(store_tree), PROJECT_KEY, {'old': 9, 'thumbs': 1}, None, float('inf'), _Clock()
    )
    assert 'old' not in derived


def test_a_bucket_root_is_measured_from_its_listing_and_its_free_space_is_not_known(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Bucket:
        def remote(self, root: str) -> bool:
            return root == 'store'

        def list_folders(self, prefix: str) -> list[str]:
            return ['thumbs']

        def tree_size(self, prefix: str) -> int:
            assert prefix == f'store/{DERIVED}/thumbs'
            return 123

    settings = S3StoreSettings('b', None, 'us-east-1', None, None, tmp_path)
    paths = _paths(tmp_path, None, s3=settings)
    rows = [repo.OriginalBytes('store', '', 'photos', 50)]
    body = storage_use.measure(
        storage_use.Inputs(rows, {}, PROJECT_KEY),
        cast('RootedStore', Bucket()),
        paths,
        budget_s=100,
        clock=_Clock(),
    )
    (root,) = body['roots']
    assert root['kind'] == 'bucket'
    assert root['free_bytes'] is None
    assert root['derived'] == {'thumbs': 123}
    assert root['originals'] == {'photos': 50}


def test_the_originals_are_split_by_root_and_kind() -> None:
    rows = [
        repo.OriginalBytes('store', '', 'photos', 100),
        repo.OriginalBytes('store', '', 'videos', 900),
        repo.OriginalBytes('store', '', 'live_clips', 30),
        repo.OriginalBytes('source', 'camera', 'photos', 5),
        repo.OriginalBytes('incoming', '', 'photos', 77),
    ]
    assert storage_use.originals_by_root(rows) == {
        'store': {'photos': 100, 'videos': 900, 'live_clips': 30},
        'folder:camera': {'photos': 5},
    }


def test_measure_gives_the_store_and_each_watched_folder_with_its_free_space(
    tmp_path: Path, store_tree: Path
) -> None:
    folder = tmp_path / 'camera'
    folder.mkdir()
    rows = [
        repo.OriginalBytes('store', '', 'photos', 100),
        repo.OriginalBytes('source', 'camera', 'videos', 5),
    ]
    paths = _paths(tmp_path, store_tree, source_roots={'camera': folder})
    body = storage_use.measure(
        storage_use.Inputs(rows, {}, PROJECT_KEY),
        _rooted(store_tree),
        paths,
        budget_s=100,
        clock=_Clock(),
    )
    by_id = {r['root_id']: r for r in body['roots']}
    assert set(by_id) == {'store', 'folder:camera'}
    assert by_id['store']['derived']['thumbs'] == 300
    assert by_id['store']['free_bytes'] > 0
    assert by_id['folder:camera']['free_bytes'] > 0
    assert by_id['folder:camera']['originals'] == {'videos': 5}
    assert body['resume_from'] is None


def test_a_snapshot_made_before_the_resume_point_is_read_back_for_the_next_walk() -> None:
    body = {
        'storage': {
            'roots': [{'root_id': 'store', 'derived': {'thumbs': 9}}],
            'resume_from': 'video',
        }
    }
    assert storage_use.previous_walk(body) == ({'thumbs': 9}, 'video')
    assert storage_use.previous_walk({}) == ({}, None)
    assert storage_use.previous_walk(None) == ({}, None)


# --- step 1: the statistics job keeps it ------------------------------------------------------------


def test_the_statistics_figures_do_not_carry_the_storage_part() -> None:
    body = {'n_photos': 1, 'storage': {'roots': []}, 'days': []}
    assert 'storage' not in statistics.figures_of(body)
    assert statistics.figures_of(body)['n_photos'] == 1


@pytest.mark.asyncio
async def test_the_job_walks_outside_a_session_and_writes_the_storage_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: dict[str, Any] = {}
    events: list[str] = []

    class Session:
        async def __aenter__(self) -> Session:
            events.append('open')
            return self

        async def __aexit__(self, *_: object) -> None:
            events.append('close')

    class Ctx:
        def session(self) -> Session:
            return Session()

    class Bound:
        async def __aenter__(self) -> uuid.UUID:
            return PROJECT

        async def __aexit__(self, *_: object) -> None: ...

    async def compute(*_: Any) -> dict[str, Any]:
        return {'n_photos': 3, 'n_videos': 1}

    async def inputs(*_: Any) -> storage_use.Inputs:
        return storage_use.Inputs([], {}, PROJECT_KEY)

    def measure(given: storage_use.Inputs, *_: Any, **__: Any) -> dict[str, Any]:
        events.append('walk')
        return {'roots': [], 'resume_from': None}

    async def write(_s: Any, project: uuid.UUID, body: dict[str, Any]) -> None:
        written.update(body)

    monkeypatch.setattr(statistics, 'bound_job_project', lambda _ctx: Bound())
    monkeypatch.setattr(statistics, 'compute', compute)
    monkeypatch.setattr(statistics.storage_use, 'read_inputs', inputs)
    monkeypatch.setattr(statistics.storage_use, 'measure', measure)
    monkeypatch.setattr(statistics.storage_use, 'open_store', lambda: (object(), object()))
    monkeypatch.setattr(stats_repo, 'write_snapshot', write)
    result = await statistics.run_statistics_job(fake_job_context(Ctx()))
    assert written['storage'] == {'roots': [], 'resume_from': None}
    assert result == {'n_photos': 3, 'n_videos': 1}
    # the walk runs between two sessions, never inside one
    assert events == ['open', 'close', 'walk', 'open', 'close']


# --- step 2: what the route serves ---------------------------------------------------------------


def _snapshot_body() -> dict[str, Any]:
    return {
        'n_photos': 0,
        'storage': {
            'roots': [
                {
                    'root_id': 'store',
                    'kind': 'local',
                    'originals': {'photos': 600, 'videos': 3_000, 'live_clips': 0},
                    'derived': {'thumbs': 300, 'video': 700, 'crops': 100, 'exports': 0},
                    'free_bytes': 2_000_000,
                },
                {
                    'root_id': 'folder:camera',
                    'kind': 'local',
                    'originals': {'photos': 5_000},
                    'derived': {},
                    'free_bytes': 9_000,
                },
                {
                    'root_id': 'bucket',
                    'kind': 'bucket',
                    'originals': {'photos': 10},
                    'derived': {},
                    'free_bytes': None,
                },
            ],
            'resume_from': None,
        },
    }


AT = dt.datetime(2026, 12, 1, 3, 10, tzinfo=dt.UTC)


def test_the_bars_are_the_kinds_with_bytes_largest_first_with_served_labels() -> None:
    served = storage_use.serve(_snapshot_body(), AT, show_free=True)
    store = served.roots[0]
    assert [b.kind for b in store.bars] == ['videos', 'prepared_videos', 'photos', 'thumbnails']
    assert [b.label for b in store.bars] == [
        video_words.STORAGE_KIND_WORDS[k]
        for k in ('videos', 'prepared_videos', 'photos', 'thumbnails')
    ]
    assert [b.size_bytes for b in store.bars] == [3_000, 700, 600, 300]
    # crops have no bar but are used space: 3000 + 600 + 300 + 700 + 100
    assert store.used_bytes == 4_700
    assert store.bars[0].share == pytest.approx(3_000 / 4_700, abs=1e-4)
    assert store.bars[0].size_words == '3.0 KB'
    assert served.snapshot_at == '2026-12-01T03:10:00Z'
    assert served.note == ''


def test_an_admin_sees_the_free_space_of_a_disk_and_a_bucket_says_it_is_not_known() -> None:
    served = storage_use.serve(_snapshot_body(), AT, show_free=True)
    store, folder, bucket = served.roots
    assert store.free_bytes == 2_000_000
    assert store.free_words == '2.0 MB free'
    assert store.kind_words == video_words.STORAGE_ROOT_WORDS['local']
    assert folder.free_bytes == 9_000
    assert bucket.free_bytes is None
    assert bucket.free_words == video_words.STORAGE_FREE_WORDS['bucket']
    assert bucket.kind_words == video_words.STORAGE_ROOT_WORDS['bucket']


def test_everyone_else_gets_no_free_space_and_the_served_not_shown_word() -> None:
    served = storage_use.serve(_snapshot_body(), AT, show_free=False)
    for root in served.roots:
        assert root.free_bytes is None
    assert served.roots[0].free_words == video_words.STORAGE_FREE_WORDS['not_shown']
    assert served.roots[2].free_words == video_words.STORAGE_FREE_WORDS['bucket']
    assert '2000000' not in served.model_dump_json()


def test_a_root_is_labelled_in_words_and_never_by_a_host_path() -> None:
    served = storage_use.serve(_snapshot_body(), AT, show_free=True)
    assert served.roots[0].label == video_words.STORAGE_STORE_LABEL
    assert served.roots[1].label == video_words.STORAGE_FOLDER_LABEL.format(name='camera')


def test_before_the_first_snapshot_the_route_serves_no_bars_and_the_served_note() -> None:
    for body in (None, {'n_photos': 1}):
        served = storage_use.serve(body, None, show_free=True)
        assert served.roots == []
        assert served.snapshot_at is None
        assert served.note == video_words.STORAGE_NOT_COUNTED_WORDS


@pytest.mark.asyncio
async def test_the_route_reads_the_snapshot_only_and_never_a_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Tx:
        def __init__(self, *_: Any) -> None: ...

        async def __aenter__(self) -> None: ...

        async def __aexit__(self, *_: object) -> None: ...

    async def read(*_: Any) -> stats_repo.Snapshot:
        return stats_repo.Snapshot(AT, _snapshot_body())

    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError('a request reached a store')

    monkeypatch.setattr(storage_use, 'project_tx', Tx)
    monkeypatch.setattr(stats_repo, 'read_snapshot', read)
    monkeypatch.setattr(storage_use, 'open_store', refuse)
    monkeypatch.setattr(storage_use, 'measure', refuse)
    monkeypatch.setattr(os, 'statvfs', refuse)
    served = await storage_use.get_storage(fake_session(), PROJECT, show_free=True)
    assert isinstance(served, StorageUse)
    assert len(served.roots) == 3


def test_the_storage_route_is_a_get_of_the_library_that_serves_storage_use() -> None:
    from _route_helpers import api_routes

    from src.main import app

    (route,) = [
        r for r in api_routes(app) if r.path == '/curation/projects/{project}/library/storage'
    ]
    assert route.methods == {'GET'}
    assert route.response_model is StorageUse
