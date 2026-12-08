"""The ``train`` handler with a fake fit: progress per epoch, cancel at a boundary, failure text.

The fit (Ultralytics) is replaced by a function that moves the same ``StatusState`` the epoch
callbacks move; everything around it (spec parsing, progress, the run log, the manifest, the
artifacts, the campaign hook) is the real handler.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import threading
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import celery_tasks
import job_spec
import pytest
from fixtures.fake_bucket import files_under, rooted_bucket_store

from src.clients.storage.roots import RootedStore
from src.db.repos.training_runs import RunRow
from src.tasks.runtime import gpu_app
from tests.tasks.test_gpu_app_inventory import fake_nvml


EPOCHS = 3


class FakeSession:
    async def run_sync(self, fn: Any) -> Any:
        return fn(None)


class FakeCtx:
    def __init__(self, job_id: uuid.UUID) -> None:
        self.job_id = job_id
        self.progress_calls: list[tuple[int, int | None, str | None]] = []
        self.cancel = threading.Event()
        self._recorded = threading.Condition()

    def wait_for_progress(self, epoch: int, timeout: float = 30) -> bool:
        """Block (the fit thread) until the handler has published ``epoch`` or later."""
        with self._recorded:
            return self._recorded.wait_for(
                lambda: any(done >= epoch for done, _t, _s in self.progress_calls), timeout
            )

    def cancelled(self) -> bool:
        return self.cancel.is_set()

    async def progress(self, done, total=None, stage=None, counters=None, *, force=False) -> None:
        del counters, force
        with self._recorded:
            self.progress_calls.append((done, total, stage))
            self._recorded.notify_all()

    @asynccontextmanager
    async def session(self):
        yield FakeSession()


@pytest.fixture
def world(tmp_path, monkeypatch):
    export = tmp_path / 'exports' / 'e1'
    export.mkdir(parents=True)
    store = RootedStore(
        {n: tmp_path / n for n in ('projects', 'source', 'models', 'cache', 'upgrade')}
    )
    monkeypatch.setattr(celery_tasks, 'build_rooted_store', lambda _paths: store)
    monkeypatch.setattr(celery_tasks, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(celery_tasks, 'POLL_INTERVAL_S', 0.02)
    monkeypatch.setattr(job_spec, 'TMP_ROOT', tmp_path / 'scratch')

    job_id = uuid.uuid4()
    run = RunRow(
        job_id=job_id,
        project_id=uuid.uuid4(),
        spec={
            'model_family': 'yolo26',
            'model_size': 'n',
            'profile': 'probe',
            'dataset_export_dir': str(export),
            'project_export_root': str(tmp_path / 'exports'),
            'hyperparameters': {'epochs': EPOCHS},
        },
        class_names=['a', 'b'],
        family='yolo26',
        base_model='yolo26n',
        artifact_prefix=f'projects/p1/training/{job_id}',
        manifest=None,
        mlflow_run_id=None,
        gpu_uuids=[],
        status='running',
        params={},
        progress={},
        error_code=None,
        error_message=None,
        created_at=dt.datetime.now(dt.UTC),
        started_at=None,
        finished_at=None,
        heartbeat_at=None,
    )
    stored: dict[str, Any] = {}

    class FakeRepo:
        @staticmethod
        def get(_s, _job_id):
            return run

        @staticmethod
        def set_manifest(_s, _job_id, manifest, mlflow_run_id):
            stored.update(manifest=manifest, mlflow_run_id=mlflow_run_id)

    held: dict[str, Any] = {'reserved': [], 'released': 0, 'while_fitting': None}

    class FakeReservations:
        @staticmethod
        def reserve(_s, _job_id, cards):
            held['reserved'] = [c.gpu_uuid for c in cards]

        @staticmethod
        def release(_s, _job_id):
            held['released'] += 1

    FakeRepo.set_gpu_uuids = staticmethod(lambda _s, _job_id, uuids: stored.update(gpu=uuids))  # type: ignore[attr-defined]
    monkeypatch.setattr(celery_tasks, 'runs_repo', FakeRepo)
    monkeypatch.setattr(celery_tasks, 'reservations', FakeReservations)
    stored['held'] = held
    monkeypatch.setattr(celery_tasks, 'maybe_handle_campaign', _no_campaign)
    ctx = FakeCtx(job_id)
    return ctx, store, run, stored


async def _no_campaign(*_args: Any) -> None:
    return None


def _fake_fit(
    *,
    fail_at: int | None = None,
    epoch_s: float = 0.05,
    hold_at: Any = None,
    publish_to: FakeCtx | None = None,
):
    """``hold_at = (epoch, on_hold)``: after that epoch, ``on_hold()`` runs and the fit waits until
    the handler has relayed the cancel into ``state``. ``publish_to``: each epoch waits until the
    handler has published it. Neither depends on how fast a loaded host polls."""

    def fit(spec, state) -> None:
        print('[fit] start')
        with state.lock:
            state.state = 'running'
            state.total_epochs = EPOCHS
        import time

        for epoch in range(1, EPOCHS + 1):
            time.sleep(epoch_s)
            if fail_at == epoch:
                raise RuntimeError('CUDA exploded')
            with state.lock:
                state.current_epoch = epoch
                state.last_epoch_metric = {'epoch': epoch, 'map50': 0.1 * epoch}
            if publish_to is not None:
                assert publish_to.wait_for_progress(epoch), f'epoch {epoch} was never published'
            if hold_at is not None and hold_at[0] == epoch:
                hold_at[1]()
                assert state.cancel_requested.wait(timeout=30), 'the cancel was never relayed'
            if state.cancel_requested.is_set():
                with state.lock:
                    state.state = 'cancelled'
                return
        with state.lock:
            state.state = 'finished'
            state.eval = {'map50': 0.3}

    return fit


def test_a_fake_fit_completes_with_progress_per_epoch(world, monkeypatch) -> None:
    ctx, store, run, stored = world
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(publish_to=ctx))

    result = asyncio.run(celery_tasks.train(ctx))

    assert result['state'] == 'finished'
    epochs = [done for done, _total, _stage in ctx.progress_calls]
    assert max(epochs) == EPOCHS
    assert epochs == sorted(epochs)  # never goes backwards
    assert {1, 2}.issubset(set(epochs))  # reported while running, not only at the end
    assert stored['manifest']['results']['eval'] == {'map50': 0.3}
    log = store.open_read(f'{run.artifact_prefix}/run.log').read().decode()
    assert '[fit] start' in log


def test_a_cancel_stops_at_an_epoch_boundary_and_the_handler_returns(world, monkeypatch) -> None:
    ctx, _store, _run, stored = world
    # The cancel arrives after epoch 1; the fit stops at that epoch's boundary.
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(hold_at=(1, ctx.cancel.set)))

    result = asyncio.run(celery_tasks.train(ctx))

    assert result['state'] == 'cancelled'
    assert max(done for done, _t, _s in ctx.progress_calls) == 1
    assert stored['manifest']['results']['final_state'] == 'cancelled'


def test_an_exception_fails_the_job_with_its_message_and_keeps_the_log(world, monkeypatch) -> None:
    ctx, store, run, stored = world
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(fail_at=2))

    with pytest.raises(RuntimeError, match='CUDA exploded'):
        asyncio.run(celery_tasks.train(ctx))

    log = store.open_read(f'{run.artifact_prefix}/run.log').read().decode()
    assert 'FAILED: CUDA exploded' in log
    assert stored['manifest']['results']['final_state'] == 'failed'


def _container_sees(monkeypatch, *uuids: str) -> None:
    """NVML in this container shows exactly ``uuids``, at positions 0..n-1."""
    monkeypatch.setattr(gpu_app, '_import_pynvml', lambda: fake_nvml(uuids))


def test_the_cards_are_held_by_uuid_during_the_fit_and_released_after_it(
    world, monkeypatch
) -> None:
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '2'
    monkeypatch.setenv('OP_TRAIN_GPU_ORDER', '0,2')  # host card 2 is position 1 in this container
    _container_sees(monkeypatch, 'GPU-host0', 'GPU-host2')
    seen: dict[str, Any] = {}
    base_fit = _fake_fit()

    def fit(spec, state) -> None:
        seen['reserved_during_fit'] = list(stored['held']['reserved'])
        seen['released_during_fit'] = stored['held']['released']
        base_fit(spec, state)

    monkeypatch.setattr(celery_tasks, 'run_fit', fit)

    asyncio.run(celery_tasks.train(ctx))

    assert seen == {'reserved_during_fit': ['GPU-host2'], 'released_during_fit': 0}
    assert stored['gpu'] == ['GPU-host2']
    assert stored['held']['released'] == 1


def test_a_card_shared_with_other_containers_is_reserved_from_what_nvml_shows(
    world, monkeypatch
) -> None:
    """The trainer, the jobs worker, the API and Triton share GPU 0, and the ``gpu_devices`` row
    carries the host of whichever wrote it last; the reservation must not depend on it."""
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '0'
    _container_sees(monkeypatch, 'GPU-shared')
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())

    asyncio.run(celery_tasks.train(ctx))

    assert stored['held']['reserved'] == ['GPU-shared']
    assert stored['gpu'] == ['GPU-shared']


def test_a_swapped_numbering_still_reserves_the_named_host_card(world, monkeypatch) -> None:
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '0'
    monkeypatch.setenv('OP_TRAIN_GPU_ORDER', '2,0')  # host card 0 is position 1 here
    _container_sees(monkeypatch, 'GPU-host2', 'GPU-host0')
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())

    asyncio.run(celery_tasks.train(ctx))

    assert stored['held']['reserved'] == ['GPU-host0']


def test_a_position_nvml_does_not_show_fails_the_run_naming_what_it_sees(
    world, monkeypatch
) -> None:
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '1'
    _container_sees(monkeypatch, 'GPU-only')  # position 1 is not visible here
    fitted = []
    monkeypatch.setattr(celery_tasks, 'run_fit', lambda *_a: fitted.append(True))

    with pytest.raises(LookupError, match=r'positions \[1\].*NVML sees positions \[0\]'):
        asyncio.run(celery_tasks.train(ctx))

    assert fitted == []
    assert stored['held']['reserved'] == []
    assert stored['manifest']['results']['final_state'] == 'failed'


def test_the_cards_are_released_when_the_fit_fails(world, monkeypatch) -> None:
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '0'
    _container_sees(monkeypatch, 'GPU-0')
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(fail_at=1))

    with pytest.raises(RuntimeError, match='CUDA exploded'):
        asyncio.run(celery_tasks.train(ctx))

    assert stored['held']['released'] == 1


def test_a_card_the_container_is_not_attached_to_fails_the_run_before_the_fit(
    world, monkeypatch
) -> None:
    ctx, _store, run, stored = world
    run.spec['cuda_visible_devices'] = '1'
    monkeypatch.setenv('OP_TRAIN_GPU_ORDER', '0,2')
    fitted = []
    monkeypatch.setattr(celery_tasks, 'run_fit', lambda *_a: fitted.append(True))

    with pytest.raises(ValueError, match='not attached'):
        asyncio.run(celery_tasks.train(ctx))

    assert fitted == []
    assert stored['manifest']['results']['final_state'] == 'failed'


# =============================================================================
# the store is a bucket: the export is downloaded into a folder the run owns
# =============================================================================

BUCKET_EXPORT = 'projects/1/derived/exports/e1'


@pytest.fixture
def bucket_world(world, monkeypatch, tmp_path):
    ctx, _local_store, run, stored = world
    scratch = tmp_path / 'bucket-scratch'
    rooted, client = rooted_bucket_store(monkeypatch, scratch)
    monkeypatch.setattr(celery_tasks, 'build_rooted_store', lambda _paths: rooted)
    logical_root = scratch / 'projects' / '1' / 'exports'
    # data.yaml names the folder the export was built in, which is gone once it was uploaded.
    client.put(
        f'{BUCKET_EXPORT}/data.yaml', f'path: {logical_root / "e1"}\ntrain: images/train\n'.encode()
    )
    client.put(f'{BUCKET_EXPORT}/manifest.json', b'{}')
    client.put(f'{BUCKET_EXPORT}/labels/train/a.txt', b'0 0.5 0.5 0.2 0.2\n')
    client.put(f'{BUCKET_EXPORT}/images/train/a.jpg', b'jpeg')
    bucket_run = dataclasses.replace(
        run,
        artifact_prefix=f'store/projects/1/derived/training/{ctx.job_id}',
        spec={
            **run.spec,
            'dataset_export_dir': str(logical_root / 'e1'),
            'project_export_root': str(logical_root),
        },
    )
    monkeypatch.setattr(celery_tasks.runs_repo, 'get', staticmethod(lambda _s, _id: bucket_run))
    return SimpleNamespace(
        ctx=ctx,
        client=client,
        run=bucket_run,
        scratch=scratch,
        stored=stored,
        folder=scratch / 'jobs' / str(ctx.job_id),
    )


def test_the_fit_sees_the_downloaded_export_and_the_record_keeps_the_logical_path(
    bucket_world, monkeypatch
) -> None:
    seen: dict[str, Any] = {}
    base_fit = _fake_fit()

    def fit(spec, state) -> None:
        folder = spec.dataset_export_dir
        seen['dir'] = folder
        seen['pictures'] = (folder / 'images' / 'train' / 'a.jpg').read_bytes()
        seen['data_yaml'] = (folder / 'data.yaml').read_text()
        seen['export_root'] = spec.project_export_root
        base_fit(spec, state)

    monkeypatch.setattr(celery_tasks, 'run_fit', fit)
    logical = bucket_world.run.spec['dataset_export_dir']

    result = asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert result['state'] == 'finished'
    assert str(seen['dir']).startswith(str(bucket_world.folder))
    assert str(seen['dir']) != logical
    assert seen['pictures'] == b'jpeg'  # a training run downloads the pictures too
    assert f'path: {seen["dir"]}' in seen['data_yaml']  # not the folder the export was built in
    assert 'train: images/train' in seen['data_yaml']
    assert bucket_world.run.spec['dataset_export_dir'] == logical


def test_the_folder_is_removed_after_success_and_the_log_is_in_the_bucket(
    bucket_world, monkeypatch
) -> None:
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())

    asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert not bucket_world.folder.exists()
    assert files_under(bucket_world.scratch) == []
    log_key = f'projects/1/derived/training/{bucket_world.ctx.job_id}/run.log'
    assert b'[fit] start' in bucket_world.client.objects[log_key]


def test_the_folder_is_removed_after_a_failure(bucket_world, monkeypatch) -> None:
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(fail_at=2))

    with pytest.raises(RuntimeError, match='CUDA exploded'):
        asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert not bucket_world.folder.exists()
    assert files_under(bucket_world.scratch) == []


def test_a_download_that_does_not_fit_the_scratch_volume_is_refused_before_it_starts(
    bucket_world, monkeypatch
) -> None:
    from collections import namedtuple

    from src.clients.storage import scratch as scratch_module

    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(scratch_module.shutil, 'disk_usage', lambda _p: usage(100, 100, 1))
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())

    with pytest.raises(scratch_module.ScratchSpaceError, match='not enough free space'):
        asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert bucket_world.client.downloads == []
    assert files_under(bucket_world.scratch) == []


def test_the_folder_is_removed_after_a_cancel(bucket_world, monkeypatch) -> None:
    ctx = bucket_world.ctx
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit(hold_at=(1, ctx.cancel.set)))

    result = asyncio.run(celery_tasks.train(ctx))

    assert result['state'] == 'cancelled'
    assert not bucket_world.folder.exists()


def test_a_run_never_downloads_an_export_outside_its_projects_exports(
    bucket_world, monkeypatch
) -> None:
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())
    other = bucket_world.scratch / 'projects' / '2' / 'exports' / 'e1'
    bucket_world.run.spec['dataset_export_dir'] = str(other)

    with pytest.raises(job_spec.ExportOutsideProjectError):
        asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert bucket_world.client.downloads == []
    assert not bucket_world.folder.exists()


def test_an_export_the_bucket_no_longer_holds_fails_the_run_and_leaves_no_folder(
    bucket_world, monkeypatch
) -> None:
    monkeypatch.setattr(celery_tasks, 'run_fit', _fake_fit())
    bucket_world.client.objects.clear()

    with pytest.raises(FileNotFoundError, match='no objects'):
        asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert not bucket_world.folder.exists()


def test_a_folder_a_killed_run_left_is_cleared_by_the_next_run_of_the_same_job(
    bucket_world, monkeypatch
) -> None:
    stale = bucket_world.folder / 'export' / 'images' / 'train'
    stale.mkdir(parents=True)
    (stale / 'left-over.jpg').write_bytes(b'old')
    seen: dict[str, Any] = {}
    base_fit = _fake_fit()

    def fit(spec, state) -> None:
        seen['left_over'] = (
            spec.dataset_export_dir / 'images' / 'train' / 'left-over.jpg'
        ).exists()
        base_fit(spec, state)

    monkeypatch.setattr(celery_tasks, 'run_fit', fit)

    asyncio.run(celery_tasks.train(bucket_world.ctx))

    assert seen == {'left_over': False}
    assert not bucket_world.folder.exists()
