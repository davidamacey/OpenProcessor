"""The record of an export: the repository, the retention step and the training run's link.

Offline: a fake session records what ``insert_export`` sends, retention runs on a temporary export
folder, and ``start_run`` runs against a fake job service. The real rows are checked by
``tests/db/test_export_members.py``.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy.exc import OperationalError

from src.clients.storage.roots import RootedStore
from src.config import project_context
from src.db.repos import dataset_exports as repo
from src.schemas.curation.exports import ExportRef
from src.services.curation import export_retention as retention
from src.services.training import job_campaigns, jobs, lineage
from src.services.training.job_models import CampaignRunSpec, TrainCampaignSpec, TrainJobSpec
from src.services.training.jobs import ResolvedDataset


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


PROJECT = uuid.uuid4()


# --- the repository -------------------------------------------------------------------------------


_E1 = ResolvedDataset(ExportRef(export_name='e1'), '/exports/e1')


class _RecordingSession:
    """Records every ``execute``: the export insert by its values, a member insert by its keys."""

    def __init__(self) -> None:
        self.exports: list[dict[str, Any]] = []
        self.statements: list[dict[str, Any]] = []

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        if params is None:
            self.exports.append(dict(statement.compile().params))
            return SimpleNamespace(rowcount=1)
        self.statements.append(params)
        return SimpleNamespace(rowcount=len(params['keys']))


async def _insert(session: _RecordingSession, keys: list[int], export_id: uuid.UUID) -> int:
    return await repo.insert_export(
        session,  # type: ignore[arg-type]
        PROJECT,
        export_id,
        kind='yolo',
        class_names=['car', 'bus'],
        manifest_sha256='ab' * 32,
        artifact_prefix='projects/p/exports/20260101T000000Z',
        split_seed=7,
        job_id=None,
        photo_keys=keys,
    )


@pytest.mark.asyncio
async def test_an_export_stores_its_class_names_and_one_member_per_key() -> None:
    session, export_id = _RecordingSession(), uuid.uuid4()
    stored = await _insert(session, [5, 3, 5, 9], export_id)
    [row] = session.exports
    assert (row['id'], row['project_id'], row['kind']) == (export_id, PROJECT, 'yolo')
    assert row['class_names'] == ['car', 'bus']
    assert (row['split_seed'], row['job_id'], row['artifact_prefix']) == (
        7,
        None,
        'projects/p/exports/20260101T000000Z',
    )
    assert stored == 3
    [params] = session.statements
    assert params['keys'] == [3, 5, 9]
    assert (params['export_id'], params['project_id']) == (export_id, PROJECT)


@pytest.mark.asyncio
async def test_member_keys_go_in_batches_of_ten_thousand_never_one_per_photo() -> None:
    session = _RecordingSession()
    await _insert(session, list(range(25_000)), uuid.uuid4())
    assert [len(p['keys']) for p in session.statements] == [10_000, 10_000, 5_000]


@pytest.mark.asyncio
async def test_an_export_with_no_photos_sends_no_member_statement() -> None:
    session = _RecordingSession()
    assert await _insert(session, [], uuid.uuid4()) == 0
    assert session.statements == []


# --- retention ------------------------------------------------------------------------------------


class _Store:
    def __init__(self, root: Path) -> None:
        self.root = root

    def delete_prefix(self, key: str) -> None:
        import shutil

        shutil.rmtree(self.root / key.rsplit('/', 1)[-1])


def _folder(root: Path, name: str, manifest: dict[str, Any] | None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    if manifest is not None:
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


@pytest.fixture
def forgotten(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[uuid.UUID]:
    seen: list[uuid.UUID] = []
    monkeypatch.setattr(retention, 'build_rooted_store', lambda _roots: _Store(tmp_path))
    monkeypatch.setattr(retention, 'storage_root_paths', dict)
    monkeypatch.setattr(retention, 'exports_key', lambda name='': f'exports/{name}')
    monkeypatch.setattr(retention, '_forget_export', seen.append)
    return seen


def test_a_pruned_folder_takes_its_export_row_and_a_pinned_one_keeps_it(
    tmp_path: Path, forgotten: list[uuid.UUID]
) -> None:
    pruned_id, pinned_id, newest_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    pruned = _folder(tmp_path, '20260101T000000Z', {'dataset_export_id': str(pruned_id)})
    pinned = _folder(tmp_path, '20260102T000000Z', {'dataset_export_id': str(pinned_id)})
    _folder(tmp_path, '20260103T000000Z', {'dataset_export_id': str(newest_id)})

    plan = retention.plan_export_prune(tmp_path, keep_last=1, pins={pinned})
    assert plan == [pruned]
    assert retention.apply_export_prune(plan)['removed'] == 1

    assert forgotten == [pruned_id]
    assert pinned.is_dir()


def test_a_folder_with_no_id_in_its_manifest_has_no_row_to_delete(
    tmp_path: Path, forgotten: list[uuid.UUID]
) -> None:
    without_id = _folder(tmp_path, '20260101T000000Z', {'dataset_sha': 'x'})
    without_manifest = _folder(tmp_path, '20260102T000000Z', None)
    result = retention.apply_export_prune([without_id, without_manifest])
    assert result['removed'] == 2
    assert forgotten == []


def test_a_database_error_on_the_row_is_logged_and_the_loop_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forgotten: list[uuid.UUID]
) -> None:
    del forgotten

    def refuse(_export_id: uuid.UUID) -> None:
        raise OperationalError('DELETE', {}, Exception('connection lost'))

    monkeypatch.setattr(retention, '_forget_export', refuse)
    first = _folder(tmp_path, '20260101T000000Z', {'dataset_export_id': str(uuid.uuid4())})
    second = _folder(tmp_path, '20260102T000000Z', {'dataset_export_id': str(uuid.uuid4())})
    assert retention.apply_export_prune([first, second])['removed'] == 2


# --- the run's link to its export -----------------------------------------------------------------


class _Tx:
    async def run_sync(self, function: Any) -> Any:
        return function(None)


@pytest.fixture
def run_link(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[SimpleNamespace]:
    """``start_run`` on its real path with a fake job service; ``manifest`` is what the export says."""
    state = SimpleNamespace(
        identity=lineage.ExportIdentity('ds', 'frozen', 'labels', 'v1'), inserted=[]
    )
    store = RootedStore(
        {
            name: tmp_path / name
            for name in ('projects', 'store', 'source', 'models', 'cache', 'upgrade')
        }
    )

    class _Registry:
        classes = [SimpleNamespace(class_id=0, class_name='car', deprecated=False)]

        def model_dump_json(self, indent: int = 0) -> str:
            del indent
            return '{"classes": []}'

    async def registry() -> _Registry:
        return _Registry()

    async def start_job(
        _session: Any, _kind: str, _project: Any, *, with_rows: Any, **_: Any
    ) -> Any:
        job = SimpleNamespace(id=uuid.uuid4())
        await with_rows(_Tx(), job)
        return SimpleNamespace(job=job)

    monkeypatch.setattr(jobs, 'run_store', lambda: store)
    monkeypatch.setattr(
        jobs,
        'get_curation_config',
        lambda: SimpleNamespace(
            project_slug='p', export_root=tmp_path / 'exports', mlflow_experiment='p'
        ),
    )
    monkeypatch.setattr('src.services.curation.registry_access.current_registry', registry)
    monkeypatch.setattr(lineage, 'read_export_identity', lambda _dir: state.identity)
    monkeypatch.setattr(jobs.job_service, 'start_job', start_job)
    monkeypatch.setattr(jobs.runs_repo, 'insert_run', lambda _s, **kw: state.inserted.append(kw))
    record = SimpleNamespace(id=PROJECT, slug='p', lock_key=11)
    with project_context.bind_project(record):  # type: ignore[arg-type]
        yield state


def _spec(**lineage_shas: str) -> TrainJobSpec:
    return TrainJobSpec(dataset_export_dir='/exports/e1', cuda_visible_devices='0', **lineage_shas)


@pytest.mark.asyncio
async def test_a_run_started_from_an_export_with_an_id_records_it(
    run_link: SimpleNamespace,
) -> None:
    export_id = uuid.uuid4()
    run_link.identity = lineage.ExportIdentity('ds', 'frozen', 'labels', 'v1', export_id)
    await jobs.start_run(None, _spec())  # type: ignore[arg-type]
    [inserted] = run_link.inserted
    assert inserted['dataset_export_id'] == export_id


@pytest.mark.asyncio
async def test_the_id_is_kept_when_the_request_carries_all_three_lineage_shas(
    run_link: SimpleNamespace,
) -> None:
    export_id = uuid.uuid4()
    run_link.identity = lineage.ExportIdentity(None, None, None, None, export_id)
    await jobs.start_run(
        None,  # type: ignore[arg-type]
        _spec(dataset_sha='a', frozen_test_sha='b', test_label_sha='c'),
    )
    [inserted] = run_link.inserted
    assert inserted['dataset_export_id'] == export_id


@pytest.mark.asyncio
async def test_a_manifest_with_no_id_gives_none(run_link: SimpleNamespace) -> None:
    await jobs.start_run(None, _spec())  # type: ignore[arg-type]
    [inserted] = run_link.inserted
    assert inserted['dataset_export_id'] is None


@pytest.mark.asyncio
async def test_every_run_of_a_campaign_records_the_export(run_link: SimpleNamespace) -> None:
    export_id = uuid.uuid4()
    run_link.identity = lineage.ExportIdentity('ds', 'frozen', 'labels', 'v1', export_id)
    campaign = TrainCampaignSpec(
        cuda_visible_devices='0',
        runs=[
            CampaignRunSpec(profile='custom', model_size='n'),
            CampaignRunSpec(profile='custom', model_size='s'),
        ],
    )
    await job_campaigns.write_campaign(None, campaign, _E1)  # type: ignore[arg-type]
    assert [i['dataset_export_id'] for i in run_link.inserted] == [export_id, export_id]
