"""Upload and export start a ``model_export`` job: one row, one message, one job per model name.

The kind is exclusive per Triton model name (02b section 2.1), so a second start of the same name
while one is active answers 409 ``job_busy``; a missing ``gpu_export`` consumer answers 503.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _full_app import full_app
from fastapi.testclient import TestClient
from fixtures.job_rows import sql

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.services.models import model_export_jobs as jobs
from src.services.models.model_export import StagedUpload


async def start(name: str, *, new_version: bool = True):
    return await jobs.start_export(
        served_name=name,
        source_file=Path(f'/app/pytorch_models/{name}.pt'),
        max_batch=16,
        auto_load=False,
        new_version=new_version,
    )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'job_env', 'wakes', 'producer')
class TestStartInTheDatabase:
    @pytest.mark.asyncio
    async def test_one_job_one_message_one_model_version(self, pg, producer) -> None:
        result = await start('onejobonemessage')
        assert result.created
        assert producer.sent() == [str(result.job.id)]
        [(kind, queue, project, scope, group)] = sql(
            pg,
            'SELECT kind, queue, project_id, scope, exclusive_group FROM jobs WHERE id = %s',
            result.job.id,
        )
        assert (kind, queue, project, scope, group) == (
            'model_export',
            'gpu_export',
            None,
            'onejobonemessage',
            'model_export',
        )
        rows = sql(pg, "SELECT version, origin, labels FROM models WHERE name = 'onejobonemessage'")
        assert rows == [(1, 'uploaded', [])], 'the labels come from the job'
        assert 'formats' not in result.job.params
        assert not {'head_kind', 'num_classes', 'class_names'} & set(result.job.params)

    @pytest.mark.asyncio
    async def test_an_upload_keeps_its_staged_path_for_the_job_and_places_nothing(
        self, tmp_path: Path
    ) -> None:
        staged_path = tmp_path / '.upload-x.pt'
        staged_path.write_bytes(b'x')
        final = tmp_path / 'anuploadstaged.pt'
        started = await jobs.start_export(
            served_name='anuploadstaged',
            source_file=final,
            max_batch=16,
            auto_load=False,
            new_version=True,
            staged=StagedUpload(staged_path, final),
        )
        assert started.job.params['staged_file'] == str(staged_path)
        assert staged_path.is_file()
        assert not final.exists(), 'the job places it after the conversion was verified'

    @pytest.mark.asyncio
    async def test_the_upload_row_holds_the_purpose_and_the_digest(self, pg) -> None:
        await jobs.start_export(
            served_name='purposekept',
            source_file=Path('/app/pytorch_models/purposekept.pt'),
            max_batch=16,
            auto_load=False,
            new_version=True,
            purpose='find wheels',
            source_sha256='a' * 64,
        )
        rows = sql(pg, "SELECT purpose, source_sha256 FROM models WHERE name = 'purposekept'")
        assert rows == [('find wheels', 'a' * 64)]

    @pytest.mark.asyncio
    async def test_a_status_after_the_run_carries_the_labels_the_job_read(self, pg) -> None:
        started = await start('thelabelsfromjob')
        sql(  # a job runs before it completes: the state machine refuses queued -> completed
            pg,
            "UPDATE jobs SET status = 'running', owner = 'w:1', "
            "lease_expires_at = now() + interval '2 minutes' WHERE id = %s",
            started.job.id,
        )
        sql(
            pg,
            "UPDATE jobs SET status = 'completed', finished_at = now(), owner = NULL, "
            'lease_expires_at = NULL, '
            'result = \'{"num_classes": 2, "class_names": ["car", "bus"]}\' '
            'WHERE id = %s',
            started.job.id,
        )
        task = await jobs.get_export_task(str(started.job.id))
        assert task is not None
        assert (task.num_classes, task.class_names) == (2, ['car', 'bus'])

    @pytest.mark.asyncio
    async def test_a_second_export_of_the_same_name_while_active_is_409(self, pg, producer) -> None:
        first = await start('asecondexportoft')
        with pytest.raises(RequestRejectedError) as busy:
            await start('asecondexportoft')
        assert busy.value.status_code == 409
        assert busy.value.detail['error'] == 'job_busy'
        assert busy.value.detail['active_job_id'] == str(first.job.id)
        assert len(producer.sent()) == 1
        assert sql(pg, "SELECT count(*) FROM models WHERE name = 'asecondexportoft'") == [(1,)]
        other = await start('asecondexportoft2')
        assert other.created

    @pytest.mark.asyncio
    async def test_the_route_check_refuses_while_the_name_is_being_built(self) -> None:
        async with async_session_factory()() as session:
            await jobs.ensure_not_building(session, 'theroutecheckrefu')
        await start('theroutecheckrefu')
        async with async_session_factory()() as session:
            with pytest.raises(RequestRejectedError) as busy:
                await jobs.ensure_not_building(session, 'theroutecheckrefu')
        assert busy.value.status_code == 409

    @pytest.mark.asyncio
    async def test_a_re_export_reuses_the_version_and_an_upload_adds_one(self, pg) -> None:
        first = await start('areexportreusest')
        sql(
            pg,
            "UPDATE jobs SET status = 'cancelled', finished_at = now() WHERE id = %s",
            first.job.id,
        )
        await start('areexportreusest', new_version=False)
        assert sql(pg, "SELECT version FROM models WHERE name = 'areexportreusest'") == [(1,)]
        [(job_id,)] = sql(
            pg, "SELECT id FROM jobs WHERE status = 'queued' AND scope = 'areexportreusest'"
        )
        sql(pg, "UPDATE jobs SET status = 'cancelled', finished_at = now() WHERE id = %s", job_id)
        await start('areexportreusest', new_version=True)
        assert sql(pg, "SELECT version FROM models WHERE name = 'areexportreusest' ORDER BY 1") == [
            (1,),
            (2,),
        ]

    @pytest.mark.asyncio
    async def test_the_status_reads_the_job_row(self) -> None:
        started = await start('thestatusreadsthe')
        task = await jobs.get_export_task(str(started.job.id))
        assert task is not None
        assert (task.status.value, task.served_name, task.num_classes) == (
            'pending',
            'thestatusreadsthe',
            None,
        )
        assert str(started.job.id) in [t.task_id for t in await jobs.list_export_tasks()]
        assert await jobs.get_export_task('not-a-uuid') is None


@pytest.fixture
def client() -> TestClient:
    return TestClient(full_app(), raise_server_exceptions=False)


def _pt() -> dict[str, tuple[str, bytes, str]]:
    return {'file': ('car.pt', b'x' * 2000, 'application/octet-stream')}


def test_upload_without_a_gpu_export_consumer_is_a_503_naming_the_service(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.services.models import model_export

    monkeypatch.setattr(jobs, '_consumer_listens', lambda: False)
    monkeypatch.setattr(model_export, 'PYTORCH_MODELS_DIR', tmp_path / 'pytorch_models')
    resp = client.post('/models/upload', files=_pt(), data={'purpose': 'find cars'})
    assert resp.status_code == 503
    assert 'model-export-worker' in resp.json()['detail']
    assert '--profile export' in resp.json()['detail']
    assert not (tmp_path / 'pytorch_models').exists(), 'no weights are saved without a worker'


def test_export_without_a_gpu_export_consumer_is_a_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, '_consumer_listens', lambda: False)
    resp = client.post('/models/car/export', json={})
    assert resp.status_code == 503
    assert 'model-export-worker' in resp.json()['detail']


def test_a_consumer_is_one_that_listens_on_the_gpu_export_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Inspect:
        def __init__(self, replies):
            self.replies = replies

        def active_queues(self):
            return self.replies

    class Control:
        def __init__(self, replies):
            self.replies = replies

        def inspect(self, timeout):
            assert timeout <= 2
            return Inspect(self.replies)

    class App:
        def __init__(self, replies):
            self.control = Control(replies)

    for replies, expected in (
        (None, False),
        ({'w1': [{'name': 'jobs'}]}, False),
        ({'w1': [{'name': 'jobs'}], 'w2': [{'name': 'gpu_export'}]}, True),
    ):
        monkeypatch.setattr(jobs.task_queue, 'producer_app', lambda r=replies: App(r))
        assert jobs._consumer_listens() is expected
