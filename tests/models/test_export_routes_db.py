"""POST /models/upload and POST /models/{name}/export start a ``model_export`` job.

The routes run against the database; only the worker probe and the weights directory are
replaced. The routes check the structure of the file only (the restricted load is the job's, see
``tests/export/test_export_job_validates_pt.py``). An upload stays staged until the job places it,
and a refused start (409) leaves the stored weights untouched.
"""

from __future__ import annotations

import io
import zipfile
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from fixtures.job_rows import sql

from src.routers import models_export
from src.services.models import model_export, model_export_jobs


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.db,
    pytest.mark.usefixtures('bound_async_engine', 'api_async_engine', 'job_env', 'wakes'),
]


@pytest.fixture
def weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    directory = tmp_path / 'pytorch_models'
    directory.mkdir()
    monkeypatch.setattr(model_export, 'PYTORCH_MODELS_DIR', directory)
    monkeypatch.setattr(models_export, 'PYTORCH_MODELS_DIR', directory)
    monkeypatch.setattr(model_export_jobs, '_consumer_listens', lambda: True)
    return directory


@pytest.fixture
def client() -> TestClient:
    from src.app.factory import create_app

    return TestClient(create_app(), raise_server_exceptions=False)


def _checkpoint(marker: bytes) -> bytes:
    """A file with the structure of a ``torch.save`` archive: one ``<archive>/data.pkl`` member."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        # a fixed stamp: the archive's bytes are the same on every call, however long the test has run
        member = zipfile.ZipInfo('archive/data.pkl', date_time=(2026, 1, 1, 0, 0, 0))
        archive.writestr(member, marker * 1200)
    return buffer.getvalue()


def _pt(content: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {'file': ('car.pt', content, 'application/octet-stream')}


def _staged(directory: Path) -> list[Path]:
    return sorted(directory.glob('.upload-*.pt'))


def test_upload_stages_the_weights_and_starts_the_job(client, weights, pg, producer) -> None:
    content = _checkpoint(b'a')
    resp = client.post('/models/upload', files=_pt(content), data={'triton_name': 'uproute'})
    assert resp.status_code == 200, resp.text
    task_id = resp.json()['task_id']
    [staged] = _staged(weights)
    assert staged.read_bytes() == content
    assert not (weights / 'uproute.pt').exists(), 'the job places it after the restricted load'
    assert producer.sent() == [task_id]
    [(kind, queue, scope, params)] = sql(
        pg, 'SELECT kind, queue, scope, params FROM jobs WHERE id = %s', task_id
    )
    assert (kind, queue, scope) == ('model_export', 'gpu_export', 'uproute')
    assert params['staged_file'] == str(staged)
    assert sql(pg, "SELECT labels FROM models WHERE name = 'uproute'") == [([],)]


def test_a_text_file_renamed_to_pt_is_a_400_and_leaves_nothing(
    client, weights, pg, producer
) -> None:
    resp = client.post('/models/upload', files=_pt(b'hello ' * 400), data={'triton_name': 'text'})
    assert resp.status_code == 400
    assert 'zip archive' in resp.json()['detail']
    assert list(weights.iterdir()) == []
    assert producer.sent() == []
    assert sql(pg, "SELECT count(*) FROM models WHERE name = 'text'") == [(0,)]


def test_the_export_route_refuses_stored_weights_without_the_structure(
    client, weights, producer
) -> None:
    (weights / 'broken.pt').write_bytes(b'w' * 2000)
    resp = client.post('/models/broken/export', json={})
    assert resp.status_code == 400
    assert 'zip archive' in resp.json()['detail']
    assert (weights / 'broken.pt').is_file()
    assert producer.sent() == []


def test_export_route_starts_the_job_for_stored_weights(client, weights, pg, producer) -> None:
    (weights / 'exproute.pt').write_bytes(_checkpoint(b'w'))
    resp = client.post('/models/exproute/export', json={'formats': ['onnx']})
    assert resp.status_code == 200, resp.text
    task_id = resp.json()['task_id']
    assert producer.sent() == [task_id]
    [(kind, scope)] = sql(pg, 'SELECT kind, scope FROM jobs WHERE id = %s', task_id)
    assert (kind, scope) == ('model_export', 'exproute')
    assert sql(pg, "SELECT count(*) FROM models WHERE name = 'exproute'") == [(1,)]


def test_a_refused_upload_does_not_replace_the_weights_a_running_build_reads(
    client, weights, pg, producer, monkeypatch: pytest.MonkeyPatch
) -> None:
    (weights / 'racename.pt').write_bytes(_checkpoint(b'o'))
    first = client.post(
        '/models/upload', files=_pt(_checkpoint(b'a')), data={'triton_name': 'racename'}
    )
    assert first.status_code == 200, first.text
    [first_staged] = _staged(weights)

    async def passes(_session, _name) -> None:
        """The pre-check ran before the first start committed: only the start can refuse."""

    monkeypatch.setattr(models_export, 'ensure_not_building', passes)
    second = client.post(
        '/models/upload', files=_pt(_checkpoint(b'b')), data={'triton_name': 'racename'}
    )
    assert second.status_code == 409
    assert second.json()['detail']['error'] == 'job_busy'
    assert (weights / 'racename.pt').read_bytes() == _checkpoint(b'o')
    assert _staged(weights) == [first_staged], 'only the running job keeps its staged file'
    assert producer.sent() == [first.json()['task_id']]
