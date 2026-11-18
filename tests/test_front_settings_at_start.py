"""A process that calls the front stops at its start, naming the missing setting, instead of
failing on the first photo."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.app import lifespan
from src.clients import photo_path
from src.config.env import EnvError
from src.config.queue import TaskQueues
from src.tasks import app as tasks_app


REAL_REQUIRE_FRONT_SETTINGS = photo_path.require_front_settings
REAL_GET_PHOTO_PATH_CLIENT = photo_path.get_photo_path_client


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    from src.config import curation_accessors

    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', REAL_GET_PHOTO_PATH_CLIENT)
    monkeypatch.setenv('OP_PHOTO_PATH_URL', 'http://front.test:8001')
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')


def test_complete_settings_pass(settings: None) -> None:
    REAL_REQUIRE_FRONT_SETTINGS()


def test_a_missing_front_url_names_the_variable(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PHOTO_PATH_URL')
    with pytest.raises(EnvError, match='OP_PHOTO_PATH_URL'):
        REAL_REQUIRE_FRONT_SETTINGS()


@pytest.mark.parametrize('value', [None, 'http://store', 'file://relative/dir'])
def test_a_missing_or_malformed_store_url_names_the_variable(
    settings: None, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv('OP_STORAGE_URL')
    else:
        monkeypatch.setenv('OP_STORAGE_URL', value)
    with pytest.raises(EnvError, match='OP_STORAGE_URL'):
        REAL_REQUIRE_FRONT_SETTINGS()


def test_the_api_preflight_requires_them(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> None:
        raise EnvError('OP_PHOTO_PATH_URL', '', 'not set')

    monkeypatch.setattr(photo_path, 'require_front_settings', refuse)
    with pytest.raises(EnvError, match='OP_PHOTO_PATH_URL'):
        lifespan._preflight()


@pytest.mark.parametrize(
    ('queues', 'checked'),
    [
        ({TaskQueues.JOBS}, True),
        ({TaskQueues.JOBS, TaskQueues.INTERACTIVE}, True),
        ({TaskQueues.INTERACTIVE}, False),
        ({TaskQueues.PERIODIC}, False),
        ({TaskQueues.CLUSTER}, False),
    ],
)
def test_only_a_worker_of_the_jobs_queue_checks(
    monkeypatch: pytest.MonkeyPatch, queues: set[str], checked: bool
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(photo_path, 'require_front_settings', lambda: calls.append('checked'))
    fake_amqp = SimpleNamespace(queues=SimpleNamespace(consume_from=dict.fromkeys(queues)))
    monkeypatch.setattr(tasks_app.app, 'amqp', fake_amqp, raising=False)
    tasks_app._require_front_settings()
    assert bool(calls) is checked
