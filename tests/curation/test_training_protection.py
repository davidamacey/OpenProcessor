"""Training protection (S8c): the read for a set of photos and the sentence of a refusal.

The repository reads are replaced by recorders, so this file reads what the service asks and how
it maps the answer; the statements run against real rows in
``tests/db/test_training_protection_record.py`` (pending the wave run).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.curation import training_protection as svc
from src.services.curation.dataset_import import undo


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')


class Reads:
    """Stands in for the two reads of ``protected_by_models``; counts the statements."""

    def __init__(self, keys: dict[str, int], protecting: dict[int, str]) -> None:
        self.keys, self.protecting = keys, protecting
        self.calls: list[str] = []

    async def photo_keys(self, session: Any, project: uuid.UUID, image_ids: Any) -> dict[str, int]:
        self.calls.append('keys')
        return self.keys

    async def models(self, session: Any, project: uuid.UUID, photo_keys: Any) -> dict[int, str]:
        self.calls.append('models')
        assert list(photo_keys) == sorted(self.keys.values())
        return self.protecting


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Reads:
    stub = Reads({'a' * 32: 1, 'b' * 32: 2}, {2: 'old-model'})
    monkeypatch.setattr(svc, 'photo_keys_by_image_id', stub.photo_keys)
    monkeypatch.setattr(svc, 'models_protecting', stub.models)
    return stub


@pytest.mark.asyncio
async def test_more_than_the_cap_is_a_value_error_before_any_statement(reads: Reads) -> None:
    too_many = [f'{i:032x}' for i in range(svc.MAX_PROTECTION_IDS + 1)]
    with pytest.raises(ValueError, match='at most 1000'):
        await svc.protected_by_models(None, PROJECT, too_many)  # type: ignore[arg-type]
    assert reads.calls == []


@pytest.mark.asyncio
async def test_the_cap_itself_is_accepted(reads: Reads) -> None:
    ids = [f'{i:032x}' for i in range(svc.MAX_PROTECTION_IDS)]
    await svc.protected_by_models(None, PROJECT, ids)  # type: ignore[arg-type]
    assert reads.calls == ['keys', 'models']


@pytest.mark.asyncio
async def test_only_the_photos_a_model_saw_come_back_by_image_id(reads: Reads) -> None:
    got = await svc.protected_by_models(None, PROJECT, ['a' * 32, 'b' * 32])  # type: ignore[arg-type]
    assert got == {'b' * 32: 'old-model'}


@pytest.mark.asyncio
async def test_a_database_error_propagates(monkeypatch: pytest.MonkeyPatch, reads: Reads) -> None:
    async def broken(*_a: Any, **_k: Any) -> dict[int, str]:
        raise ConnectionError('database down')

    monkeypatch.setattr(svc, 'models_protecting', broken)
    with pytest.raises(ConnectionError):
        await svc.protected_by_models(None, PROJECT, ['a' * 32])  # type: ignore[arg-type]


def test_the_sentence_for_one_model() -> None:
    assert svc.protection_sentence(['m1']) == (
        'These photos were used to train the model "m1". '
        'Delete the model first if you mean to remove them.'
    )


def test_the_sentence_for_three_models_names_all_three() -> None:
    sentence = svc.protection_sentence(['m1', 'm2', 'm3'])
    assert '"m1", "m2", "m3"' in sentence
    assert 'more' not in sentence


def test_the_sentence_for_five_models_names_three_and_counts_the_rest() -> None:
    sentence = svc.protection_sentence(['m1', 'm2', 'm3', 'm4', 'm5'])
    assert '"m1", "m2", "m3" and 2 more' in sentence
    assert 'm4' not in sentence


class _Session:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Tx:
    def __init__(self, _session: Any, _project: Any) -> None: ...

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def import_read(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub the session scaffolding of the service and the undo's pages; ``state['names']`` is what
    the whole-import read finds."""
    state: dict[str, Any] = {'names': ['m1'], 'pages': 0, 'error': None}

    async def project() -> uuid.UUID:
        return PROJECT

    async def read(_session: Any, _project: Any, _import: Any) -> list[str]:
        if state['error']:
            raise state['error']
        return state['names']

    async def page(*_a: Any, **_k: Any) -> None:
        state['pages'] += 1

    monkeypatch.setattr(svc, 'bound_project_id', project)
    monkeypatch.setattr(svc, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(svc, 'project_tx', _Tx)
    monkeypatch.setattr(svc, 'models_protecting_import', read)
    monkeypatch.setattr(
        svc, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug='demo'))
    )
    monkeypatch.setattr(undo, 'bound_project_id', project)
    monkeypatch.setattr(undo, '_undo_page', page)
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize('dry_run', [True, False])
async def test_an_undo_of_a_protected_import_is_a_409_and_runs_no_page(
    import_read: dict[str, Any], dry_run: bool
) -> None:
    import_id = str(uuid.uuid4())
    with pytest.raises(RequestRejectedError) as raised:
        await undo.undo_record(import_id, dry_run=dry_run)
    assert raised.value.status_code == 409
    body = raised.value.detail
    assert body['error'] == 'protected_by_model'
    assert body['import_id'] == import_id
    assert body['project'] == 'demo'
    assert '"m1"' in body['message']
    assert import_read['pages'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('dry_run', [True, False])
async def test_a_database_error_in_the_import_read_propagates_and_runs_no_page(
    import_read: dict[str, Any], dry_run: bool
) -> None:
    import_read['error'] = ConnectionError('database down')
    with pytest.raises(ConnectionError):
        await svc.refuse_protected_undo(str(uuid.uuid4()))
    with pytest.raises(ConnectionError):
        await undo.undo_record(str(uuid.uuid4()), dry_run=dry_run)
    assert import_read['pages'] == 0
