"""The step-back undo routes: which claims each route steps back over, and what it answers.

The service (``step_back``) is replaced by a recorder, so the test reads what each route asks for
and how it maps the outcome; the claims it withdraws are tested in ``test_human_act.py`` and
against real rows in ``tests/db/test_label_writes.py`` (pending the wave run).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.claim_kinds import ClaimKind
from src.routers.curation import edit_undo
from src.services.curation import label_undo as svc


BASE = '/curation/projects/default'


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.result = svc.StepBack(undone=[], nothing_to_undo=[], not_found=[])

    async def step_back(self, crop_ids: Any, **kw: Any) -> svc.StepBack:
        self.calls.append((list(crop_ids), kw))
        return self.result

    async def items(self, ids: Any) -> list[dict[str, Any]]:
        return [{'crop_id': i} for i in ids]

    async def item(self, crop_id: str) -> dict[str, Any]:
        return {'crop_id': crop_id}


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(svc, 'step_back', recorder.step_back)
    monkeypatch.setattr(svc, 'items_by_ids', recorder.items)
    monkeypatch.setattr(svc, 'item_by_id', recorder.item)
    monkeypatch.setattr(edit_undo, 'step_back', recorder.step_back)
    monkeypatch.setattr(edit_undo, 'items_by_ids', recorder.items)
    monkeypatch.setattr(edit_undo, 'item_by_id', recorder.item)
    return recorder


@pytest.fixture
def client(rec: Recorder) -> TestClient:
    from _curation_app import mount_curation_routers

    from curation.query_fakes import QueryFakeOpenSearch
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    async def no_database() -> Any:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_database
    app.dependency_overrides[_raw_opensearch_dep] = lambda: QueryFakeOpenSearch({})
    return TestClient(app)


def test_the_class_undo_steps_back_over_a_class_decision_and_serves_the_item(
    client: TestClient, rec: Recorder
) -> None:
    rec.result = svc.StepBack(['c1'], [], [])
    resp = client.post(f'{BASE}/crops/c1/label/undo')
    assert resp.status_code == 200, resp.text
    assert resp.json() == {'crop_id': 'c1'}
    assert rec.calls == [(['c1'], {'require_history': True})]


def test_the_class_undo_answers_404_for_an_unknown_crop_and_409_for_none_to_undo(
    client: TestClient, rec: Recorder
) -> None:
    rec.result = svc.StepBack([], [], ['nope'])
    assert client.post(f'{BASE}/crops/nope/label/undo').status_code == 404
    rec.result = svc.StepBack([], ['c1'], [])
    assert client.post(f'{BASE}/crops/c1/label/undo').status_code == 409


def test_the_legacy_unlabel_clears_the_class_when_there_is_no_history(
    client: TestClient, rec: Recorder
) -> None:
    resp = client.delete(f'{BASE}/crops/c1/label')
    assert resp.status_code == 200, resp.text
    assert resp.json() == {'crop_id': 'c1', 'reset': True}
    assert rec.calls == [(['c1'], {'require_history': False})]


def test_the_batch_undo_serves_each_crops_outcome_and_no_conflicts(
    client: TestClient, rec: Recorder
) -> None:
    rec.result = svc.StepBack(['b1'], ['untouched'], ['gone'])
    resp = client.post(
        f'{BASE}/crops/label/undo_batch', json={'crop_ids': ['b1', 'untouched', 'gone', 'b1']}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body == {
        'items': [{'crop_id': 'b1'}],
        'undone': 1,
        'nothing_to_undo': ['untouched'],
        'not_found': ['gone'],
    }
    assert rec.calls[0][0] == ['b1', 'untouched', 'gone']  # each crop once, in order
    rec.result = svc.StepBack([], ['untouched'], [])
    assert (
        client.post(f'{BASE}/crops/label/undo_batch', json={'crop_ids': ['untouched']}).status_code
        == 409
    )


@pytest.mark.parametrize(
    ('path', 'kind'),
    [('vlm_dismiss', ClaimKind.VLM_DISMISSED), ('probe_dismiss', ClaimKind.PROBE_DISMISSED)],
)
def test_a_dismissal_undo_steps_back_over_only_that_dismissal(
    client: TestClient, rec: Recorder, path: str, kind: ClaimKind
) -> None:
    rec.result = svc.StepBack(['c1'], [], [])
    resp = client.post(f'{BASE}/crops/c1/{path}/undo')
    assert resp.status_code == 200, resp.text
    assert rec.calls == [(['c1'], {'require_history': True, 'kinds': frozenset({kind})})]
    rec.result = svc.StepBack([], ['c1'], [])
    assert client.post(f'{BASE}/crops/c1/{path}/undo').status_code == 409


def test_the_region_undo_steps_back_over_box_and_region_claims(
    client: TestClient, rec: Recorder, reference_region_profile: Any
) -> None:
    rec.result = svc.StepBack(['c1'], [], [])
    resp = client.post(f'{BASE}/crops/c1/region/undo')
    assert resp.status_code == 200, resp.text
    [(ids, kw)] = rec.calls
    assert ids == ['c1']
    assert kw['kinds'] == svc.REGION_CLAIM_KINDS
    assert ClaimKind.BOX_MOVED in svc.REGION_CLAIM_KINDS
    assert ClaimKind.CLASS_SET not in svc.REGION_CLAIM_KINDS


def test_a_small_region_batch_undo_runs_in_the_request(
    client: TestClient, rec: Recorder, reference_region_profile: Any
) -> None:
    rec.result = svc.StepBack(['a'], ['b'], [])
    resp = client.post(f'{BASE}/crops/region/undo_batch', json={'crop_ids': ['a', 'b']})
    assert resp.status_code == 200, resp.text
    assert resp.json()['undone'] == 1
    assert 'conflicts' not in resp.json()


def test_a_large_region_batch_undo_is_a_job_never_run_in_the_request(
    client: TestClient,
    rec: Recorder,
    reference_region_profile: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queued: list[list[str]] = []

    async def queue(_session: Any, _project: Any, crop_ids: list[str]) -> Any:
        queued.append(crop_ids)
        return SimpleNamespace(id=uuid.UUID(int=7), status='queued')

    monkeypatch.setattr(edit_undo, 'queue_region_undo_job', queue)
    monkeypatch.setattr(edit_undo, 'current_project_id', lambda: uuid.uuid4())
    monkeypatch.setattr(edit_undo, 'batch_sync_max', lambda: 2)
    resp = client.post(f'{BASE}/crops/region/undo_batch', json={'crop_ids': ['a', 'b', 'c']})
    assert resp.status_code == 202, resp.text
    assert resp.json()['job_id'] == str(uuid.UUID(int=7))
    assert queued == [['a', 'b', 'c']]
    assert rec.calls == []


class _Ctx:
    """The parts of a job context the region undo job reads."""

    def __init__(self, total: int, resume_from: Any = None) -> None:
        self.params = {'total': total}
        self.resume_from = resume_from
        self.job_id = uuid.UUID(int=1)
        self.checkpoints: list[dict[str, Any]] = []

    def cancelled(self) -> bool:
        return False

    def session(self) -> Any:
        import contextlib

        return contextlib.nullcontext(object())

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def test_the_region_undo_job_steps_back_page_by_page_and_checkpoints(
    monkeypatch: pytest.MonkeyPatch, rec: Recorder
) -> None:
    import asyncio

    ids = [f'c{i}' for i in range(2500)]

    async def read_items(_s: Any, _job: Any, *, start: int, limit: int) -> list[str]:
        return ids[start : start + limit]

    monkeypatch.setattr(svc.job_items, 'read_items', read_items)
    ctx = _Ctx(len(ids))

    async def step_back(crop_ids: Any, **kw: Any) -> svc.StepBack:
        rec.calls.append((list(crop_ids), kw))
        return svc.StepBack(list(crop_ids[:-1]), list(crop_ids[-1:]), [])

    monkeypatch.setattr(svc, 'step_back', step_back)
    result = asyncio.run(svc.run_region_undo_job(ctx))  # type: ignore[arg-type]
    assert [len(c[0]) for c in rec.calls] == [1000, 1000, 500]
    assert all(c[1]['kinds'] == svc.REGION_CLAIM_KINDS for c in rec.calls)
    assert result['complete'] is True
    assert (result['undone'], len(result['nothing_to_undo'])) == (2497, 3)
    assert [c['done'] for c in ctx.checkpoints] == [1000, 2000, 2500]


def test_the_region_undo_job_resumes_after_its_checkpoint(
    monkeypatch: pytest.MonkeyPatch, rec: Recorder
) -> None:
    import asyncio

    ids = [f'c{i}' for i in range(1500)]

    async def read_items(_s: Any, _job: Any, *, start: int, limit: int) -> list[str]:
        return ids[start : start + limit]

    monkeypatch.setattr(svc.job_items, 'read_items', read_items)
    ctx = _Ctx(1500, {'done': 1000, 'undone': ['x'], 'nothing_to_undo': [], 'not_found': []})
    rec.result = svc.StepBack(['c1000'], [], [])
    result = asyncio.run(svc.run_region_undo_job(ctx))  # type: ignore[arg-type]
    assert [len(c[0]) for c in rec.calls] == [500]
    assert result['undone'] == 2


# --- discard and dismissal ---------------------------------------------------------------------


def test_discard_needs_an_effect(client: TestClient, rec: Recorder) -> None:
    resp = client.post(
        f'{BASE}/crops/c1/discard', json={'clear_class': False, 'dismiss_from_review': False}
    )
    assert resp.status_code == 422
    assert rec.calls == []


def test_discard_batch_serves_the_written_items_and_the_missing_ids(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, rec: Recorder
) -> None:
    asked: list[dict[str, Any]] = []

    async def discard_many(crop_ids: Any, **kw: Any) -> Any:
        asked.append({'ids': list(crop_ids), **kw})
        return SimpleNamespace(written=['a', 'b'], missing=['gone'])

    monkeypatch.setattr(svc, 'discard_many', discard_many)
    resp = client.post(f'{BASE}/crops/discard_batch', json={'crop_ids': ['a', 'b', 'gone', 'a']})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['discarded'] == 2
    assert [i['crop_id'] for i in body['items']] == ['a', 'b']
    assert body['not_found'] == ['gone']
    assert asked == [{'ids': ['a', 'b', 'gone'], 'clear_class': True, 'dismiss_from_review': False}]


def test_discard_of_an_unknown_crop_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def discard_many(_ids: Any, **_kw: Any) -> Any:
        return SimpleNamespace(written=[], missing=['nope'])

    monkeypatch.setattr(svc, 'discard_many', discard_many)
    assert client.post(f'{BASE}/crops/nope/discard', json={}).status_code == 404


def test_review_dismiss_of_an_unknown_crop_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import crops_exclude

    async def review_dismiss(crop_id: str) -> None:
        raise svc.CropNotFoundError(crop_id)

    monkeypatch.setattr(crops_exclude, 'review_dismiss', review_dismiss)
    assert client.post(f'{BASE}/crops/c1/review_dismiss').status_code == 404


def test_a_human_label_source_is_required(client: TestClient) -> None:
    for path, body in (
        ('crops/c1/label', {'class_id': 1, 'label_source': 'vlm'}),
        (
            'crops/batch_label',
            {'crop_ids': ['c1'], 'class_id': 1, 'label_source': 'cluster_majority'},
        ),
    ):
        assert client.put(f'{BASE}/{path}', json=body).status_code == 422


# --- typed failures map to their responses ------------------------------------------------------


@pytest.mark.parametrize(
    ('path', 'method', 'attr', 'error', 'status'),
    [
        ('vlm_dismiss', 'post', 'dismiss_vlm_suggestion', svc.NoVlmSuggestionError, 409),
        ('probe_dismiss', 'post', 'dismiss_probe_disagreement', svc.NoProbeDisagreementError, 409),
        ('vlm_dismiss', 'post', 'dismiss_vlm_suggestion', svc.CropNotFoundError, 404),
        ('probe_dismiss', 'post', 'dismiss_probe_disagreement', svc.CropNotFoundError, 404),
        ('review_undismiss', 'post', 'review_undismiss', svc.CropNotFoundError, 404),
    ],
)
def test_a_decision_the_item_cannot_take_is_409_and_a_missing_item_is_404(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    method: str,
    attr: str,
    error: type[Exception],
    status: int,
) -> None:
    async def refuse(_crop_id: str) -> None:
        raise error('c1') if error is svc.CropNotFoundError else error()

    monkeypatch.setattr(svc, attr, refuse)
    assert client.request(method, f'{BASE}/crops/c1/{path}').status_code == status


def test_the_history_serves_the_claim_entries_and_404s_a_missing_item(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = {
        'class_name': 'car',
        'class_id': 4,
        'label_source': 'human',
        'class_validated': True,
        'writer': 'human:label_crop',
        'at': '2026-09-01T00:00:00+00:00',
        'op_id': 'op',
        'kind': 'class_set',
        'withdrawn': False,
    }

    async def crop_history(crop_id: str) -> list[dict[str, Any]]:
        if crop_id == 'nope':
            raise svc.CropNotFoundError(crop_id)
        return [entry]

    monkeypatch.setattr(svc, 'crop_history', crop_history)
    resp = client.get(f'{BASE}/crops/c1/history')
    assert resp.status_code == 200, resp.text
    assert resp.json() == {'crop_id': 'c1', 'entries': [entry]}
    assert client.get(f'{BASE}/crops/nope/history').status_code == 404
