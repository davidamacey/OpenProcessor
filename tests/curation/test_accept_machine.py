"""Accept machine labels: the per-item rule and the claims it writes, the dry-run counts and the
route. The rule runs on the item as the fold shows it when the chunk is written, so a label a
person made after the ids were chosen is never replaced."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.seen_fakes import seen
from curation.sqlite_record import SqliteSession, bind, make_db, passthrough_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.ingest_class_sources import HUMAN_BULK_ACCEPT_LABEL_SOURCE
from src.services.curation import accept_machine as accept_machine_module
from src.services.curation.accept_machine import plan_accept, start_accept
from src.services.curation.label_ops.accept_merge import accept_builder
from tests._fake_args import as_async_mock


if TYPE_CHECKING:
    import sqlite3

OP = '22222222-2222-4222-8222-222222222222'
CLASSES = {'car': (4, 'car'), 'person': (7, 'person')}
BOTH = ('detector', 'vlm')
MACHINE = {
    'class_id': 4,
    'class_name': 'car',
    'class_source': 'detector',
    'class_confidence': 0.97,
}


def _spec(*, min_confidence: float = 0.95, sources: Any = BOTH) -> dict[str, Any]:
    return {
        'kind': 'accept_machine',
        'classes': {k: list(v) for k, v in CLASSES.items()},
        'min_confidence': min_confidence,
        'sources': list(sources),
    }


def _merge(*, min_confidence: float = 0.95, sources: Any = BOTH, **state: Any) -> Any:
    build = accept_builder(_spec(min_confidence=min_confidence, sources=sources), OP)
    return build(seen(**{**MACHINE, **state}))


def test_the_merge_validates_the_machine_class_as_a_bulk_acceptance() -> None:
    act = _merge()
    assert not act.empty
    [draft] = [c for c in act.claims if c.kind is ClaimKind.CLASS_SET]
    assert draft.op_id == OP
    assert draft.payload.class_name == 'car'
    assert draft.payload.label_source == HUMAN_BULK_ACCEPT_LABEL_SOURCE
    assert act.classified == {'class_id': 4, 'class_name': 'car', 'class_source': 'human'}


def test_the_vlm_label_is_judged_by_its_category_score() -> None:
    vlm = {'class_source': 'vlm', 'class_confidence': 0.92}  # the category high
    assert not _merge(min_confidence=0.9, **vlm).empty
    assert _merge(min_confidence=0.95, **vlm).empty
    assert _merge(min_confidence=0.5, class_source='vlm', class_confidence=None).empty


def test_the_detector_label_is_judged_by_its_score() -> None:
    assert _merge(class_confidence=0.949).empty
    assert not _merge(class_confidence=0.95).empty


def test_a_source_the_person_did_not_choose_is_left_alone() -> None:
    assert _merge(sources=('vlm',)).empty
    assert _merge(min_confidence=0.9, sources=('detector',), class_source='vlm').empty
    # a machine label no source names (a propagated or cluster-voted class) is never accepted
    assert _merge(class_source='assist_propagated').empty


@pytest.mark.parametrize(
    'locked',
    [
        {'class_source': 'human', 'class_validated': True},
        {'class_source': 'human_move'},
        {'class_source': 'external_label', 'class_validated': True},
        {'class_validated': True},
        {'holdout': True},
        {'excluded': True},
        {'review_dismissed_at': '2026-11-12T00:00:00Z'},
        {'audit_sample': True},
        {'class_id': None, 'class_name': None},
        {'class_name': 'bus'},  # deprecated, region or unknown: not in the active classes
    ],
    ids=[
        'human',
        'human_move',
        'import_validated',
        'validated',
        'holdout',
        'excluded',
        'dismissed',
        'audit_sample',
        'no_class',
        'inactive_class',
    ],
)
def test_the_merge_never_writes_a_protected_item(locked: dict[str, Any]) -> None:
    assert _merge(**locked).empty


def test_the_class_id_comes_from_the_registry_by_name_not_from_the_item() -> None:
    act = _merge(class_id=99)  # a stale index on the item
    assert act.classified is not None
    assert act.classified['class_id'] == 4


# --- the count and the queued operation, over the real selection SQL on rows ------------------------
# The population is item_state rows (``curation.sqlite_record``): the predicates and the counting
# statements run as written, so the dry run is held to the answers the search index used to give.

PROJECT = uuid.uuid4()
NS = uuid.UUID('00000000-0000-4000-8000-0000000000aa')


def _crop(name: str) -> str:
    return uuid.uuid5(NS, name).hex


def _item(name: str, **kw: Any) -> dict[str, Any]:
    return {
        'crop_id': _crop(name),
        'class_id': 4,
        'class_source': 'detector',
        'label_source': 'detector',
        'class_validated': False,
        'class_confidence': 0.97,
        'area': 0.6,
        **kw,
    }


def _population() -> list[dict[str, Any]]:
    return [
        _item('car-a'),
        _item('car-b', class_confidence=0.99, area=0.2),
        _item('car-low', class_confidence=0.6),
        _item('person-a', class_id=7),
        # the VLM's category high is stored as its score 0.92: below a 0.95 bar, above 0.9
        _item('vlm-high', class_source='vlm', class_confidence=0.92),
        # protected, each one for a different reason
        _item('excluded', excluded=True),
        _item('dismissed', review_dismissed_at='2026-11-01T00:00:00Z'),
        _item('holdout', holdout=True),
        _item('audit', audit_sample=True),
        _item('validated', class_validated=True),
        _item('bus', class_id=2),  # deprecated
        # not machine labels at all
        _item('human', class_source='human', class_validated=True),
        _item('imported', class_source='external_label', class_validated=True),
        _item('unclassed', class_id=None, class_source='detector_proposal'),
    ]


@dataclass
class _Entry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None


REGISTRY = [_Entry(4, 'car'), _Entry(7, 'person'), _Entry(2, 'bus', deprecated=True)]
NAMES = {4: 'car', 7: 'person', 2: 'bus'}


@pytest.fixture
def db() -> sqlite3.Connection:
    return make_db(_population(), NAMES, PROJECT)


@pytest.fixture
def session(db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> SqliteSession:
    passthrough_tx(monkeypatch, accept_machine_module)
    return SqliteSession(db)


async def _plan(session: Any, **kw: Any) -> Any:
    args: dict[str, Any] = {'min_confidence': 0.95, 'sources': BOTH, 'item_filter': None, **kw}
    return await plan_accept(session, PROJECT, cast('Any', REGISTRY), **args)


@pytest.mark.asyncio
async def test_the_dry_run_counts_by_class_and_says_what_is_held_back(session: Any) -> None:
    plan = await _plan(session)
    # car-a and car-b (0.97, 0.99), person-a, vlm-high (high is 0.92: below the bar) -> 3
    assert dict(plan.by_class) == {'car': 2, 'person': 1}
    assert plan.items == 3
    held = plan.held_back
    assert (held.excluded, held.holdout, held.audit_sample) == (2, 1, 1)
    assert (held.locked, held.deprecated_class) == (1, 1)
    low = await _plan(session, min_confidence=0.9)
    assert dict(low.by_class) == {'car': 3, 'person': 1}  # the VLM's high category now clears it
    only_vlm = await _plan(session, min_confidence=0.9, sources=('vlm',))
    assert dict(only_vlm.by_class) == {'car': 1}


@pytest.mark.asyncio
async def test_the_caller_filter_narrows_the_count_and_the_held_back_counts(session: Any) -> None:
    from src.domain.item_filter import ItemFilter

    plan = await _plan(session, item_filter=ItemFilter(min_area=0.5))  # car-b is below it
    assert dict(plan.by_class) == {'car': 1, 'person': 1}
    assert plan.held_back.excluded == 2


@pytest.mark.asyncio
async def test_a_malformed_filter_is_a_selection_error_not_an_empty_count(session: Any) -> None:
    from src.domain.item_filter import ItemFilter
    from src.services.curation.item_selection import SelectionError

    with pytest.raises(SelectionError):
        await _plan(session, item_filter=ItemFilter(min_area=0.9, max_area=0.1))
    with pytest.raises(SelectionError):
        await _plan(session, item_filter=ItemFilter(open_vocab_set='x'))


@pytest.mark.asyncio
async def test_a_dry_run_writes_nothing(session: Any, db: sqlite3.Connection) -> None:
    before = list(db.execute('SELECT * FROM item_state ORDER BY item_key'))
    await _plan(session)
    assert list(db.execute('SELECT * FROM item_state ORDER BY item_key')) == before
    assert not [
        s for s in session.statements if s.lstrip().upper().startswith(('UPDATE', 'INSERT'))
    ]


@pytest.mark.asyncio
async def test_the_operation_gets_exactly_the_counted_ids_and_its_recipe(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = AsyncMock(return_value=(uuid.uuid4(), SimpleNamespace(id=uuid.uuid4())))
    monkeypatch.setattr(accept_machine_module.label_op_record, 'start', started)
    result = await start_accept(
        session,
        PROJECT,
        cast('Any', REGISTRY),
        min_confidence=0.95,
        sources=BOTH,
        item_filter=None,
    )
    assert started.await_args is not None
    kwargs = started.await_args.kwargs
    assert sorted(kwargs['ids']) == sorted(_crop(n) for n in ('car-a', 'car-b', 'person-a'))
    assert kwargs['op'].kind == 'accept_machine'
    assert kwargs['spec']['classes'] == {'car': [4, 'car'], 'person': [7, 'person']}
    assert (kwargs['spec']['min_confidence'], kwargs['spec']['sources']) == (
        0.95,
        ['detector', 'vlm'],
    )
    assert result.remaining == 0


@pytest.mark.asyncio
async def test_one_operation_writes_at_most_the_cap_and_reports_the_rest(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(accept_machine_module, 'MAX_BULK_SELECTION', 2)
    started = AsyncMock(return_value=(uuid.uuid4(), SimpleNamespace(id=uuid.uuid4())))
    monkeypatch.setattr(accept_machine_module.label_op_record, 'start', started)
    result = await start_accept(
        session,
        PROJECT,
        cast('Any', REGISTRY),
        min_confidence=0.95,
        sources=BOTH,
        item_filter=None,
    )
    assert started.await_args is not None
    assert len(started.await_args.kwargs['ids']) == 2
    assert result.remaining == 1


@pytest.mark.asyncio
async def test_nothing_qualifying_queues_no_operation(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = AsyncMock()
    monkeypatch.setattr(accept_machine_module.label_op_record, 'start', started)
    result = await start_accept(
        session,
        PROJECT,
        [],
        min_confidence=0.95,
        sources=BOTH,
        item_filter=None,
    )
    assert (result.op_id, result.job_id, result.remaining) == (None, None, 0)
    started.assert_not_awaited()


def test_the_job_builds_the_same_merge_from_the_stored_recipe() -> None:
    import asyncio

    from src.services.curation.label_ops.record import builder_for

    async def make() -> Any:
        return await builder_for(_spec(sources=['detector']))(cast('Any', None), OP)

    build = asyncio.run(make())
    assert build(seen(**MACHINE)).classified is not None
    assert build(seen(**MACHINE, holdout=True)).empty


# --- the route ---------------------------------------------------------------------------------

URL = '/curation/projects/default/label_ops/accept_machine'


def _client(monkeypatch: pytest.MonkeyPatch, db: sqlite3.Connection) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _common, label_ops as router_module, router as curation_router

    started = AsyncMock(return_value=(uuid.uuid4(), SimpleNamespace(id=uuid.uuid4())))
    monkeypatch.setattr(accept_machine_module.label_op_record, 'start', started)
    monkeypatch.setattr(router_module, 'current_project_id', lambda: PROJECT)

    class _Snapshot:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=REGISTRY)

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_common._registry_dep] = lambda: _Snapshot()
    bind(app, monkeypatch, db, router_module, accept_machine_module)
    return TestClient(app)


def test_the_route_dry_run_is_the_default_and_serves_the_counts(
    monkeypatch: pytest.MonkeyPatch, db: sqlite3.Connection
) -> None:
    resp = _client(monkeypatch, db).post(URL, json={'min_confidence': 0.95})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body['dry_run'], body['items'], body['op_id']) == (True, 3, None)
    assert body['by_class'] == [
        {'class_name': 'car', 'count': 2},
        {'class_name': 'person', 'count': 1},
    ]
    assert body['held_back'] == {
        'excluded': 2,
        'holdout': 1,
        'audit_sample': 1,
        'locked': 1,
        'deprecated_class': 1,
    }
    assert as_async_mock(accept_machine_module.label_op_record.start).await_count == 0


def test_the_route_real_run_queues_the_operation(
    monkeypatch: pytest.MonkeyPatch, db: sqlite3.Connection
) -> None:
    resp = _client(monkeypatch, db).post(URL, json={'min_confidence': 0.95, 'dry_run': False})
    assert resp.status_code == 202, resp.text
    assert resp.json()['op_id'] is not None
    assert resp.json()['job_id'] is not None


@pytest.mark.parametrize('dry_run', [True, False])
@pytest.mark.parametrize(
    'filter_',
    [{'min_area': 0.9, 'max_area': 0.1}, {'open_vocab_set': 'x'}],
    ids=['malformed_band', 'family_not_moved'],
)
def test_the_route_refuses_a_filter_it_cannot_apply(
    monkeypatch: pytest.MonkeyPatch, db: sqlite3.Connection, filter_: dict[str, Any], dry_run: bool
) -> None:
    resp = _client(monkeypatch, db).post(
        URL, json={'min_confidence': 0.9, 'filter': filter_, 'dry_run': dry_run}
    )
    assert resp.status_code == 422, resp.text
    assert as_async_mock(accept_machine_module.label_op_record.start).await_count == 0


@pytest.mark.parametrize(
    'body',
    [
        {},  # the bar is required
        {'min_confidence': 0.49},
        {'min_confidence': 1.01},
        {'min_confidence': 0.9, 'sources': []},
        {'min_confidence': 0.9, 'sources': ['human']},
        {'min_confidence': 0.9, 'surprise': 1},
    ],
)
def test_the_route_refuses_a_malformed_bar(
    monkeypatch: pytest.MonkeyPatch, db: sqlite3.Connection, body: dict[str, Any]
) -> None:
    assert _client(monkeypatch, db).post(URL, json=body).status_code == 422
