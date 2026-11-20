"""``POST /review/new_class_proposals/resolve`` and ``POST /crops/flag_new_class`` on claims.

The route selects the items that propose a term (still a search-index read, lane S2b moves it) and
hands the ids to the write; the write is replaced by a recorder here, so these tests read what the
route decides and what the act's builder writes for an item as the person saw it, with no database.
The writes, the replay of a chunk and the undo against real rows are in
``tests/db/test_label_writes.py`` (pending the wave run).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch, proposal_ids_stand_in
from curation.seen_fakes import seen
from src.config.curation_accessors import base_curation_config
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ClassSet, NeedsNewClass
from src.routers.curation import crops_write, review_resolve
from src.services.curation.new_class_resolve import (
    FlagResult,
    ResolveOutcome,
    flag_builder,
    is_open_proposal,
    resolve_builder,
)


ITEMS = base_curation_config().items_index
URL = '/curation/projects/default/review/new_class_proposals/resolve'


@pytest.fixture
def registry(tmp_path: Any) -> InMemoryRegistry:
    reg = InMemoryRegistry()
    reg.add('sedan', group='vehicle')
    return reg


class Writes:
    """The recorded resolve: what the route handed to the write, and which ids it reports skipped."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.skip: set[str] = set()

    async def resolve(self, crop_ids: Any, params: dict[str, Any]) -> ResolveOutcome:
        self.calls.append((list(crop_ids), params))
        return ResolveOutcome(
            [i for i in crop_ids if i not in self.skip], [i for i in crop_ids if i in self.skip]
        )


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> Writes:
    rec = Writes()
    monkeypatch.setattr(review_resolve, 'resolve_items', rec.resolve)
    return rec


def _client(fake: Any, registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    app.dependency_overrides[get_db] = lambda: None  # no job is queued below 500 ids
    monkeypatch.setattr(review_resolve, '_pending_crop_ids', proposal_ids_stand_in(fake, ITEMS))
    return TestClient(app)


def _pending_doc(crop_id: str, label: str, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'class_source': 'vlm_new_class_pending',
        'vlm_proposed_class': label,
        'needs_new_class': True,
        **extra,
    }


# =============================================================================
# class_id path
# =============================================================================


def test_resolve_with_class_id_hands_every_matching_pending_item_to_the_write(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    class_id = registry.load().classes[0].class_id  # 'sedan'
    n = 25
    docs = {f'p{i}': _pending_doc(f'p{i}', 'sidecar') for i in range(n)}
    # A different term and an item a person already decided: not selected.
    docs['other'] = _pending_doc('other', 'kayak')
    docs['done'] = _pending_doc('done', 'sidecar', class_validated=True, class_id=99)
    client = _client(QueryFakeOpenSearch({ITEMS: docs}), registry, monkeypatch)

    r = client.post(URL, json={'label': 'sidecar', 'class_id': class_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['matched'] == n
    assert body['updated'] == n
    assert body['created'] is False
    assert body['class_id'] == class_id
    assert body['class_name'] == 'sedan'
    assert sorted(body['updated_ids']) == sorted(f'p{i}' for i in range(n))
    assert body['skipped'] == []

    [(ids, params)] = writes.calls
    assert sorted(ids) == sorted(f'p{i}' for i in range(n))
    assert params == {
        'label': 'sidecar',
        'class_id': class_id,
        'class_name': 'sedan',
        'label_source': 'new_class_proposal',
        'created': False,
    }


def test_resolve_reports_an_item_the_write_skipped(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    class_id = registry.load().classes[0].class_id
    docs = {'p1': _pending_doc('p1', 'sidecar'), 'p2': _pending_doc('p2', 'sidecar')}
    client = _client(QueryFakeOpenSearch({ITEMS: docs}), registry, monkeypatch)
    writes.skip = {'p2'}  # changed between the selection and the write

    body = client.post(URL, json={'label': 'sidecar', 'class_id': class_id}).json()
    assert (body['matched'], body['updated_ids'], body['skipped']) == (2, ['p1'], ['p2'])


def test_resolve_unknown_class_id_is_400_and_writes_nothing(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    fake = QueryFakeOpenSearch({ITEMS: {'p1': _pending_doc('p1', 'sidecar')}})
    r = _client(fake, registry, monkeypatch).post(
        URL, json={'label': 'sidecar', 'class_id': 999999}
    )
    assert r.status_code == 400, r.text
    assert writes.calls == []


# =============================================================================
# create path
# =============================================================================


def test_resolve_with_create_registers_class_and_writes_items(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    docs = {f'p{i}': _pending_doc(f'p{i}', 'sidecar') for i in range(3)}
    client = _client(QueryFakeOpenSearch({ITEMS: docs}), registry, monkeypatch)

    r = client.post(
        URL,
        json={
            'label': 'sidecar',
            'create': {'class_name': 'sidecar', 'group': 'motorcycle', 'notes': None},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['created'] is True
    assert body['class_name'] == 'sidecar'
    new_id = body['class_id']
    entry = registry.get(new_id)
    assert entry is not None
    assert (entry.class_name, entry.group) == ('sidecar', 'motorcycle')
    assert (body['matched'], body['updated']) == (3, 3)

    [(_ids, params)] = writes.calls
    assert (params['class_id'], params['class_name'], params['created']) == (
        new_id,
        'sidecar',
        True,
    )


def test_resolve_create_with_zero_matches_still_creates_the_class(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(QueryFakeOpenSearch({ITEMS: {}}), registry, monkeypatch)
    r = client.post(URL, json={'label': 'sidecar', 'create': {'class_name': 'sidecar'}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['created'], body['matched'], body['updated']) == (True, 0, 0)
    assert registry.get(body['class_id']) is not None


def test_resolve_create_duplicate_name_is_409_and_writes_nothing(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    fake = QueryFakeOpenSearch({ITEMS: {'p1': _pending_doc('p1', 'sedan')}})
    r = _client(fake, registry, monkeypatch).post(
        URL, json={'label': 'sedan', 'create': {'class_name': 'sedan'}}
    )
    assert r.status_code == 409, r.text
    assert writes.calls == []
    assert len(registry.load().classes) == 1  # still just the seeded 'sedan'


def test_resolve_create_bad_slug_is_422(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(QueryFakeOpenSearch({ITEMS: {}}), registry, monkeypatch)
    r = client.post(URL, json={'label': 'sidecar', 'create': {'class_name': 'Not A Slug!'}})
    assert r.status_code == 422, r.text
    assert len(registry.load().classes) == 1


# =============================================================================
# class_id / create mutual exclusivity
# =============================================================================


def test_resolve_neither_class_id_nor_create_is_422(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(QueryFakeOpenSearch({ITEMS: {}}), registry, monkeypatch)
    assert client.post(URL, json={'label': 'sidecar'}).status_code == 422


def test_resolve_both_class_id_and_create_is_422(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    class_id = registry.load().classes[0].class_id
    client = _client(QueryFakeOpenSearch({ITEMS: {}}), registry, monkeypatch)
    r = client.post(
        URL, json={'label': 'sidecar', 'class_id': class_id, 'create': {'class_name': 'sidecar'}}
    )
    assert r.status_code == 422, r.text


# =============================================================================
# dry_run
# =============================================================================


def test_resolve_dry_run_writes_and_creates_nothing(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    docs = {f'p{i}': _pending_doc(f'p{i}', 'sidecar') for i in range(5)}
    client = _client(QueryFakeOpenSearch({ITEMS: docs}), registry, monkeypatch)

    r = client.post(
        URL,
        params={'dry_run': 'true'},
        json={'label': 'sidecar', 'create': {'class_name': 'sidecar'}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['matched'], body['updated'], body['updated_ids']) == (5, 0, [])
    assert (body['created'], body['class_id']) == (False, None)
    assert len(registry.load().classes) == 1
    assert writes.calls == []


def test_resolve_dry_run_with_class_id_writes_nothing(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch, writes: Writes
) -> None:
    class_id = registry.load().classes[0].class_id
    client = _client(
        QueryFakeOpenSearch({ITEMS: {'p1': _pending_doc('p1', 'sidecar')}}), registry, monkeypatch
    )
    r = client.post(
        URL, params={'dry_run': 'true'}, json={'label': 'sidecar', 'class_id': class_id}
    )
    assert r.status_code == 200, r.text
    assert (r.json()['matched'], r.json()['updated']) == (1, 0)
    assert writes.calls == []


# =============================================================================
# The rule of the write: an item is written only while it is an open proposal for the term
# =============================================================================

PARAMS = {'label': 'sidecar', 'class_id': 4, 'class_name': 'car', 'label_source': 'human'}


def _open(**state: Any) -> Any:
    fields = {
        'needs_new_class': True,
        'vlm_suggestion_name': 'sidecar',
        'class_id': None,
        'class_name': None,
        **state,
    }
    return seen(**fields)


def test_an_open_proposal_gets_one_class_set_claim_of_the_resolve_and_the_event() -> None:
    act = resolve_builder(PARAMS, 'op-1')(_open())
    [claim] = act.claims
    assert claim.kind is ClaimKind.CLASS_SET
    assert claim.op_id == 'op-1'
    payload = claim.payload
    assert isinstance(payload, ClassSet)
    assert (payload.class_name, payload.class_id_hint) == ('car', 4)
    assert (payload.label_source, payload.via) == ('human', 'resolve')
    assert act.classified == {'class_id': 4, 'class_name': 'car', 'class_source': 'human'}


@pytest.mark.parametrize(
    'change',
    [
        {'needs_new_class': False},
        {'vlm_suggestion_name': 'kayak'},
        {'vlm_suggestion_name': None},
        {'class_validated': True},
        {'excluded': True},
        {'holdout': True},
        {'class_id': 9},
    ],
)
def test_an_item_that_is_not_an_open_proposal_is_skipped(change: dict[str, Any]) -> None:
    from datetime import UTC, datetime

    assert resolve_builder(PARAMS, 'op-1')(_open(**change)).empty
    assert not is_open_proposal(_open(**change).state, 'sidecar')
    dismissed = _open(review_dismissed_at=datetime(2026, 1, 2, tzinfo=UTC))
    assert resolve_builder(PARAMS, 'op-1')(dismissed).empty


# =============================================================================
# POST /crops/flag_new_class
# =============================================================================


def test_a_flag_is_one_needs_new_class_claim_with_the_note() -> None:
    for note in ('a boat', None):
        [claim] = flag_builder(note, 'op-2')(seen()).claims
        assert claim.kind is ClaimKind.NEEDS_NEW_CLASS
        assert claim.payload == NeedsNewClass(note=note)
        assert claim.op_id == 'op-2'


def test_flagging_an_already_flagged_item_writes_again() -> None:
    assert not flag_builder('again', 'op-3')(seen(needs_new_class=True)).empty


def test_the_flag_route_answers_flagged_and_missing_as_errors(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], str | None]] = []

    async def flag(ids: Any, *, note: str | None) -> FlagResult:
        calls.append((list(ids), note))
        return FlagResult(['a'], ['gone'])

    monkeypatch.setattr(crops_write, 'flag_items', flag)
    client = _client(QueryFakeOpenSearch({ITEMS: {}}), registry, monkeypatch)
    base = '/curation/projects/default/crops/flag_new_class'

    r = client.post(base, json={'crop_ids': ['a', 'gone'], 'note': 'boat'})
    assert (r.status_code, r.json()) == (200, {'flagged': 1, 'errors': 1})
    assert calls == [(['a', 'gone'], 'boat')]

    r = client.post(base, json={'crop_ids': []})
    assert r.json() == {'updated': 0}
    assert len(calls) == 1
