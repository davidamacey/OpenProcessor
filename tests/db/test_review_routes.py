"""``GET /review/{tab}`` and ``/review/{tab}/locate`` through the app over a real record (lane S2b).

The items are written through the record's own writers (photos, items, ``store_states``), so the
summaries hold what a request would see. Each case names the members it expects by their own rule,
not by the table the queue is built from: the point is that the served queue and the rule agree.
Run by the wave (needs PostgreSQL).
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _curation_app import SCOPED
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.db.repos import items as items_repo, photos as photos_repo, state
from src.db.session import async_session_factory, project_tx
from src.domain.fold_state import ItemFold
from src.domain.results import ItemRow
from tests.domain.fold_support import folded, inputs, t


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

TO_LABEL = ['l1', 'l2', 'l3', 'l4', 'l5', 'l6', 'l7', 'n1']
CHECK_MACHINE = ['c1', 'c2', 'c3', 'm1', 'm2']


def _states() -> dict[str, dict[str, Any]]:
    """Per item the folded-state fields that differ from a fresh item."""
    out: dict[str, dict[str, Any]] = {}
    for n, name in enumerate(TO_LABEL[:7], start=1):
        out[name] = {'detector_confidence': n / 10}
    out['l7']['combine_conflict'] = True
    out['l6']['combine_conflict'] = True
    for n, name in enumerate(('c1', 'c2', 'c3'), start=1):
        out[name] = {'class_id': 1, 'class_source': 'yolo_model', 'class_confidence': n / 10}
    for n, name in enumerate(('m1', 'm2'), start=4):
        out[name] = {'class_id': 2, 'class_source': 'vlm_unmatched', 'class_confidence': n / 10}
    out['n1'] = {'detector_confidence': 0.05, 'needs_new_class': True}
    out['h1'] = {'class_id': 1, 'class_source': 'human', 'class_validated': True}
    out['x1'] = {'excluded': True}
    out['t1'] = {'holdout': True}
    out['i1'] = {'class_id': 1, 'class_source': 'external_label', 'class_validated': True}
    return out


def _seed(project: uuid.UUID) -> dict[str, uuid.UUID]:
    """Write one photo and one item per name; ``{name: crop id}``."""
    specs = _states()

    async def write() -> dict[str, uuid.UUID]:
        crops: dict[str, uuid.UUID] = {}
        async with async_session_factory()() as session, project_tx(session, project):
            folds: dict[int, ItemFold] = {}
            for n, (name, fields) in enumerate(specs.items(), start=1):
                shown = f'{n:032x}'
                stored = await photos_repo.insert_photos(
                    session,
                    project,
                    [photos_repo.NewPhoto(f'{n:032x}', bytes([n]) * 16, bytes([n]) * 32, f'root/{n}.jpg', 10, 4, 3, 1, 'gpu', 'upload')],
                )  # fmt: skip
                (photo,) = stored.values()
                keys = await items_repo.insert_items(
                    session, project, [items_repo.NewItem(photo, shown)]
                )
                (item_key,) = keys.values()
                base = folded(inputs(item=ItemRow(crop_id=shown, photo_key=photo, created_at=t(0))))
                folds[item_key] = ItemFold(
                    state=dataclasses.replace(base.state, **fields, detector_analyser_id=None),
                    boxes=(),
                    conflicts=(),
                )
                crops[name] = uuid.UUID(shown)
            await state.store_states(session, project, folds=folds, box_keys={})
        return crops

    return asyncio.run(write())


def _coverage_search(**kw: Any) -> dict[str, Any]:
    """Every sort field carries a value, so no sort falls back."""
    aggs = kw['body'].get('aggs') or {}
    return {
        'hits': {'hits': [], 'total': {'value': 1}},
        'aggregations': {f: {'doc_count': 1} for f in aggs},
    }


@pytest.fixture
def client(world):
    from src.core.dependencies import get_opensearch
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = AsyncMock()
    fake.search = AsyncMock(side_effect=lambda **kw: _coverage_search(**kw))
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as c:
        c.crops = _seed(world)  # type: ignore[attr-defined]
        yield c


def _ids(client: TestClient, items: list[dict[str, Any]]) -> set[str]:
    names = {uuid.UUID(str(v)): k for k, v in client.crops.items()}  # type: ignore[attr-defined]
    return {names[uuid.UUID(str(i['crop_id']))] for i in items}


def _walk(client: TestClient, tab: str, **params: Any) -> list[dict[str, Any]]:
    """Every page of the queue, following the cursor to the end."""
    pages, cursor = [], None
    while True:
        query = {'limit': 3, **params, **({'cursor': cursor} if cursor else {})}
        response = client.get(f'{SCOPED}/review/{tab}', params=query)
        assert response.status_code == 200, response.text
        body = response.json()
        pages.append(body)
        cursor = body['next_cursor']
        if cursor is None:
            return pages


def test_to_label_holds_the_open_unlabeled_items_and_pages_to_the_end(client) -> None:
    pages = _walk(client, 'to_label')
    assert [len(p['items']) for p in pages] == [3, 3, 2]
    served = [name for p in pages for name in _ids_in_order(client, p['items'])]
    assert served == [
        'l7',
        'l6',
        'l5',
        'l4',
        'l3',
        'l2',
        'l1',
        'n1',
    ]  # detector confidence, high first
    assert pages[0]['total'] == 8
    assert pages[0]['total_capped'] is False
    assert pages[0]['hidden'] == {'test_holdout': 1, 'excluded': 0, 'capped': False}
    assert pages[0]['sort_applied'] == 'detector_confidence:desc'


def _ids_in_order(client: TestClient, items: list[dict[str, Any]]) -> list[str]:
    names = {uuid.UUID(str(v)): k for k, v in client.crops.items()}  # type: ignore[attr-defined]
    return [names[uuid.UUID(str(i['crop_id']))] for i in items]


@pytest.mark.parametrize(
    ('tab', 'members'),
    [
        ('to_label', set(TO_LABEL)),
        ('check_machine', set(CHECK_MACHINE)),
        ('new_class_proposals', {'n1'}),
    ],
)
def test_each_tab_serves_exactly_its_members(client, tab: str, members: set[str]) -> None:
    pages = _walk(client, tab)
    assert {n for p in pages for n in _ids(client, p['items'])} == members
    assert sum(len(p['items']) for p in pages) == len(members)  # no item twice
    assert pages[0]['total'] == len(members)


def test_the_frozen_holdout_joins_a_queue_only_when_asked(client) -> None:
    pages = _walk(client, 'to_label', include_test='true')
    assert {n for p in pages for n in _ids(client, p['items'])} == {*TO_LABEL, 't1'}
    assert pages[0]['total'] == 9


def test_a_filter_narrows_the_page_and_its_total(client) -> None:
    pages = _walk(client, 'to_label', combine_conflict='true')
    assert {n for p in pages for n in _ids(client, p['items'])} == {'l6', 'l7'}
    assert pages[0]['total'] == 2


def test_a_total_over_the_cap_is_served_capped(client, monkeypatch) -> None:
    monkeypatch.setattr('src.services.curation.list_counts.TOTAL_CAP', 3)
    body = client.get(f'{SCOPED}/review/to_label', params={'limit': 2}).json()
    assert body['total'] == 3
    assert body['total_capped'] is True
    assert len(body['items']) == 2


def test_locate_finds_a_member_and_names_why_a_non_member_is_out(client) -> None:
    crops = client.crops
    found = client.get(
        f'{SCOPED}/review/to_label/locate', params={'crop_id': crops['l5'].hex}
    ).json()
    assert found['in_queue'] is True, repr(found['reason'])
    assert found['index'] == 2  # l7, l6, then l5
    assert found['total'] == 8
    after = client.get(
        f'{SCOPED}/review/to_label', params={'limit': 10, 'cursor': found['cursor_after']}
    ).json()
    assert _ids_in_order(client, after['items']) == ['l4', 'l3', 'l2', 'l1', 'n1']
    before = client.get(
        f'{SCOPED}/review/to_label', params={'limit': 1, 'cursor': found['cursor_before']}
    ).json()
    assert _ids_in_order(client, before['items']) == ['l5']
    first = client.get(
        f'{SCOPED}/review/to_label/locate', params={'crop_id': crops['l7'].hex}
    ).json()
    assert (first['index'], first['cursor_before']) == (0, None)

    out = client.get(f'{SCOPED}/review/to_label/locate', params={'crop_id': crops['h1'].hex}).json()
    assert (out['in_queue'], out['index'], out['reason']) == (False, None, 'filtered_out')
    missing = client.get(
        f'{SCOPED}/review/to_label/locate', params={'crop_id': uuid.uuid4().hex}
    ).json()
    assert (missing['in_queue'], missing['reason']) == (False, 'not_found')


def test_a_queue_of_a_family_that_has_not_moved_is_refused_naming_it(client) -> None:
    disagreements = client.get(f'{SCOPED}/review/disagreements')
    assert disagreements.status_code == 400
    assert 'probe' in disagreements.json()['detail']
    near = client.get(f'{SCOPED}/review/to_label', params={'hide_near_duplicates': 'true'})
    assert near.status_code == 400
    assert 'near duplicates' in near.json()['detail']
    locate = client.get(
        f'{SCOPED}/review/disagreements/locate', params={'crop_id': client.crops['l1'].hex}
    )
    assert locate.status_code == 400, locate.text


def test_an_old_tab_path_is_not_a_queue(client) -> None:
    assert client.get(f'{SCOPED}/review/not_a_tab').status_code == 404


def test_an_explicit_sort_overrides_the_tab_default_and_default_means_absent(client) -> None:
    recent = client.get(f'{SCOPED}/review/to_label', params={'sort': 'recent'}).json()
    assert recent['sort_applied'] == 'recent'
    plain = client.get(f'{SCOPED}/review/to_label').json()
    literal = client.get(f'{SCOPED}/review/to_label', params={'sort': 'default'}).json()
    assert [i['crop_id'] for i in literal['items']] == [i['crop_id'] for i in plain['items']]
    assert literal['sort_applied'] == plain['sort_applied']


def test_an_unknown_sort_is_refused(client) -> None:
    refused = client.get(f'{SCOPED}/review/to_label', params={'sort': 'no_such_sort'})
    assert refused.status_code == 400


def _rail(client: TestClient, **params: Any) -> dict[str, dict[str, Any]]:
    response = client.get(f'{SCOPED}/review/tabs', params=params)
    assert response.status_code == 200, response.text
    return {t['id']: t for t in response.json()['tabs']}


def test_the_rail_counts_each_queue_by_the_rule_its_page_follows(client) -> None:
    tabs = _rail(client)
    assert tabs['to_label']['count'] == len(TO_LABEL)
    assert tabs['check_machine']['count'] == len(CHECK_MACHINE)
    assert tabs['new_class_proposals']['count'] == 1
    for tab in ('to_label', 'check_machine', 'new_class_proposals'):
        assert (tabs[tab]['count_capped'], tabs[tab]['count_unknown']) == (False, False)
        assert tabs[tab]['available'] is True
        assert tabs[tab]['unavailable_reason'] is None
    assert _rail(client, include_test='true')['to_label']['count'] == len(TO_LABEL) + 1


def test_a_rail_count_over_the_cap_is_served_capped(client, monkeypatch) -> None:
    monkeypatch.setattr('src.services.curation.list_counts.TOTAL_CAP', 3)
    tabs = _rail(client, combine_conflict='false')
    capped = [t for t in tabs.values() if t['available'] and t['count_capped']]
    assert capped, 'a queue holding more than the cap must be served capped'
    assert all(t['count'] == 3 for t in capped)


def test_a_queue_of_an_unmoved_family_is_listed_unavailable_with_its_reason_never_zero(
    client,
) -> None:
    tabs = _rail(client)
    held = [t for t in tabs.values() if not t['available']]
    assert held, 'the disagreements queue has not moved'
    for tab in held:
        assert tab['unavailable_reason']
        assert tab['count'] == 0
        assert tab['count_unknown'] is False
    assert 'probe' in tabs['disagreements']['unavailable_reason']


def test_the_imported_value_is_no_queue_but_filters_the_object_list(client) -> None:
    assert 'imported' not in _rail(client)
    assert client.get(f'{SCOPED}/review/imported').status_code == 404
    listed = client.get(f'{SCOPED}/crops', params={'review_tab': 'imported', 'limit': 50})
    assert listed.status_code == 200, listed.text
    assert _ids(client, listed.json()['crops']) == {'i1'}
