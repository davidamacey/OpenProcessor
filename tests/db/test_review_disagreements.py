"""The probe-reading review queues over a real record (lane S8b).

``disagreements`` is the union of three sources (the VLM matched no class, the detector's class
differs from the item's, the probe's class differs from a validated item's); ``model_disagreements``,
``uncertainty`` and ``all`` read ``probe_predictions`` by its primary key. The rules are the ones the
search-era queue tests held; each case names its members by the rule, not by the predicate.
Run by the wave (needs PostgreSQL).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock

import psycopg
import pytest
from _curation_app import SCOPED
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.db._review_seed import seed_items


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

# registry: 1 car, 2 truck (the probe names its classes by the registry's name)
VLM_UNMATCHED = 'vlm_unmatched'


def _states() -> dict[str, dict[str, Any]]:
    return {
        # source one: the VLM answered with a class the registry has no name for
        'vlm1': {'class_id': 2, 'class_source': VLM_UNMATCHED, 'vlm_confidence': 'low'},
        'vlm2': {'class_id': 2, 'class_source': VLM_UNMATCHED, 'vlm_confidence': 'high'},
        # source two: the detector says car, the item says truck
        'det1': {
            'class_id': 2,
            'class_source': 'vlm',
            'detector_class_name': 'car',
            'detector_confidence': 0.9,
            'vlm_confidence': 'medium',
        },
        'det_agree': {
            'class_id': 1,
            'class_source': 'vlm',
            'detector_class_name': 'car',
            'vlm_confidence': 'medium',
        },
        # source three: validated by a person, the probe says otherwise
        'mod1': {'class_id': 1, 'class_source': 'human', 'class_validated': True},
        'mod_agree': {'class_id': 1, 'class_source': 'human', 'class_validated': True},
        'mod_dismissed': {
            'class_id': 1,
            'class_source': 'human',
            'class_validated': True,
            'probe_dismissed_class': 'truck',
        },
        'mod_redismissed': {
            'class_id': 1,
            'class_source': 'human',
            'class_validated': True,
            'probe_dismissed_class': 'bus',
        },
        'mod_no_opinion': {'class_id': 1, 'class_source': 'human', 'class_validated': True},
        'mod_excluded': {
            'class_id': 1,
            'class_source': 'human',
            'class_validated': True,
            'excluded': True,
        },
        # a validated item the detector and the VLM disagree on: never in the other two sources
        'val_det': {
            'class_id': 2,
            'class_source': 'human',
            'class_validated': True,
            'detector_class_name': 'car',
        },
        'val_vlm': {'class_id': 2, 'class_source': VLM_UNMATCHED, 'class_validated': True},
        'ex_vlm': {'class_id': 2, 'class_source': VLM_UNMATCHED, 'excluded': True},
        'hold_vlm': {'class_id': 2, 'class_source': VLM_UNMATCHED, 'holdout': True},
        # the uncertainty queue
        'unc_hi': {'class_id': 1, 'class_source': 'vlm', 'detector_confidence': 0.5},
        'unc_lo': {'class_id': 1, 'class_source': 'vlm', 'detector_confidence': 0.5},
        'unc_none': {'class_id': 1, 'class_source': 'vlm', 'detector_confidence': 0.5},
    }


# item -> (class the probe names, entropy)
PROBE: dict[str, tuple[str | None, float | None]] = {
    'mod1': ('truck', 0.2),
    'mod_agree': ('car', 0.2),
    'mod_dismissed': ('truck', 0.2),
    'mod_redismissed': ('truck', 0.7),
    'mod_no_opinion': (None, 0.9),
    'mod_excluded': ('truck', 0.2),
    'val_det': ('truck', 0.2),
    'unc_hi': ('car', 0.9),
    'unc_lo': ('car', 0.1),
}


def _write_registry(pg: Any, project: uuid.UUID) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 3)', (project,)
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "VALUES (%s, 1, 'car', 'car'), (%s, 2, 'truck', 'truck')",
            (project, project),
        )


async def _write_probe(project: uuid.UUID, crops: dict[str, uuid.UUID]) -> None:
    from src.db.repos.analysers import get_or_create_analyser
    from src.db.repos.items import item_keys_by_crop_id
    from src.db.repos.results import ResultWrite, upsert_results
    from src.db.session import async_session_factory, project_tx

    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await get_or_create_analyser(
            session, kind='probe', name='probe', version='run-1', params={}
        )
        keys = await item_keys_by_crop_id(session, project, [crops[n].hex for n in PROBE])
        rows = [
            {
                'item_key': keys[crops[name].hex],
                'analyser_id': analyser,
                'class_name': cls,
                'entropy': entropy,
                'confidence': 0.8,
                'margin': 0.3,
            }
            for name, (cls, entropy) in PROBE.items()
        ]
        await upsert_results(session, project, [ResultWrite('probe_predictions', rows)])


@pytest.fixture
def client(world, pg_env):
    from _curation_app import mount_curation_routers

    from src.core.dependencies import get_opensearch
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    # the sort catalogue still asks the index which sort fields exist (lane S9a removes that)
    fake = AsyncMock()
    fake.search = AsyncMock(side_effect=lambda **kw: _coverage_search(**kw))
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    _write_registry(pg_env, world)
    with TestClient(app) as c:
        c.crops = seed_items(world, _states())  # type: ignore[attr-defined]
        asyncio.run(_write_probe(world, c.crops))  # type: ignore[attr-defined]
        yield c


def _coverage_search(**kw: Any) -> dict[str, Any]:
    aggs = kw['body'].get('aggs') or {}
    return {
        'hits': {'hits': [], 'total': {'value': 1}},
        'aggregations': {f: {'doc_count': 1} for f in aggs},
    }


def _names(client: TestClient, items: list[dict[str, Any]]) -> list[str]:
    names = {uuid.UUID(str(v)): k for k, v in client.crops.items()}  # type: ignore[attr-defined]
    return [names[uuid.UUID(str(i['crop_id']))] for i in items]


def _queue(client: TestClient, tab: str, **params: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor = None
    while True:
        query = {'limit': 5, **params, **({'cursor': cursor} if cursor else {})}
        response = client.get(f'{SCOPED}/review/{tab}', params=query)
        assert response.status_code == 200, response.text
        body = response.json()
        out.extend(body['items'])
        cursor = body['next_cursor']
        if cursor is None:
            return out


def _tab(client: TestClient, tab: str, **params: Any) -> list[dict[str, Any]]:
    """The object list under ``review_tab`` (the tabs that are not queues are read there)."""
    response = client.get(f'{SCOPED}/crops', params={'review_tab': tab, 'limit': 100, **params})
    assert response.status_code == 200, response.text
    return response.json()['crops']


def test_the_queue_is_the_union_of_the_three_sources(client) -> None:
    held = set(_names(client, _queue(client, 'disagreements')))
    assert held == {'vlm1', 'vlm2', 'det1', 'mod1', 'mod_redismissed'}


def test_only_the_model_source_keeps_validated_items(client) -> None:
    held = set(_names(client, _queue(client, 'disagreements')))
    assert 'mod1' in held
    assert not held & {'val_det', 'val_vlm'}  # validated: not a VLM or a detector disagreement
    assert 'mod1' in set(_names(client, _tab(client, 'model_disagreements')))


def test_an_excluded_item_is_in_no_source(client) -> None:
    held = set(_names(client, _queue(client, 'disagreements')))
    assert not held & {'ex_vlm', 'mod_excluded'}
    assert 'mod_excluded' not in set(_names(client, _tab(client, 'model_disagreements')))


def test_the_holdout_is_out_unless_asked_for(client) -> None:
    assert 'hold_vlm' not in set(_names(client, _queue(client, 'disagreements')))
    assert 'hold_vlm' in set(_names(client, _queue(client, 'disagreements', include_test='true')))


def test_an_item_the_probe_has_no_class_for_is_skipped(client) -> None:
    assert 'mod_no_opinion' not in set(_names(client, _tab(client, 'model_disagreements')))
    assert 'mod_agree' not in set(_names(client, _tab(client, 'model_disagreements')))


def test_a_dismissal_holds_until_the_probe_names_another_class(client) -> None:
    held = set(_names(client, _tab(client, 'model_disagreements')))
    assert 'mod_dismissed' not in held  # "keep my label" on the class the probe still names
    assert 'mod_redismissed' in held  # the probe's class changed since: the item is back


def test_the_default_order_is_the_probe_entropy_then_the_unscored_items(client) -> None:
    served = _names(client, _queue(client, 'disagreements'))
    assert served[:2] == ['mod1', 'mod_redismissed']  # entropy low to high
    assert set(served[2:]) == {'vlm1', 'vlm2', 'det1'}  # no probe row: after the scored ones


def test_without_a_probe_run_the_order_is_the_vlm_confidence_then_the_detector_confidence(
    client,
) -> None:
    served = _names(client, _queue(client, 'disagreements', sort='detector_disagreement_default'))
    # low, medium, high; an item with no recorded VLM confidence first
    assert served.index('vlm1') < served.index('det1') < served.index('vlm2')
    assert max(served.index('mod1'), served.index('mod_redismissed')) < served.index('vlm1')


def test_the_response_carries_the_probe_fields(client) -> None:
    served = _queue(client, 'disagreements')
    items = dict(zip(_names(client, served), served, strict=True))
    assert items['mod1']['probe_pred_class'] == 'truck'
    assert items['mod1']['probe_disagreement'] is True


def test_the_uncertainty_queue_and_its_sort_read_the_probe_entropy(client) -> None:
    held = _names(client, _tab(client, 'uncertainty'))
    assert {'unc_hi', 'unc_lo'} <= set(held)
    assert 'unc_none' not in held
    by_entropy = _names(client, _queue(client, 'disagreements', sort='disagreement_entropy_asc'))
    assert by_entropy.index('mod1') < by_entropy.index('mod_redismissed')
    assert by_entropy.index('mod_redismissed') < by_entropy.index('vlm1')  # no probe row: last
    by_entropy_desc = _names(client, _queue(client, 'disagreements', sort='uncertainty_entropy'))
    assert by_entropy_desc.index('mod_redismissed') < by_entropy_desc.index('mod1')
