"""The guard fails closed by construction (projects_plan.md §2.4): only the
request shapes the codebase really sends pass, each naming concrete indexes,
and no project owns a search index, so a bound project is refused every index
shape. One test per bypass shape found by the P1 review
(``projects_p1_review_2026-09-26.md`` B1), plus the shapes the allowlist has to
keep refusing.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from opensearchpy import AsyncOpenSearch

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, resources_for_new
from src.services.projects.guard import install_project_guard
from src.services.projects.guard_errors import CrossProjectAccess
from src.services.projects.guard_policy import bind_index_inventory_read, check_request


pytestmark = pytest.mark.unbound

ITEMS = 'visual_search_global'
OTHER = 'visual_search_faces'


def _record(slug: str) -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    return ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(slug, base_curation_config()),
    )


@pytest.fixture
def beta() -> ProjectRecord:
    return _record('beta')


def _refused(method: str, url: str, body: Any = None) -> None:
    """Unbound: the shape allowlist alone refuses it."""
    with pytest.raises(CrossProjectAccess):
        check_request(method, url, body)


def _refused_bound(beta: ProjectRecord, method: str, url: str, body: Any = None) -> None:
    with bind_project(beta), pytest.raises(CrossProjectAccess):
        check_request(method, url, body)


# --- The shapes the allowlist refuses whoever sends them ----------------------


def test_shape02_mget_dict_body_through_the_real_client_refused_for_a_bound_project(beta) -> None:
    """opensearch-py passes ``mget``'s body to the transport as a dict (only
    bulk/msearch are pre-serialized), so this goes through a real
    ``AsyncOpenSearch.mget``. No project owns an index: the bound call is refused, the
    unbound one reaches OpenSearch."""
    sent: list[tuple[str, str, Any]] = []

    class _Bottom:
        async def perform_request(self, method, url, params=None, body=None, **_kw):
            sent.append((method, url, body))
            return {'docs': []}

        async def close(self) -> None:
            return None

    client = AsyncOpenSearch(hosts=['http://127.0.0.1:9'])
    client.transport = _Bottom()  # type: ignore[assignment]
    install_project_guard(client)

    async def _run() -> None:
        with bind_project(beta), pytest.raises(CrossProjectAccess):
            await client.mget(body={'docs': [{'_index': ITEMS, '_id': 'a-1'}]})
        await client.mget(body={'docs': [{'_index': ITEMS, '_id': 'b-1'}]})

    asyncio.run(_run())
    assert [url for _m, url, _b in sent] == ['/_mget'], 'only the unbound mget reached OpenSearch'


def test_shape03_indexless_search_refused() -> None:
    _refused('POST', '/_search', {'query': {'match_all': {}}})


def test_shape04_indexless_count_refused() -> None:
    _refused('POST', '/_count', {'query': {'match_all': {}}})


def test_shape05_msearch_header_without_index_refused() -> None:
    _refused('POST', '/_msearch', '{}\n{"query": {"match_all": {}}}\n')


def test_shape06_prefix_wildcard_refused() -> None:
    _refused('POST', '/visual_search_*/_search', {'query': {'match_all': {}}})


def test_shape07_pattern_with_a_prefix_refused() -> None:
    _refused('POST', '/visual_search_glo*/_search', {'query': {'match_all': {}}})


def test_shape08_reindex_refused() -> None:
    _refused('POST', '/_reindex', {'source': {'index': ITEMS}, 'dest': {'index': OTHER}})


def test_shape09_aliases_refused() -> None:
    _refused('POST', '/_aliases', {'actions': [{'add': {'index': ITEMS, 'alias': 'view'}}]})


def test_shape10_sql_refused() -> None:
    _refused('POST', '/_plugins/_sql', {'query': f'SELECT * FROM {ITEMS}'})


def test_shape13_msearch_unknown_header_key_refused() -> None:
    body = json.dumps({'index': ITEMS, 'expand_wildcards': 'all'}) + '\n{}\n'
    _refused('POST', f'/{ITEMS}/_msearch', body)


@pytest.mark.parametrize(
    ('method', 'url', 'body'),
    [
        ('POST', '/_all/_search', None),
        ('POST', f'/{ITEMS},-{OTHER}/_search', None),
        ('POST', f'/{ITEMS}?/_search', None),
        ('POST', f'/remote:{ITEMS}/_search', None),
        ('GET', '/_mget', {'docs': [{'_id': 'x'}]}),
        ('POST', '/_bulk', '{"index": {"_id": "x"}}\n{"a": 1}\n'),
        ('POST', f'/{ITEMS}/_clone/copy', None),
        ('POST', f'/{ITEMS}/_split/copy', None),
        ('PUT', '/_snapshot/repo/snap', {'indices': ITEMS}),
        ('POST', '/_plugins/_ppl', {'query': f'source={ITEMS}'}),
        ('PUT', f'/{ITEMS}/_alias/view', None),
        ('PUT', '/visual_search_copy', {'aliases': {ITEMS: {}}}),
        ('GET', '/_cat/indices', None),
        ('DELETE', '/_search/scroll/_all', None),
        ('GET', '/_tasks/node:1', None),
        ('POST', '/_search/scroll', {'scroll_id': 'unknown-scroll'}),
    ],
)
def test_unlisted_shape_refused(method: str, url: str, body: Any) -> None:
    _refused(method, url, body)


# --- No project owns an index: a bound project is refused every index shape ---


@pytest.mark.parametrize(
    ('method', 'url', 'body'),
    [
        ('POST', f'/{ITEMS}/_search', {'query': {'match_all': {}}}),
        ('POST', '/visual%5Fsearch%5Fglobal/_search', {'query': {'match_all': {}}}),
        ('GET', f'/{ITEMS}/_doc/b-1', None),
        ('HEAD', f'/{ITEMS}', None),
        ('PUT', f'/{ITEMS}', {'mappings': {'properties': {'x': {'type': 'keyword'}}}}),
        ('PUT', f'/{ITEMS}/_mapping', {'properties': {'x': {'type': 'keyword', 'index': False}}}),
        ('POST', f'/{ITEMS}/_count', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_update/b-1', {'doc': {'x': 1}}),
        ('POST', f'/{ITEMS}/_update_by_query', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_delete_by_query', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_refresh', None),
        ('POST', '/_mget', {'docs': [{'_index': ITEMS, '_id': 'b-1'}]}),
        ('POST', f'/{ITEMS}/_mget', {'ids': ['b-1']}),
        ('POST', '/_bulk', f'{{"index": {{"_index": "{ITEMS}", "_id": "x"}}}}\n{{}}\n'),
        ('POST', '/_msearch', f'{{"index": "{ITEMS}"}}\n{{"query": {{"match_all": {{}}}}}}\n'),
        ('GET', f'/_plugins/_knn/warmup/{ITEMS}', None),
        ('POST', f'/{ITEMS}/_search/point_in_time', None),
        ('GET', '/op_projects/_doc/project:beta', None),
        ('PUT', '/op_projects/_doc/project:beta', {'status': 'active'}),
        # A header's ``indices`` overrides the URL index just like ``index``.
        ('POST', f'/{ITEMS}/_msearch', json.dumps({'indices': [OTHER]}) + '\n{"query": {}}\n'),
        ('POST', f'/{ITEMS}/_msearch', json.dumps({'indices': OTHER}) + '\n{"query": {}}\n'),
        # A terms lookup or more-like-this reads another index from inside a search body.
        (
            'POST',
            f'/{ITEMS}/_search',
            {'query': {'terms': {'crop_id': {'index': OTHER, 'id': 'a-1', 'path': 'ids'}}}},
        ),
        (
            'POST',
            f'/{ITEMS}/_search',
            {'query': {'more_like_this': {'like': [{'_index': OTHER, '_id': 'a-1'}]}}},
        ),
    ],
)
def test_a_bound_project_is_refused_every_index_shape(
    beta, method: str, url: str, body: Any
) -> None:
    with (
        bind_project(beta),
        pytest.raises(CrossProjectAccess, match='no project owns a search index'),
    ):
        check_request(method, url, body)
    if not isinstance(body, str):
        with (
            bind_project(beta),
            pytest.raises(CrossProjectAccess),
        ):
            check_request(method, url, json.dumps(body).encode() if body is not None else None)


def test_the_cat_indices_inventory_needs_its_binding(beta) -> None:
    with pytest.raises(CrossProjectAccess):
        check_request('GET', f'/_cat/indices/{ITEMS},{OTHER}', None)
    with bind_index_inventory_read():
        check_request('GET', f'/_cat/indices/{ITEMS},{OTHER}', None)


# --- Unbound code (the core routes and scripts) keeps the shapes it sends ----


@pytest.mark.parametrize(
    ('method', 'url', 'body'),
    [
        ('GET', f'/{ITEMS}/_doc/b-1', None),
        ('HEAD', f'/{ITEMS}', None),
        ('PUT', f'/{ITEMS}', {'mappings': {'properties': {'x': {'type': 'keyword'}}}}),
        ('PUT', f'/{ITEMS}/_mapping', {'properties': {'x': {'type': 'keyword', 'index': False}}}),
        ('POST', f'/{ITEMS}/_search', {'query': {'term': {'crop_id': 'b-1'}}}),
        ('POST', f'/{ITEMS}/_count', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_update/b-1', {'doc': {'x': 1}}),
        ('POST', f'/{ITEMS}/_update_by_query', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_delete_by_query', {'query': {'match_all': {}}}),
        ('POST', f'/{ITEMS}/_refresh', None),
        ('POST', '/_mget', {'docs': [{'_index': ITEMS, '_id': 'b-1'}]}),
        ('POST', f'/{ITEMS}/_mget', {'ids': ['b-1']}),
        ('POST', '/_bulk', f'{{"index": {{"_index": "{ITEMS}", "_id": "x"}}}}\n{{}}\n'),
        ('POST', '/_msearch', f'{{"index": "{ITEMS}"}}\n{{"query": {{"match_all": {{}}}}}}\n'),
        ('GET', f'/_plugins/_knn/warmup/{ITEMS}', None),
        ('POST', f'/{ITEMS}/_search/point_in_time', None),
    ],
)
def test_unbound_shapes_the_core_routes_send_stay_allowed(method: str, url: str, body: Any) -> None:
    check_request(method, url, body)


def test_handles_are_owned_by_the_project_that_opened_them(beta) -> None:
    """Scroll, point-in-time and task ids handed out to alpha are useless
    to beta, and a point-in-time search reaches only its PIT."""
    handles = {'scroll-a': 'alpha', 'pit-a': 'alpha', 'node:1': 'alpha', 'pit-b': 'beta'}
    with bind_project(beta):
        for method, url, body in [
            ('POST', '/_search/scroll', {'scroll_id': 'scroll-a'}),
            ('DELETE', '/_search/scroll', {'scroll_id': ['scroll-a']}),
            ('POST', '/_search', {'pit': {'id': 'pit-a'}}),
            ('DELETE', '/_search/point_in_time', {'pit_id': ['pit-a']}),
            ('GET', '/_tasks/node:1', None),
            (
                'POST',
                '/_search',
                {'pit': {'id': 'pit-b'}, 'query': {'terms': {'x': {'index': ITEMS}}}},
            ),
        ]:
            with pytest.raises(CrossProjectAccess):
                check_request(method, url, body, handles=handles)
        check_request('POST', '/_search', {'pit': {'id': 'pit-b'}}, handles=handles)
