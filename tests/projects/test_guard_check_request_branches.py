"""``check_request`` decision branches, one case per allow/refuse outcome.

Pins the exact verdict and refusal reason of every branch of the guard's
request classifier, so splitting or decomposing it cannot silently widen or
narrow what a bound project may reach.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, resources_for_new
from src.services.projects.guard_errors import CrossProjectAccess
from src.services.projects.guard_policy import bind_index_inventory_read, check_request


pytestmark = pytest.mark.unbound

OWN = '/visual_search_global'
OTHER = '/visual_search_faces'
NO_OWNER = 'no project owns a search index'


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
def alpha() -> ProjectRecord:
    return _record('alpha')


def _ok(alpha, method, url, body=None, **kw) -> None:
    """The request as project ``alpha``'s bind sends it (index-less shapes only)."""
    with bind_project(alpha):
        check_request(method, url, body, **kw)


def _refused(alpha, match, method, url, body=None, **kw) -> None:
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match=match):
        check_request(method, url, body, **kw)


def _free_ok(method, url, body=None, **kw) -> None:
    """The request as unbound code (a core route, a script) sends it."""
    check_request(method, url, body, **kw)


def _free_refused(match, method, url, body=None, **kw) -> None:
    with pytest.raises(CrossProjectAccess, match=match):
        check_request(method, url, body, **kw)


def test_method_is_case_insensitive() -> None:
    _free_ok('get', f'{OWN}/_doc/x')


# --- /{index}/... -----------------------------------------------------------


def test_point_in_time_open_passes_unbound_and_is_refused_bound(alpha) -> None:
    _free_ok('POST', f'{OWN}/_search/point_in_time?keep_alive=1m')
    _refused(alpha, NO_OWNER, 'POST', f'{OTHER}/_search/point_in_time')


def test_point_in_time_open_needs_post(alpha) -> None:
    _refused(alpha, 'not an allowed request shape', 'GET', f'{OWN}/_search/point_in_time')


def test_unknown_index_action_refused_with_shape_reason() -> None:
    _free_refused(r'GET /visual_search_global/_reindex is not an allowed', 'GET', f'{OWN}/_reindex')


def test_wrong_method_for_known_action_refused() -> None:
    _free_refused(
        'DELETE /visual_search_global/_search is not an allowed',
        'DELETE',
        f'{OWN}/_search',
    )


def test_too_many_segments_refused() -> None:
    _free_refused('is not an allowed request shape', 'GET', f'{OWN}/_doc/x/extra')


def test_doc_with_id_passes_unbound_and_is_refused_bound(alpha) -> None:
    _free_ok('PUT', f'{OWN}/_doc/x', {'a': 1})
    _refused(alpha, NO_OWNER, 'PUT', f'{OTHER}/_doc/x', {'a': 1})


def test_comma_separated_targets_each_checked() -> None:
    _free_ok('GET', f'{OWN},visual_search_ocr/_search')
    _free_refused('not a concrete index name', 'GET', f'{OWN},visual_search_*/_search')


def test_search_body_naming_an_index_passes_unbound_and_is_refused_bound(alpha) -> None:
    body = {'query': {'terms': {'id': {'index': 'visual_search_faces', 'id': '1', 'path': 'x'}}}}
    _free_ok('POST', f'{OWN}/_search', body)
    _refused(alpha, NO_OWNER, 'POST', f'{OWN}/_search', body)


def test_search_body_naming_a_pattern_refused() -> None:
    body = {'query': {'terms': {'id': {'index': 'visual_search_*', 'id': '1', 'path': 'x'}}}}
    _free_refused('not a concrete index name', 'POST', f'{OWN}/_search', body)


def test_search_body_not_json_refused() -> None:
    _free_refused('request body is not JSON', 'POST', f'{OWN}/_search', '{nope')


def test_document_write_body_is_not_scanned_for_index_keys() -> None:
    _free_ok('PUT', f'{OWN}/_doc/x', {'index': 'visual_search_faces'})


def test_bulk_passes_unbound_and_is_refused_bound(alpha) -> None:
    body = json.dumps({'index': {'_id': '1'}}) + '\n' + json.dumps({'a': 1}) + '\n'
    _free_ok('POST', f'{OWN}/_bulk', body)
    _refused(alpha, NO_OWNER, 'POST', f'{OWN}/_bulk', body)


def test_bulk_action_overriding_the_index_to_a_pattern_refused() -> None:
    body = json.dumps({'index': {'_index': 'visual_search_*'}}) + '\n{"a": 1}\n'
    _free_refused('not a concrete index name', 'POST', f'{OWN}/_bulk', body)


def test_msearch_header_unknown_key_refused() -> None:
    body = json.dumps({'bogus': 1}) + '\n' + json.dumps({'query': {'match_all': {}}}) + '\n'
    _free_refused('msearch header key', 'POST', f'{OWN}/_msearch', body)


def test_create_index_with_aliases_refused() -> None:
    _free_refused(
        'creating an index with aliases is never allowed',
        'PUT',
        OWN,
        {'aliases': {'a': {}}},
    )


def test_create_index_without_aliases_passes_unbound() -> None:
    _free_ok('PUT', OWN, {'settings': {}})
    _free_ok('PUT', OWN, None)


def test_index_put_with_aliases_on_other_method_not_alias_checked() -> None:
    _free_ok('GET', OWN)


# --- cluster-level shapes ---------------------------------------------------


@pytest.mark.parametrize(
    ('method', 'url'),
    [
        ('GET', '/'),
        ('HEAD', '/'),
        ('GET', '/_cluster/health'),
        ('GET', '/_cluster/health?level=indices'),
        ('GET', '/_cluster/settings'),
        ('GET', '/_nodes/stats/jvm'),
    ],
)
def test_global_shapes_pass(alpha, method, url) -> None:
    _ok(alpha, method, url)


@pytest.mark.parametrize(
    ('method', 'url'),
    [('POST', '/'), ('PUT', '/_cluster/settings'), ('GET', '/_cluster/state'), ('GET', '/_all')],
)
def test_other_cluster_requests_refused(alpha, method, url) -> None:
    _refused(alpha, 'is not an allowed request shape', method, url)


# --- index-less multi-doc calls ---------------------------------------------


def test_multi_doc_bulk_with_per_line_index_passes_unbound_and_is_refused_bound(alpha) -> None:
    body = json.dumps({'index': {'_index': 'visual_search_global'}}) + '\n{"a": 1}\n'
    _free_ok('POST', '/_bulk', body)
    _refused(alpha, NO_OWNER, 'POST', '/_bulk', body)


def test_multi_doc_bulk_line_without_index_refused() -> None:
    body = json.dumps({'index': {'_id': '1'}}) + '\n{"a": 1}\n'
    _free_refused('a bulk action names no index', 'POST', '/_bulk', body)


def test_multi_doc_bulk_delete_naming_a_pattern_refused() -> None:
    body = json.dumps({'delete': {'_index': 'visual_search_*', '_id': '1'}}) + '\n'
    _free_refused('not a concrete index name', 'POST', '/_bulk', body)


def test_multi_doc_bulk_wrong_method_refused() -> None:
    _free_refused(r'GET /_bulk is not an allowed request shape', 'GET', '/_bulk')


def test_multi_doc_mget_doc_without_index_refused() -> None:
    _free_refused('an mget doc names no index', 'POST', '/_mget', {'docs': [{'_id': '1'}]})


def test_multi_doc_mget_with_indexes_passes_unbound() -> None:
    _free_ok('POST', '/_mget', {'docs': [{'_index': 'visual_search_global', '_id': '1'}]})


def test_multi_doc_msearch_header_without_index_refused() -> None:
    body = json.dumps({}) + '\n' + json.dumps({'query': {'match_all': {}}}) + '\n'
    _free_refused('an msearch header names no index', 'POST', '/_msearch', body)


def test_multi_doc_with_extra_segment_falls_through_to_refusal() -> None:
    _free_refused('is not an allowed request shape', 'POST', '/_bulk/extra')


# --- index-less search (point in time) --------------------------------------


def test_indexless_search_without_pit_refused(alpha) -> None:
    _refused(alpha, 'a search must name its index', 'POST', '/_search', {'query': {}})


def test_indexless_search_pit_id_must_be_string(alpha) -> None:
    _refused(alpha, 'a search must name its index', 'POST', '/_search', {'pit': {'id': 5}})


def test_indexless_search_pit_may_not_name_indexes(alpha) -> None:
    body = {'pit': {'id': 'p1'}, 'query': {'terms': {'x': {'index': 'visual_search_global'}}}}
    _refused(alpha, 'a point-in-time search may not name other indexes', 'POST', '/_search', body)


def test_indexless_search_known_pit_handle_passes(alpha) -> None:
    _ok(alpha, 'POST', '/_search', {'pit': {'id': 'p1'}}, handles={'p1': 'alpha'})


def test_indexless_search_unknown_pit_handle_refused(alpha) -> None:
    _refused(
        alpha,
        'unknown scroll/task handle',
        'POST',
        '/_search',
        {'pit': {'id': 'p1'}},
        handles={},
    )
    _refused(alpha, 'unknown scroll/task handle', 'POST', '/_search', {'pit': {'id': 'p1'}})


def test_indexless_search_pit_of_another_project_refused(alpha) -> None:
    _refused(
        alpha,
        'belongs to another project',
        'POST',
        '/_search',
        {'pit': {'id': 'p1'}},
        handles={'p1': 'beta'},
    )


def test_indexless_search_pit_unbound_global_handle(alpha) -> None:
    check_request('GET', '/_search', {'pit': {'id': 'p1'}}, handles={'p1': None})


def test_indexless_search_needs_get_or_post(alpha) -> None:
    _refused(alpha, 'is not an allowed request shape', 'DELETE', '/_search')


def test_delete_point_in_time_checks_ids(alpha) -> None:
    _ok(alpha, 'DELETE', '/_search/point_in_time', {'pit_id': 'p1'}, handles={'p1': 'alpha'})
    _ok(alpha, 'DELETE', '/_search/point_in_time', {'pit_id': ['p1']}, handles={'p1': 'alpha'})
    _refused(
        alpha,
        'belongs to another project',
        'DELETE',
        '/_search/point_in_time',
        {'pit_id': 'p1'},
        handles={'p1': 'beta'},
    )


def test_delete_point_in_time_without_id_refused(alpha) -> None:
    _refused(
        alpha,
        'must name the handle',
        'DELETE',
        '/_search/point_in_time',
        {},
        handles={'p1': 'alpha'},
    )


# --- scroll and task handles ------------------------------------------------


def test_scroll_id_from_url_body_and_params(alpha) -> None:
    handles = {'s1': 'alpha', 's2': 'alpha'}
    _ok(alpha, 'GET', '/_search/scroll/s1', handles=handles)
    _ok(alpha, 'POST', '/_search/scroll', {'scroll_id': 's1'}, handles=handles)
    _ok(alpha, 'POST', '/_search/scroll', {'scroll_id': ['s1', 's2']}, handles=handles)
    _ok(alpha, 'POST', '/_search/scroll', {'scroll_id': b's1'}, handles=handles)
    _ok(alpha, 'GET', '/_search/scroll', params={'scroll_id': 's2'}, handles=handles)
    _ok(alpha, 'DELETE', '/_search/scroll/s1,s2', handles=handles)


def test_scroll_without_handle_refused(alpha) -> None:
    _refused(alpha, 'must name the handle', 'POST', '/_search/scroll', {}, handles={'s1': 'alpha'})


def test_scroll_clear_all_refused(alpha) -> None:
    _refused(
        alpha,
        'clearing every scroll is never allowed',
        'DELETE',
        '/_search/scroll/_all',
        handles={'_all': 'alpha'},
    )


def test_scroll_unknown_and_foreign_handles_refused(alpha) -> None:
    _refused(
        alpha,
        'unknown scroll/task handle',
        'POST',
        '/_search/scroll',
        {'scroll_id': 'zz'},
        handles={},
    )
    _refused(
        alpha,
        'belongs to another project',
        'POST',
        '/_search/scroll',
        {'scroll_id': 's1'},
        handles={'s1': 'beta'},
    )


def test_scroll_wrong_method_or_depth_refused(alpha) -> None:
    handles = {'s1': 'alpha'}
    _refused(alpha, 'is not an allowed request shape', 'PUT', '/_search/scroll/s1', handles=handles)
    _refused(
        alpha,
        'is not an allowed request shape',
        'GET',
        '/_search/scroll/s1/extra',
        handles=handles,
    )


def test_task_lookup_checks_handle(alpha) -> None:
    _ok(alpha, 'GET', '/_tasks/t1', handles={'t1': 'alpha'})
    _refused(alpha, 'belongs to another project', 'GET', '/_tasks/t1', handles={'t1': 'beta'})
    _refused(alpha, 'unknown scroll/task handle', 'GET', '/_tasks/t1')


def test_task_lookup_other_shapes_refused(alpha) -> None:
    _refused(
        alpha, 'is not an allowed request shape', 'POST', '/_tasks/t1', handles={'t1': 'alpha'}
    )
    _refused(alpha, 'is not an allowed request shape', 'GET', '/_tasks')
    _refused(alpha, 'is not an allowed request shape', 'GET', '/_tasks/a/b', handles={'a': 'alpha'})


# --- knn warmup and _cat/indices --------------------------------------------


def test_knn_warmup_passes_unbound_and_is_refused_bound(alpha) -> None:
    _free_ok('GET', '/_plugins/_knn/warmup/visual_search_global')
    _free_ok('GET', '/_plugins/_knn/warmup/visual_search_global,visual_search_ocr')
    _refused(alpha, NO_OWNER, 'GET', '/_plugins/_knn/warmup/visual_search_faces')


def test_knn_warmup_other_shapes_refused(alpha) -> None:
    _refused(
        alpha,
        'is not an allowed request shape',
        'POST',
        '/_plugins/_knn/warmup/visual_search_global',
    )
    _refused(alpha, 'is not an allowed request shape', 'GET', '/_plugins/_knn/warmup')


def test_cat_indices_needs_the_inventory_binding(alpha) -> None:
    _refused(
        alpha,
        '_cat/indices is only for the index inventory read',
        'GET',
        '/_cat/indices/op_projects',
    )
    with bind_index_inventory_read():
        check_request('GET', '/_cat/indices/visual_search_global,op_projects', None)


def test_cat_indices_names_must_be_concrete_even_for_admin(alpha) -> None:
    with bind_index_inventory_read():
        with pytest.raises(CrossProjectAccess, match='not a concrete index name'):
            check_request('GET', '/_cat/indices/op_prj_*', None)
        with pytest.raises(CrossProjectAccess, match='is not an allowed request shape'):
            check_request('GET', '/_cat/indices', None)
        with pytest.raises(CrossProjectAccess, match='is not an allowed request shape'):
            check_request('POST', '/_cat/indices/x', None)


def test_final_refusal_names_method_and_path_without_query(alpha) -> None:
    _refused(
        alpha,
        r'^project guard refused a request \(bound .alpha.\): GET /_sql is not',
        'GET',
        '/_sql?format=json',
    )
    _refused(alpha, r'POST /_reindex is not an allowed request shape', 'POST', '/_reindex')


def test_empty_url_is_the_root_shape(alpha) -> None:
    _ok(alpha, 'GET', '')
    _refused(alpha, 'is not an allowed request shape', 'POST', '')
