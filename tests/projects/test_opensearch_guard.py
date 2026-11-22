"""The OpenSearch project guard (§2.4): no project owns a search index, so a request that names
any index is refused while a project is bound, and passes for unbound code (the core routes and
scripts) when the name is concrete."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, resources_for_new
from src.services.projects.guard import ProjectGuardedTransport
from src.services.projects.guard_errors import (
    CrossProjectAccess,
    ProjectReadOnly,
    cross_project_access_count,
)
from src.services.projects.guard_policy import check_request


# These tests are about binding itself: no autouse `default` binding.
pytestmark = pytest.mark.unbound

INDEX = 'visual_search_global'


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


def test_unbound_code_may_name_a_concrete_index() -> None:
    check_request('GET', f'/{INDEX}/_search', None)
    check_request('GET', '/op_projects/_doc/project:default', None)
    check_request('GET', f'/{INDEX}/_doc/x', None)


def test_a_bound_project_naming_any_index_is_refused(alpha) -> None:
    before = cross_project_access_count()
    with (
        bind_project(alpha),
        pytest.raises(CrossProjectAccess, match='no project owns a search index'),
    ):
        check_request('GET', f'/{INDEX}/_doc/x', None)
    assert cross_project_access_count() == before + 1


def test_a_bound_project_cannot_name_a_former_project_index_either(alpha) -> None:
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match='no project owns'):
        check_request('GET', '/op_prj_alpha__items/_doc/x', None)


def test_wildcard_rejected(alpha) -> None:
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match='not a concrete index name'):
        check_request('GET', '/*/_search', None)
    with pytest.raises(CrossProjectAccess, match='not a concrete index name'):
        check_request('GET', '/*/_search', None)


def test_all_rejected(alpha) -> None:
    with bind_project(alpha), pytest.raises(CrossProjectAccess):
        check_request('GET', '/_all/_search', None)
    with pytest.raises(CrossProjectAccess):
        check_request('GET', '/_all/_search', None)


def test_read_only_binding_rejects_write(alpha) -> None:
    with bind_project(alpha, read_only=True), pytest.raises(ProjectReadOnly):
        check_request('PUT', f'/{INDEX}/_doc/x', b'{}')


def test_read_only_binding_read_is_still_refused_as_no_owner(alpha) -> None:
    with (
        bind_project(alpha, read_only=True),
        pytest.raises(CrossProjectAccess, match='no project owns'),
    ):
        check_request('GET', f'/{INDEX}/_doc/x', None)


def test_bulk_body_index_is_checked_like_the_url(alpha) -> None:
    body = b'{"index": {"_index": "visual_search_faces", "_id": "x"}}\n{"class_id": 0}\n'
    check_request('POST', '/_bulk', body)
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match='no project owns'):
        check_request('POST', '/_bulk', body)


def test_msearch_body_index_is_checked_like_the_url(alpha) -> None:
    body = b'{"index": "visual_search_faces"}\n{"query": {"match_all": {}}}\n'
    check_request('POST', '/_msearch', body)
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match='no project owns'):
        check_request('POST', '/_msearch', body)


def test_mget_body_index_is_checked_like_the_url(alpha) -> None:
    body = b'{"docs": [{"_index": "visual_search_faces", "_id": "x"}]}'
    check_request('POST', '/_mget', body)
    with bind_project(alpha), pytest.raises(CrossProjectAccess, match='no project owns'):
        check_request('POST', '/_mget', body)


def test_update_by_query_on_a_concrete_index_passes_unbound() -> None:
    check_request('POST', f'/{INDEX}/_update_by_query', b'{}')


def test_guarded_transport_delegates_and_checks(alpha) -> None:
    calls: list[tuple[str, str]] = []

    class _InnerTransport:
        async def perform_request(self, method, url, params=None, body=None, **kwargs):
            calls.append((method, url))
            return {'ok': True}

    guarded = ProjectGuardedTransport(_InnerTransport())

    async def _run() -> None:
        assert await guarded.perform_request('GET', f'/{INDEX}/_doc/x') == {'ok': True}
        with bind_project(alpha), pytest.raises(CrossProjectAccess):
            await guarded.perform_request('GET', f'/{INDEX}/_doc/x')

    asyncio.run(_run())
    assert calls == [('GET', f'/{INDEX}/_doc/x')]


def _bulk(n_items: int, index: str) -> bytes:
    """An ingest-shaped bulk body: an action line, then a document with a vector."""
    doc = '{"crop_id": "c", "pe_embedding": [' + ', '.join(['0.25'] * 1024) + ']}'
    action = f'{{"create": {{"_index": "{index}", "_id": "x"}}}}'
    return ('\n'.join([action, doc] * n_items) + '\n').encode()


def test_bulk_document_lines_are_not_parsed(monkeypatch) -> None:
    from src.services.projects import guard_parse

    parsed: list[int] = []
    real_loads = guard_parse.json.loads

    def counting_loads(text, *args, **kwargs):
        parsed.append(len(text))
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(guard_parse.json, 'loads', counting_loads)
    check_request('POST', '/_bulk', _bulk(6, INDEX))
    assert len(parsed) == 6  # one action line per item
    assert max(parsed) < 200  # none of the 8 KB document lines


def test_bulk_second_action_naming_a_pattern_is_still_rejected() -> None:
    with pytest.raises(CrossProjectAccess, match='not a concrete index name'):
        check_request('POST', '/_bulk', _bulk(1, INDEX) + _bulk(1, 'visual_search_*'))


def test_bulk_delete_has_no_document_line() -> None:
    body = (
        b'{"delete": {"_index": "visual_search_global", "_id": "x"}}\n'
        b'{"delete": {"_index": "visual_search_*", "_id": "y"}}\n'
    )
    with pytest.raises(CrossProjectAccess):
        check_request('POST', '/_bulk', body)


def test_bulk_document_line_that_is_not_an_object_is_refused() -> None:
    body = b'{"index": {"_index": "visual_search_global", "_id": "x"}}\nnot json\n'
    with pytest.raises(CrossProjectAccess):
        check_request('POST', '/_bulk', body)


def test_bulk_action_line_that_is_not_json_is_refused() -> None:
    with pytest.raises(CrossProjectAccess):
        check_request('POST', '/_bulk', b'oops\n{}\n')
