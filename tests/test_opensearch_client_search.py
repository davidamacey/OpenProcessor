"""Core visual-search indexes
must not fail open.

Nothing called ``OpenSearchClient.create_all_indexes()`` at startup, so on
a fresh install the first ``POST /ingest`` auto-created each core
``visual_search_*`` index with OpenSearch's dynamic mapping instead
(``"global_embedding": {"type": "float"}``, not ``knn_vector``). Every
k-NN search against that index then failed with an OpenSearch error
("Field 'global_embedding' is not knn_vector type"), which
``_search_index`` swallowed into an empty list -- indistinguishable from
"no similar images", returned as ``status: success`` by the router.

Two things are tested here without a real OpenSearch:

1. ``_search_index`` raises :class:`IndexMappingError` for that specific
   error class and ``UpstreamError`` for any other search failure.
2. ``OpenSearchClient.create_all_indexes()`` is idempotent (a no-op
   against an index that already exists), so calling it on every startup
   -- the actual fix in ``src/app/factory.py`` -- is safe.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.clients.opensearch.client import OpenSearchClient
from src.clients.opensearch.names import IndexMappingError, IndexName
from src.services.core_encoder import core_index_spec
from src.utils.upstream_errors import UpstreamError


@pytest.fixture
def client() -> OpenSearchClient:
    os_client = OpenSearchClient(hosts=['http://localhost:9200'], core=core_index_spec())
    os_client.client = MagicMock()
    os_client.client.indices = MagicMock()
    os_client.client.indices.put_mapping = AsyncMock()
    return os_client


class TestSearchIndexSurfacesMappingErrors:
    @pytest.mark.asyncio
    async def test_knn_vector_mapping_error_is_raised_not_swallowed(
        self, client: OpenSearchClient
    ) -> None:
        client.client.search = AsyncMock(
            side_effect=RuntimeError(
                "Field 'global_embedding' is not knn_vector type. "
                'ScriptScoreQueryBuilder does not support ...'
            )
        )
        with pytest.raises(IndexMappingError, match='global_embedding'):
            await client.search_global(np.zeros(512, dtype=np.float32), top_k=5)

    @pytest.mark.asyncio
    async def test_an_unrelated_search_failure_is_an_upstream_error(
        self, client: OpenSearchClient
    ) -> None:
        """A timeout or refused connection is an outage, not "no similar
        images": it raises ``UpstreamError`` instead of returning ``[]``."""
        client.client.search = AsyncMock(side_effect=ConnectionError('connection refused'))
        with pytest.raises(UpstreamError):
            await client.search_global(np.zeros(512, dtype=np.float32), top_k=5)

    @pytest.mark.asyncio
    async def test_a_healthy_index_returns_real_results(self, client: OpenSearchClient) -> None:
        client.client.search = AsyncMock(
            return_value={
                'hits': {
                    'hits': [
                        {'_score': 0.98, '_source': {'image_id': 'abc', 'global_embedding': []}}
                    ]
                }
            }
        )
        results = await client.search_global(np.zeros(512, dtype=np.float32), top_k=5)
        assert results == [{'score': 0.98, 'image_id': 'abc'}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'search_method',
        ['search_global', 'search_vehicles', 'search_people', 'search_faces'],
    )
    async def test_every_core_knn_search_method_surfaces_the_mapping_error(
        self, client: OpenSearchClient, search_method: str
    ) -> None:
        """All four core indexes route through the same _search_index
        helper, so the fix covers all of them, not just visual_search_global."""
        client.client.search = AsyncMock(
            side_effect=RuntimeError("Field 'embedding' is not knn_vector type")
        )
        method = getattr(client, search_method)
        with pytest.raises(IndexMappingError):
            await method(np.zeros(512, dtype=np.float32), top_k=5)

    @pytest.mark.asyncio
    async def test_a_query_of_the_wrong_width_is_a_mapping_error_not_an_outage(
        self, client: OpenSearchClient
    ) -> None:
        """A face index created at another width than the query's (k-NN plugin's own message,
        KNNQueryBuilder) is a stale mapping to rebuild, not a 503 "opensearch unavailable"."""
        client.client.search = AsyncMock(
            side_effect=RuntimeError(
                'Query vector has invalid dimension: 512. Dimension should be: 1024'
            )
        )
        with pytest.raises(IndexMappingError, match='visual_search_faces'):
            await client.search_faces(np.zeros(512, dtype=np.float32), top_k=5)


def _existing_with_current_stamps(client: OpenSearchClient) -> None:
    """The cluster already holds every index, each stamped as the running encoder stamps it."""
    spec = client.core
    assert spec is not None

    async def mapping(index: str) -> dict:
        stamp = spec.frame_stamp if index == IndexName.GLOBAL.value else spec.crop_stamp
        return {index: {'mappings': {'_meta': {'space': stamp}}}}

    client.client.indices.exists = AsyncMock(return_value=True)
    client.client.indices.get_mapping = AsyncMock(side_effect=mapping)


class TestCreateAllIndexesIsIdempotent:
    @pytest.mark.asyncio
    async def test_an_existing_index_is_left_alone_by_default(
        self, client: OpenSearchClient
    ) -> None:
        _existing_with_current_stamps(client)
        client.client.indices.create = AsyncMock()
        results = await client.create_all_indexes(force_recreate=False)
        assert all(results.values()), results
        client.client.indices.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_existing_global_index_gains_the_near_duplicate_fields(
        self, client: OpenSearchClient
    ) -> None:
        """An index from an earlier version has none of them (a field can be added, not changed)."""
        _existing_with_current_stamps(client)
        await client.create_global_index()
        client.client.indices.put_mapping.assert_awaited_once()
        call = client.client.indices.put_mapping.await_args
        assert call.kwargs['index'] == IndexName.GLOBAL.value
        assert set(call.kwargs['body']['properties']) == {
            'near_dup_group_id',
            'near_dup_is_representative',
            'near_dup_group_size',
            'near_dup_cosine_to_rep',
            'near_dup_run_id',
        }

    @pytest.mark.asyncio
    async def test_a_missing_index_is_created(self, client: OpenSearchClient) -> None:
        client.client.indices.exists = AsyncMock(return_value=False)
        client.client.indices.create = AsyncMock(return_value={'acknowledged': True})
        results = await client.create_all_indexes(force_recreate=False)
        assert all(results.values()), results
        assert client.client.indices.create.call_count == len(IndexName)


class TestIndexCreation:
    """Found live: OpenSearch 3.6 rejected the OCR index (ngram diff 2 > the
    default max_ngram_diff of 1), so it never existed; and the N API workers
    racing to create the same index logged the loser's
    ``resource_already_exists_exception`` as an error."""

    @pytest.mark.asyncio
    async def test_ocr_index_allows_its_ngram_filter_width(self, client: OpenSearchClient) -> None:
        client.client.indices.exists = AsyncMock(return_value=False)
        client.client.indices.create = AsyncMock()

        assert await client.create_ocr_index() is True

        call = client.client.indices.create.await_args
        assert call is not None
        body = call.kwargs['body']
        ngram = body['settings']['analysis']['filter']['trigram_filter']
        allowed = body['settings']['index']['max_ngram_diff']
        assert ngram['max_gram'] - ngram['min_gram'] <= allowed

    @pytest.mark.asyncio
    async def test_losing_the_create_race_is_success(
        self, client: OpenSearchClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        from opensearchpy.exceptions import RequestError

        client.client.indices.exists = AsyncMock(return_value=False)
        client.client.indices.create = AsyncMock(
            side_effect=RequestError(400, 'resource_already_exists_exception', {})
        )

        with caplog.at_level('ERROR'):
            assert await client.create_global_index() is True
        assert not [r for r in caplog.records if r.levelname == 'ERROR']

    @pytest.mark.asyncio
    async def test_other_create_errors_still_fail(self, client: OpenSearchClient) -> None:
        from opensearchpy.exceptions import RequestError

        client.client.indices.exists = AsyncMock(return_value=False)
        client.client.indices.create = AsyncMock(
            side_effect=RequestError(400, 'illegal_argument_exception', {})
        )

        assert await client.create_global_index() is False


class TestIndexStats:
    """Found live: ``GET /query/stats`` reported 0 documents for every index
    (the client returned ``total_documents``; the router reads
    ``doc_count``) and never listed the OCR index."""

    @pytest.mark.asyncio
    async def test_every_core_index_reports_the_shape_the_router_reads(
        self, client: OpenSearchClient
    ) -> None:
        client.client.indices.exists = AsyncMock(return_value=True)
        client.client.count = AsyncMock(return_value={'count': 7})
        client.client.indices.stats = AsyncMock(
            return_value={'_all': {'primaries': {'store': {'size_in_bytes': 2048}}}}
        )

        stats = await client.get_all_index_stats()

        assert set(stats) == {index.value for index in IndexName}
        assert IndexName.OCR.value in stats
        for entry in stats.values():
            assert entry == {'exists': True, 'doc_count': 7, 'size_bytes': 2048}

    @pytest.mark.asyncio
    async def test_a_missing_index_reports_zero(self, client: OpenSearchClient) -> None:
        client.client.indices.exists = AsyncMock(return_value=False)

        stats = await client.get_all_index_stats()

        assert stats[IndexName.GLOBAL.value] == {'exists': False, 'doc_count': 0, 'size_bytes': 0}


class TestOcrSearch:
    """Found live: ``POST /ocr/search`` queried ``full_text``/``texts`` -- fields
    the OCR index does not have -- and ``/search/ocr`` read keys the client
    never returned, so OCR search matched nothing useful."""

    @pytest.mark.asyncio
    async def test_queries_the_text_fields_the_index_has(self, client: OpenSearchClient) -> None:
        client.client.search = AsyncMock(
            return_value={
                'hits': {
                    'hits': [
                        {
                            '_score': 1.5,
                            '_source': {
                                'image_id': 'img-1',
                                'image_path': 'a.jpg',
                                'text': 'CAUTION',
                                'box_normalized': [0.1, 0.2, 0.3, 0.4],
                            },
                        }
                    ]
                },
                'aggregations': {'images': {'value': 7}},
            }
        )

        results, total = await client.search_ocr_page('caution', offset=20, size=10)

        call = client.client.search.await_args
        assert call is not None
        body = call.kwargs['body']
        assert body['from'] == 20
        assert body['size'] == 10
        assert 'match' in body['query']['bool']['should'][0]
        assert 'text' in body['query']['bool']['should'][0]['match']
        assert total == 7
        assert results[0]['text'] == 'CAUTION'
        assert results[0]['image_id'] == 'img-1'
        assert results[0]['box_normalized'] == [0.1, 0.2, 0.3, 0.4]

    @pytest.mark.asyncio
    async def test_exact_matches_the_whole_line_only(self, client: OpenSearchClient) -> None:
        client.client.search = AsyncMock(return_value={'hits': {'hits': []}})

        await client.search_ocr_page('STOP', exact=True)

        call = client.client.search.await_args
        assert call is not None
        body = call.kwargs['body']
        assert body['query']['bool']['should'] == [{'term': {'text_raw': {'value': 'STOP'}}}]


class TestFilteredKnnIsAnEfficientFilter:
    """The class and cluster filters sit inside the ``knn`` clause (OpenSearch efficient
    filtering), so a restrictive filter still returns ``k`` hits."""

    @staticmethod
    async def _body(client: OpenSearchClient, **kwargs) -> dict:
        client.client.search = AsyncMock(return_value={'hits': {'hits': []}})
        await client._search_index(
            'visual_search_global', 'global_embedding', np.zeros(4, dtype=np.float32), **kwargs
        )
        return client.client.search.call_args.kwargs['body']

    @pytest.mark.asyncio
    async def test_class_filter_is_inside_the_knn_clause(self, client: OpenSearchClient) -> None:
        body = await self._body(client, top_k=10, class_filter=[2], min_score=0.5)
        knn = body['query']['knn']['global_embedding']
        assert knn['filter'] == {'terms': {'class_id': [2]}}
        assert 'bool' not in body['query']
        assert body['min_score'] == 0.5

    @pytest.mark.asyncio
    async def test_both_filters_combine_inside_the_knn_clause(
        self, client: OpenSearchClient
    ) -> None:
        body = await self._body(client, top_k=10, class_filter=[2], cluster_ids=[7])
        knn = body['query']['knn']['global_embedding']
        assert knn['filter'] == {
            'bool': {'filter': [{'terms': {'class_id': [2]}}, {'terms': {'cluster_id': [7]}}]}
        }

    @pytest.mark.asyncio
    async def test_no_filter_builds_the_plain_knn_body(self, client: OpenSearchClient) -> None:
        body = await self._body(client, top_k=10)
        assert body == {
            'size': 10,
            'query': {'knn': {'global_embedding': {'vector': [0.0] * 4, 'k': 10}}},
        }
