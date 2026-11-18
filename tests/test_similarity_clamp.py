"""A similarity of an identical vector (float32 rounds above 1.0) is clamped where computed."""

import asyncio
from typing import TYPE_CHECKING, cast

import numpy as np

from src.clients.opensearch.search import SearchMixin
from src.domain.similarity import clamp_cosine, clamp_unit_score
from src.routers.search.models import SearchResult
from src.schemas.ingest import NearDuplicateCandidate
from src.services.near_duplicates import candidates


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch


OVER = 1.0000001192092896


def test_clamps():
    assert clamp_cosine(OVER) == 1.0
    assert clamp_cosine(-OVER) == -1.0
    assert clamp_unit_score(OVER) == 1.0
    assert clamp_unit_score(-1e-9) == 0.0
    assert clamp_unit_score(0.4) == 0.4


class _Client:
    def __init__(self, hits):
        self._hits = hits

    async def search(self, index, body):
        return {'hits': {'hits': self._hits}}

    async def msearch(self, body):
        return {'responses': [{'hits': {'hits': self._hits}}]}


def test_search_result_accepts_identical_vector_score():
    hit = {'_score': OVER, '_source': {'image_id': 'a', 'embedding': [1.0]}}
    mixin = SearchMixin.__new__(SearchMixin)
    mixin.client = cast('AsyncOpenSearch', _Client([hit]))
    rows = asyncio.run(mixin._search_index('idx', 'embedding', np.asarray([1.0], dtype=np.float32)))
    assert SearchResult(image_id='a', score=rows[0]['score']).score == 1.0


def test_near_duplicate_candidate_accepts_identical_vector():
    vec = np.random.default_rng(0).normal(size=(3, 512)).astype(np.float32)[2]
    unit = candidates.unit_rows([vec])[0]
    stored = vec.tolist()
    hit = {'_id': 'b', '_source': {'global_embedding': stored}}
    client = _Client([hit])
    members = {'a': unit}
    edges = asyncio.run(
        candidates.knn_edges(
            cast('AsyncOpenSearch', client),
            index='i',
            field='global_embedding',
            members=members,
            k=1,
            min_cosine=0.9,
        )
    )
    assert edges
    cosine = edges[0][2]
    assert cosine <= 1.0
    assert NearDuplicateCandidate(image_id='b', cosine=cosine).cosine <= 1.0


def test_exact_edges_clamped(monkeypatch):
    class _Index:
        def add(self, mat):
            pass

        def search(self, mat, width):
            return np.asarray([[OVER, OVER], [OVER, OVER]], np.float32), np.asarray(
                [[0, 1], [1, 0]]
            )

    monkeypatch.setattr(candidates, '_flat_index', lambda dim, use_gpu: _Index())
    edges = candidates.exact_edges(['a', 'b'], np.ones((2, 3), np.float32), k=1, min_cosine=0.5)
    assert [e[2] for e in edges] == [1.0]
