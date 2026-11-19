"""A fake OpenSearch with three items indexes: what the analysis-settings step issues, no more.

``install(root)`` keeps the signature of the 0.6.0 fixture helper it replaces; ``root`` is unused
because the fake holds no files. Every call is recorded in ``calls``.
"""

from __future__ import annotations

import copy
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import NotFoundError, RequestError


if TYPE_CHECKING:
    from pathlib import Path

ITEMS_INDEXES = ('op_prj_default__items', 'op_prj_demo__items', 'op_prj_lean__items')


class _Indices:
    def __init__(self, fake: FakeOpenSearch) -> None:
        self._fake = fake

    async def get_settings(self, index: str) -> dict[str, Any]:
        self._fake.calls.append('indices.get_settings')
        return {index: {'settings': copy.deepcopy(self._fake.index(index)['settings'])}}

    async def stats(self, index: str, metric: str) -> dict[str, Any]:
        self._fake.calls.append('indices.stats')
        docs = len(self._fake.index(index)['docs'])
        primaries = {'docs': {'count': docs}, 'store': {'size_in_bytes': docs * 1024}}
        return {'_all': {'primaries': primaries}}

    async def close(self, index: str) -> None:
        self._fake.calls.append('indices.close')
        self._fake.index(index)
        self._fake.closed.add(index)

    async def open(self, index: str) -> None:
        self._fake.calls.append('indices.open')
        self._fake.closed.discard(index)

    async def put_settings(self, index: str, body: dict[str, Any]) -> None:
        self._fake.calls.append('indices.put_settings')
        if self._fake.refuse_settings:
            raise RequestError(400, 'illegal_argument_exception', 'settings refused')
        if index not in self._fake.closed:
            raise RequestError(400, 'illegal_argument_exception', 'the index must be closed')
        self._fake.index(index)['settings'].setdefault('index', {}).update(body['index'])

    async def analyze(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        self._fake.calls.append('indices.analyze')
        analysis = self._fake.index(index)['settings'].get('index', {}).get('analysis', {})
        if body['normalizer'] not in analysis.get('normalizer', {}):
            raise ValueError('no such normalizer')
        folded = unicodedata.normalize('NFKD', body['text']).encode('ascii', 'ignore').decode()
        token = ''.join(c for c in folded if c.isalnum()).upper()
        return {'tokens': [{'token': token}]}


class _Cluster:
    def __init__(self, fake: FakeOpenSearch) -> None:
        self._fake = fake

    async def health(self, index: str, wait_for_status: str, timeout: int) -> dict[str, Any]:
        self._fake.calls.append('cluster.health')
        return {'status': 'green', 'timed_out': False}


@dataclass
class FakeOpenSearch:
    indexes: dict[str, dict[str, Any]]
    calls: list[str] = field(default_factory=list)
    closed: set[str] = field(default_factory=set)
    refuse_settings: bool = False

    def __post_init__(self) -> None:
        self.indices = _Indices(self)
        self.cluster = _Cluster(self)

    def index(self, name: str) -> dict[str, Any]:
        if name not in self.indexes:
            raise NotFoundError(404, 'index_not_found_exception', name)
        return self.indexes[name]


@dataclass
class FakeInstall:
    os: FakeOpenSearch


def install(root: Path) -> FakeInstall:
    indexes = {
        name: {
            'mappings': {},
            'settings': {'index': {'number_of_replicas': 0, 'number_of_shards': 1}},
            'docs': {},
        }
        for name in ITEMS_INDEXES
    }
    return FakeInstall(os=FakeOpenSearch(indexes))
