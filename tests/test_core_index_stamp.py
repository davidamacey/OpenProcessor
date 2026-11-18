"""The core indexes are stamped with their encoder's space and never mixed.

A fake OpenSearch client holds one index with a stamp and a document count; the real
``_create_index`` and the real start-up probe run against it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from scripts.opensearch import migrate
from src.app import startup_gate
from src.clients.opensearch.indexes import (
    CORE_REINDEX_STEP,
    CoreIndexEncoderMismatchError,
    IndexesMixin,
    stamp_mismatch,
)
from src.config.settings import TritonModelConfig
from src.db.schema_check import ProbeFailed
from src.services.core_encoder import core_index_spec


PE_FRAME = 'pe_core_l14_336_v1@core:global_embedding'
CLIP_FRAME = 'mobileclip2_s2_v1@core:global_embedding'


class _Store:
    """The index state of a fake cluster: name -> (stamp or None, documents)."""

    def __init__(self, indexes: dict[str, tuple[str | None, int]]) -> None:
        self.indexes = dict(indexes)
        self.deleted: list[str] = []
        self.created: list[str] = []
        self.indices = SimpleNamespace(
            exists=self._exists,
            get_mapping=self._mapping,
            put_mapping=self._put_mapping,
            delete=self._delete,
            create=self._create,
        )

    async def _exists(self, index: str) -> bool:
        return index in self.indexes

    async def _mapping(self, index: str) -> dict[str, Any]:
        stamp = self.indexes[index][0]
        meta = {'_meta': {'space': stamp}} if stamp else {}
        return {index: {'mappings': {**meta, 'properties': {}}}}

    async def count(self, index: str) -> dict[str, int]:
        return {'count': self.indexes[index][1]}

    async def _put_mapping(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def _delete(self, index: str) -> None:
        self.deleted.append(index)
        del self.indexes[index]

    async def _create(self, index: str, body: dict[str, Any]) -> None:
        self.created.append(index)
        self.indexes[index] = (body['mappings'].get('_meta', {}).get('space'), 0)


class _Client(IndexesMixin):
    def __init__(self, store: _Store) -> None:
        self.client: Any = store
        self.core = core_index_spec()


def _set(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)


@pytest.mark.asyncio
async def test_the_same_stamp_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, 'pe')
    store = _Store({'visual_search_global': (PE_FRAME, 40)})
    assert await _Client(store).create_global_index() is True
    assert store.deleted == store.created == []


@pytest.mark.asyncio
async def test_another_stamp_with_documents_refuses_naming_both_spaces_and_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, 'mobileclip')
    store = _Store({'visual_search_global': (PE_FRAME, 40)})
    with pytest.raises(CoreIndexEncoderMismatchError) as caught:
        await _Client(store).create_global_index()
    text = str(caught.value)
    assert 'hold vectors of pe_core_l14_336_v1,' in text
    assert 'OP_CORE_ENCODER=mobileclip makes mobileclip2_s2_v1' in text
    assert CORE_REINDEX_STEP in text
    assert 'ingest the photos again' in text
    assert store.deleted == []


@pytest.mark.asyncio
async def test_no_stamp_with_documents_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, 'pe')
    store = _Store({'visual_search_global': (None, 3)})
    with pytest.raises(CoreIndexEncoderMismatchError, match='no recorded encoder'):
        await _Client(store).create_global_index()


@pytest.mark.asyncio
@pytest.mark.parametrize('stamp', [PE_FRAME, None])
async def test_an_empty_index_of_another_stamp_is_recreated(
    monkeypatch: pytest.MonkeyPatch, stamp: str | None
) -> None:
    _set(monkeypatch, 'mobileclip')
    store = _Store({'visual_search_global': (stamp, 0)})
    assert await _Client(store).create_global_index() is True
    assert store.deleted == store.created == ['visual_search_global']
    assert store.indexes['visual_search_global'][0] == CLIP_FRAME


@pytest.mark.asyncio
async def test_the_step_recreates_the_five_core_indexes(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, 'mobileclip')
    monkeypatch.setattr('src.clients.opensearch.indexes.faces_enabled', lambda: True)
    names = [
        'visual_search_global',
        'visual_search_vehicles',
        'visual_search_people',
        'visual_search_faces',
        'visual_search_ocr',
    ]
    store = _Store(dict.fromkeys(names, (PE_FRAME, 9)))

    class _Full(_Client):
        async def close(self) -> None:
            return None

    monkeypatch.setattr(migrate, 'OpenSearchClient', lambda **_kw: _Full(store))
    created = await migrate.run_core_indexes_step()
    assert sorted(created) == sorted(names)
    assert all(created.values())
    assert sorted(store.deleted) == sorted(names)
    assert sorted(store.created) == sorted(names)
    assert store.indexes['visual_search_global'][0] == CLIP_FRAME


def test_stamp_mismatch_is_none_for_equal_stamps_and_for_an_empty_index() -> None:
    assert stamp_mismatch(PE_FRAME, PE_FRAME, 'pe', documents=5) is None
    assert stamp_mismatch(None, PE_FRAME, 'pe', documents=0) is None
    assert stamp_mismatch(None, PE_FRAME, 'pe', documents=1) is not None


class _Http:
    """``httpx.get`` for the start-up probe: the global index's mapping and count."""

    def __init__(self, stamp: str | None, documents: int, status: int = 200) -> None:
        self.stamp, self.documents, self.status = stamp, documents, status

    def __call__(self, url: str, timeout: float) -> httpx.Response:
        req = httpx.Request('GET', url)
        if self.status != 200:
            return httpx.Response(self.status, request=req)
        if url.endswith('/_count'):
            return httpx.Response(200, json={'count': self.documents}, request=req)
        meta = {'_meta': {'space': self.stamp}} if self.stamp else {}
        body = {'visual_search_global': {'mappings': meta}}
        return httpx.Response(200, json=body, request=req)


def _probe(monkeypatch: pytest.MonkeyPatch, http: _Http) -> None:
    monkeypatch.setattr(startup_gate.httpx, 'get', http)
    startup_gate._core_index_encoder_probe('http://os:9200')()


def test_the_start_probe_passes_for_the_same_stamp_an_empty_index_and_a_missing_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, 'pe')
    _probe(monkeypatch, _Http(PE_FRAME, 40))
    _probe(monkeypatch, _Http(CLIP_FRAME, 0))
    _probe(monkeypatch, _Http(None, 0, status=404))


def test_the_start_probe_refuses_another_stamp_with_the_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, 'pe')
    with pytest.raises(
        CoreIndexEncoderMismatchError, match='OP_CORE_ENCODER=pe makes pe_core_l14_336_v1'
    ):
        _probe(monkeypatch, _Http(CLIP_FRAME, 40))


def test_the_start_probe_retries_when_opensearch_answers_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, 'pe')
    with pytest.raises(ProbeFailed):
        _probe(monkeypatch, _Http(None, 0, status=503))
