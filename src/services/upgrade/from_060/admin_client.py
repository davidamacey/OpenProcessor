"""The OpenSearch access of ``db verify`` and the index migration: an unguarded admin client.

The project guard (``src.services.projects.guard``) refuses any request that reaches a project's
index from outside the project and refuses the global control indexes while a project is bound;
``db verify`` reads every project's indexes, so it builds its own client (an allowed
construction site of ``tests/projects/test_no_frozen_project_config.py``) and narrows it:

* :class:`ControlReader` can issue only ``GET`` of a document, ``search`` with ``search_after``
  and ``HEAD`` of an index. It has no other method.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from opensearchpy import AsyncOpenSearch

from src.clients.opensearch.serializer import OrjsonSerializer
from src.config.env import env_optional_str


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PAGE_SIZE = 1000


def build_client(url: str | None = None) -> AsyncOpenSearch:
    """An ``AsyncOpenSearch`` with no project guard, for ``db verify`` and the index migration."""
    return AsyncOpenSearch(
        hosts=[url or env_optional_str('OPENSEARCH_URL') or 'http://localhost:9200'],
        use_ssl=False,
        serializer=OrjsonSerializer(),
        timeout=60,
    )


class ControlReader:
    """Read-only view of OpenSearch: documents and existence."""

    def __init__(self, client: Any) -> None:
        self._client = client

    async def index_exists(self, name: str) -> bool:
        return bool(await self._client.indices.exists(index=name))

    async def get_field(self, name: str, ids: list[str], field: str) -> dict[str, Any]:
        """``{id: value of field}`` for the documents of ``ids`` that exist and have the field
        (one ``mget`` of that single ``_source`` field)."""
        resp = await self._client.mget(index=name, body={'ids': ids}, _source_includes=[field])
        return {
            str(d['_id']): d['_source'][field]
            for d in resp['docs']
            if d.get('found') and field in (d.get('_source') or {})
        }

    async def iter_docs(self, name: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Every document as ``(id, source)``, paged with ``search_after`` on ``_doc``."""
        after: list[Any] | None = None
        while True:
            body: dict[str, Any] = {
                'size': PAGE_SIZE,
                'sort': [{'_doc': 'asc'}],
                'query': {'match_all': {}},
            }
            if after is not None:
                body['search_after'] = after
            hits = (await self._client.search(index=name, body=body))['hits']['hits']
            for hit in hits:
                yield str(hit['_id']), hit['_source']
            if len(hits) < PAGE_SIZE:
                return
            after = hits[-1]['sort']
