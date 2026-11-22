"""The OpenSearch project guard: a transport-level wrapper that refuses
every request that is not one of the shapes the codebase really sends.

It fails **closed by construction**: there is no list of bad shapes to
keep up to date. A request passes only if it matches an allowlisted shape
(index-scoped document/search/by-query/bulk/indices calls, a handful of
read-only cluster facts, and the scroll/task handles those calls hand
out), and every index it names -- in the URL, in a multi-doc body line,
or anywhere in a search body -- is a concrete name. Everything else
raises :class:`CrossProjectAccess`: index-less searches, wildcards and
patterns, ``_all``, aliases, ``_reindex``, ``_sql``/``_ppl``, snapshots,
remote-cluster names, and any body that reaches an index it did not name.

No project owns a search index: the per-project indexes are gone, so a
request made while a project is bound and naming any index is refused.
Unbound code (the non-curation ``visual_search_*`` routers and scripts)
may name any concrete index.

Installed on the shared client at construction
(``src.clients.opensearch.client.OpenSearchClient``) and on every script
client (:func:`make_script_opensearch`). A static test
(``tests/projects/test_no_frozen_project_config.py``) forbids
constructing ``AsyncOpenSearch(...)`` / ``OpenSearch(...)`` anywhere else.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from src.config.project_context import try_current_project
from src.services.projects.guard_policy import check_request


# --- The transport wrapper ----------------------------------------------------

_HANDLE_CAPACITY = 4096


class ProjectGuardedTransport:
    """Wraps an ``opensearchpy`` transport's ``perform_request`` with
    :func:`check_request`. Installed once per client by
    :func:`install_project_guard`."""

    project_guarded = True

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._handles: OrderedDict[str, str | None] = OrderedDict()

    def _remember(self, result: Any) -> None:
        if not isinstance(result, dict):
            return
        bound = try_current_project()
        slug = bound.record.slug if bound is not None else None
        for key in ('_scroll_id', 'task', 'pit_id'):
            handle = result.get(key)
            if isinstance(handle, str):
                self._handles[handle] = slug
                self._handles.move_to_end(handle)
        while len(self._handles) > _HANDLE_CAPACITY:
            self._handles.popitem(last=False)

    async def perform_request(
        self,
        method: str,
        url: str,
        params: Any = None,
        body: Any = None,
        **kwargs: Any,
    ) -> Any:
        check_request(method, url, body, params=params, handles=self._handles)
        result = await self._inner.perform_request(method, url, params=params, body=body, **kwargs)
        self._remember(result)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install_project_guard(client: Any) -> None:
    """Idempotently wrap ``client.transport`` with the project guard."""
    if getattr(client.transport, 'project_guarded', False):
        return
    client.transport = ProjectGuardedTransport(client.transport)


def make_script_opensearch(hosts: list[str], **kwargs: Any) -> Any:
    """The one factory for script / worker OpenSearch clients: an
    ``AsyncOpenSearch`` with the project guard installed."""
    from opensearchpy import AsyncOpenSearch

    from src.clients.opensearch.serializer import OrjsonSerializer

    kwargs.setdefault('use_ssl', False)
    kwargs.setdefault('serializer', OrjsonSerializer())
    client = AsyncOpenSearch(hosts=hosts, **kwargs)
    install_project_guard(client)
    return client


async def make_curation_opensearch() -> Any:
    """The raw ``AsyncOpenSearch`` behind the shared client
    (``src.core.dependencies.get_opensearch()``). The guard is installed
    when that client is constructed; this only unwraps it."""
    from src.core.dependencies import get_opensearch

    wrapper = await get_opensearch()
    raw: Any = getattr(wrapper, 'client', wrapper)
    if not getattr(raw.transport, 'project_guarded', False):
        install_project_guard(raw)
    return raw
