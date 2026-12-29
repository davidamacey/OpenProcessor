"""SSE stats fan-out.

``_cached_stats_payload`` is a module-level, TTL-cached wrapper around
``stats_dataset`` shared by every open SSE connection. It must:

- run exactly one read for concurrent calls within the
  TTL window (no per-connection stampede), and
- read again once the TTL has expired.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import DEFAULT_SLUG, new_project_record
from src.routers.curation import pipeline_events as pe


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _reset_stats_cache() -> Iterator[None]:
    """Each test starts with a cold cache — module-level state persists
    across tests otherwise."""
    pe._stats_cache_payload = {}
    pe._stats_cache_expires_at = {}
    yield
    pe._stats_cache_payload = {}
    pe._stats_cache_expires_at = {}


@pytest.fixture(autouse=True)
def _bind_default_project() -> Iterator[None]:
    """_cached_stats_payload keys its cache by the bound project's slug."""
    with bind_project(new_project_record(DEFAULT_SLUG, base_curation_config())):
        yield


@pytest.mark.asyncio
async def test_concurrent_calls_within_ttl_run_the_read_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def _fake_stats_dataset() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)  # simulate a real round-trip
        return {'total_crops': calls}

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _fake_stats_dataset)

    results = await asyncio.gather(*(pe._cached_stats_payload() for _ in range(8)))

    assert calls == 1
    assert all(r == {'total_crops': 1} for r in results)


@pytest.mark.asyncio
async def test_new_query_issued_after_ttl_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def _fake_stats_dataset() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {'total_crops': calls}

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _fake_stats_dataset)
    monkeypatch.setattr(pe, '_STATS_CACHE_TTL_SECONDS', 0.0)  # expire immediately

    first = await pe._cached_stats_payload()
    second = await pe._cached_stats_payload()

    assert calls == 2
    assert first == {'total_crops': 1}
    assert second == {'total_crops': 2}


@pytest.mark.asyncio
async def test_within_ttl_second_call_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def _fake_stats_dataset() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {'total_crops': calls}

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _fake_stats_dataset)

    first = await pe._cached_stats_payload()
    second = await pe._cached_stats_payload()

    assert calls == 1
    assert first == second == {'total_crops': 1}


@pytest.mark.asyncio
async def test_a_read_error_is_cached_as_error_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom() -> dict[str, Any]:
        raise RuntimeError('opensearch down')

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _boom)

    payload = await pe._cached_stats_payload()
    assert 'error' in payload
    assert 'opensearch down' in payload['error']


async def _tab(slug: str) -> dict[str, Any]:
    """One SSE connection of project ``slug``."""
    with bind_project(new_project_record(slug, base_curation_config())):
        return await pe._cached_stats_payload()


@pytest.mark.asyncio
async def test_a_slow_project_does_not_block_another(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache is a per-process, per-project optimisation, not a guard of shared state:
    one project's slow aggregation must not hold up another project's tabs."""
    release_a = asyncio.Event()

    async def _stats() -> dict[str, Any]:
        from src.config.project_context import current_project

        slug = current_project().record.slug
        if slug == 'alpha':
            await release_a.wait()
        return {'project': slug}

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _stats)
    slow = asyncio.create_task(_tab('alpha'))
    await asyncio.sleep(0)

    got_b = await asyncio.wait_for(_tab('beta'), timeout=10)  # beta must not wait for alpha at all

    assert got_b == {'project': 'beta'}
    assert not slow.done()
    release_a.set()
    assert await slow == {'project': 'alpha'}


@pytest.mark.asyncio
async def test_a_cancelled_tab_does_not_cancel_the_shared_aggregation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()

    async def _stats() -> dict[str, Any]:
        await gate.wait()
        return {'ok': True}

    monkeypatch.setattr('src.routers.curation.stats.stats_dataset', _stats)
    first = asyncio.create_task(_tab('alpha'))
    second = asyncio.create_task(_tab('alpha'))
    await asyncio.sleep(0)
    first.cancel()
    gate.set()

    assert await second == {'ok': True}


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
