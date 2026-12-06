"""The process registry reads the revision at most once per freshness window (offline, no database).

Worker loops asked ``ensure_fresh`` every 50 ms and every request asked once: 24M reads of
``deployment_counters`` in 2.3 days (audit 2026-12-05). The window caps a process at one read a window;
an unknown slug, ``refresh_strict`` and a registry built without a window still read at once.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.services.projects import registry as registry_mod
from src.services.projects.counter_watch import get_counter_watch
from src.services.projects.registry import FRESH_WINDOW_SECONDS, ProjectRegistry


class _Source:
    def __init__(self) -> None:
        self.revision = 1
        self.reads = 0
        self.records: list[ProjectRecord] = []

    def read_revision(self) -> int:
        self.reads += 1
        return self.revision

    def read_all(self) -> tuple[list[ProjectRecord], frozenset[str]]:
        return list(self.records), frozenset()

    def read_one(self, slug: str) -> ProjectRecord | None:
        return next((r for r in self.records if r.slug == slug), None)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(registry_mod.time, 'monotonic', fake)
    return fake


def test_a_hundred_calls_inside_the_window_read_the_revision_once(clock: _Clock) -> None:
    source = _Source()
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)

    async def calls() -> None:
        for _ in range(100):
            await registry.ensure_fresh()
            clock.now += FRESH_WINDOW_SECONDS / 200

    asyncio.run(calls())
    assert source.reads == 1


def test_a_call_after_the_window_reads_again_and_sees_a_moved_revision(clock: _Clock) -> None:
    source = _Source()
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)
    asyncio.run(registry.ensure_fresh())
    source.revision = 2
    clock.now += FRESH_WINDOW_SECONDS + 0.01
    asyncio.run(registry.ensure_fresh())
    assert source.reads == 2
    assert registry._revision == 2


def test_a_registry_without_a_window_reads_on_every_call(clock: _Clock) -> None:
    source = _Source()
    registry = ProjectRegistry(source)

    async def calls() -> None:
        for _ in range(5):
            await registry.ensure_fresh()

    asyncio.run(calls())
    assert source.reads == 5


def test_an_unknown_slug_inside_the_window_reads_at_once(clock: _Clock) -> None:
    source = _Source()
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)
    asyncio.run(registry.ensure_fresh())
    source.revision = 2
    source.records = [_record('created-elsewhere')]
    found = asyncio.run(registry.lookup('created-elsewhere'))
    assert found is not None
    assert found.slug == 'created-elsewhere'


def test_a_known_slug_inside_the_window_costs_no_read(clock: _Clock) -> None:
    source = _Source()
    source.records = [_record('known')]
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)
    asyncio.run(registry.refresh_strict())
    before = source.reads
    for _ in range(10):
        assert asyncio.run(registry.lookup('known')) is not None
    assert source.reads == before


def test_a_commit_of_this_process_that_bumped_a_counter_reads_again_inside_the_window(
    clock: _Clock,
) -> None:
    """A writer sees its own change at once: the create that just finished must show as ``active`` to the
    archive that follows within the window (the last-active guard counts the others from the snapshot)."""
    source = _Source()
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)
    asyncio.run(registry.ensure_fresh())
    asyncio.run(registry.ensure_fresh())
    assert source.reads == 1
    source.revision = 2
    get_counter_watch().note_local_bump()
    asyncio.run(registry.ensure_fresh())
    assert (source.reads, registry._revision) == (2, 2)
    asyncio.run(registry.ensure_fresh())
    assert source.reads == 2


def test_a_failed_read_is_not_a_fresh_read(clock: _Clock) -> None:
    class _Down(_Source):
        def read_revision(self) -> int:
            self.reads += 1
            raise ConnectionError('refused')

    source = _Down()
    registry = ProjectRegistry(source, fresh_window_s=FRESH_WINDOW_SECONDS)
    asyncio.run(registry.ensure_fresh())
    assert registry.stale
    assert not registry.refreshed
    assert source.reads == 1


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
        id=uuid.uuid4(),
    )
