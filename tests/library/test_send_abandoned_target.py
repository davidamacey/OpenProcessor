"""A new project whose first copy job ended before it ran (canceled while queued, or waited too long) is settled
``failed`` by the project sweep instead of staying ``building``.

Offline: the project list, the live-job read and the status write are fakes; the statement over real rows is in
``tests/db/test_jobs_site_plans.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import combine_runs
from src.services.periodic import project_delete_sweep as sweep
from src.services.projects import lifecycle


if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

NOW = dt.datetime(2026, 12, 21, 12, 0, tzinfo=dt.UTC)
OLD = NOW - dt.timedelta(minutes=10)


def _row(slug: str, status: str, origin: str | None, updated_at: dt.datetime = OLD) -> Any:
    return SimpleNamespace(
        id=uuid.uuid5(uuid.NAMESPACE_URL, slug),
        slug=slug,
        status=status,
        updated_at=updated_at,
        origin=None if origin is None else {'kind': origin},
    )


ROWS = [
    _row('canceled', 'building', 'send'),
    _row('combined', 'building', 'combine'),
    _row('copying', 'building', 'send'),
    _row('just-claimed', 'building', 'send', NOW),
    _row('plain-create', 'building', None),
    _row('done', 'active', 'send'),
]


def test_a_building_project_with_no_live_copy_job_is_settled_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settled: list[tuple[str, bool]] = []

    @contextlib.contextmanager
    def scope(*_a: Any) -> Iterator[None]:
        yield

    live = {uuid.uuid5(uuid.NAMESPACE_URL, 'copying')}

    async def finish(record: Any, *, ok: bool = True) -> None:
        settled.append((record.slug, ok))

    monkeypatch.setattr(sweep, 'Session', lambda _engine: contextlib.nullcontext('session'))
    monkeypatch.setattr(sweep, 'get_sync_engine', lambda: None)
    monkeypatch.setattr(sweep, 'system_actor', scope)
    monkeypatch.setattr(sweep, 'sync_deployment_tx', scope)
    monkeypatch.setattr(sweep.projects_repo, 'list_projects_sync', lambda _s: ROWS)
    monkeypatch.setattr(
        combine_runs, 'has_live_build_job', lambda _s, project: project in live, raising=False
    )
    monkeypatch.setattr(lifecycle, 'finish_building', finish)
    # the sweep of what stopped copy jobs had begun: tests/projects/combine/test_combine_leftovers.py
    monkeypatch.setattr(sweep.copy_leftovers, 'dead_copies', lambda _after: [])
    monkeypatch.setattr(sweep, 'record_from_row', lambda row: row, raising=False)

    report = asyncio.run(sweep.tick(NOW.timestamp()))

    assert settled == [('canceled', False), ('combined', False)]
    assert report.done == ['canceled', 'combined']
