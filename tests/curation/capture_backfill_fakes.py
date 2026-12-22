"""A job context and a record double for the source_backfill capture and purge steps.

The double keeps the rows the steps read and write (photos, ``photo_capture``, the
``capture_parser`` ledger) and answers the repository calls the steps make by name, so a test sees
the flow, the rows written and what a re-run writes. The statements themselves run in the db tests.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.services.record import person_capture
from src.services.source_backfill import capture, job, location_purge


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Sequence

    import pytest

    from src.db.repos.analysers import LedgerEntry

READER = 5


async def _not_a_library(_session: Any, _project: Any) -> bool:
    return False


async def _no_claims(_session: Any, _keys: Any) -> dict[int, list[Any]]:
    return {}


@dataclass
class CaptureRecord:
    """``photos``: photo key to storage key; ``captures``: photo key to its ``photo_capture`` row
    (every column but ``project_id``); ``ledger``: photo key to its ``capture_parser`` entry."""

    photos: dict[int, str] = field(default_factory=dict)
    captures: dict[int, dict[str, Any]] = field(default_factory=dict)
    ledger: dict[int, LedgerEntry] = field(default_factory=dict)
    capture_writes: int = 0
    pages: list[int] = field(default_factory=list)

    async def get_or_create_analyser(self, _s: Any, **_kw: Any) -> int:
        return READER

    async def photos_needing(
        self, _s: Any, _p: Any, *, kind: str, analyser_id: int, after_photo_key: int, limit: int
    ) -> list[int]:
        assert kind == 'capture_parser'

        def needs(key: int) -> bool:
            entry = self.ledger.get(key)
            return entry is None or entry.analyser_id != analyser_id or entry.state != 'done'

        return [k for k in sorted(self.photos) if k > after_photo_key and needs(k)][:limit]

    async def load_photos(self, _s: Any, _p: Any, keys: Iterable[int]) -> list[Any]:
        return [SimpleNamespace(photo_key=k, storage_key=self.photos[k]) for k in sorted(keys)]

    async def store_states(
        self, _s: Any, _p: Any, *, capture: Sequence[dict[str, Any]] = ()
    ) -> None:
        self.capture_writes += 1
        for row in capture:
            self.captures[row['photo_key']] = dict(row)

    async def record_ledger(self, _s: Any, _p: Any, entries: Sequence[LedgerEntry]) -> int:
        for entry in entries:
            self.ledger[entry.photo_key] = entry
        return len(entries)

    async def photo_page(self, _s: Any, _p: Any, *, after_photo_key: int, limit: int) -> list[int]:
        self.pages.append(limit)
        return [k for k in sorted(self.photos) if k > after_photo_key][:limit]

    async def lock_photos(self, _s: Any, keys: Iterable[int]) -> list[int]:
        return sorted(keys)

    async def is_library(self, _s: Any, _p: Any) -> bool:
        return False

    async def no_rows(self, _s: Any, _keys: Any, *_args: Any) -> int:
        return 0

    async def located_captures(self, _s: Any, keys: Iterable[int]) -> list[dict[str, Any]]:
        return [
            dict(self.captures[k])
            for k in sorted(keys)
            if k in self.captures and self.captures[k]['lat'] is not None
        ]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ('get_or_create_analyser', 'photos_needing', 'load_photos', 'record_ledger'):
            monkeypatch.setattr(capture, name, getattr(self, name))
        for module in (capture, location_purge):
            monkeypatch.setattr(module, 'store_states', self.store_states)
        for name in ('photo_page', 'located_captures', 'lock_photos', 'is_library'):
            monkeypatch.setattr(location_purge, name, getattr(self, name))
        monkeypatch.setattr(person_capture, 'is_library', _not_a_library)
        monkeypatch.setattr(person_capture, 'load_photo_claims', _no_claims)
        monkeypatch.setattr(location_purge.places_repo, 'clear_places', self.no_rows)
        monkeypatch.setattr(location_purge.places_repo, 'strip_towns', self.no_rows)
        monkeypatch.setattr(location_purge.track_places_repo, 'limit_positions', self.no_rows)
        monkeypatch.setattr(location_purge.videos_repo, 'limit_captures', self.no_rows)
        monkeypatch.setattr(location_purge.graph_repo, 'limit_centres', self.no_rows)


class BackfillCtx:
    def __init__(self, steps: list[str], resume_from: dict[str, Any] | None = None):
        self.project_id = 'p'
        self.resume_from = resume_from
        self.params: dict[str, Any] = {'steps': steps}
        self.checkpoints: list[dict[str, Any]] = []
        self.sessions = 0
        self.open = 0

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return False

    def slice_due(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> AsyncIterator[object]:
        self.sessions += 1
        self.open += 1
        try:
            yield object()
        finally:
            self.open -= 1

    async def checkpoint(self, cursor: Any) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *_args: Any, **_kw: Any) -> None:
        return None


def bind_backfill(monkeypatch: pytest.MonkeyPatch, policy: str) -> CaptureRecord:
    """Bind the job to a fake project under ``policy``; the record double, installed."""

    @asynccontextmanager
    async def bound_job_project(ctx: Any) -> AsyncIterator[Any]:
        yield ctx.project_id

    async def location_policy() -> str:
        return policy

    async def stored_policy(*, fresh: bool = False) -> tuple[str, int]:
        return policy, 1

    async def no_wait() -> None:
        return None

    async def recorded(*_args: Any) -> bool:
        return True

    monkeypatch.setattr(job, 'bound_job_project', bound_job_project)
    monkeypatch.setattr(job, 'get_location_policy', location_policy)
    monkeypatch.setattr(job, 'read_location_policy', stored_policy)
    monkeypatch.setattr(job, 'settle', no_wait)
    monkeypatch.setattr(job, 'record_purged', recorded)

    async def project_record(*_args: Any) -> Any:
        return SimpleNamespace(lock_key=1)

    async def no_zips(*_args: Any) -> None:
        return None

    monkeypatch.setattr(job, 'get_by_id', project_record)
    monkeypatch.setattr(job, 'delete_zips', no_zips)
    record = CaptureRecord()
    record.install(monkeypatch)
    return record
