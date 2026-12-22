"""A tightened location policy removes the zips made before it: the purge deletes a library's share and export
zips before it records itself done, so a front that cannot remove them leaves the purge due."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.services.source_backfill import job, location_purge
from tests._fake_args import fake_job_context


PROJECT = uuid.UUID(int=7)


class _Purge:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, front_fails: bool) -> None:
        self.calls: list[tuple[Any, ...]] = []

        async def policy(*_a: Any, **_k: Any) -> tuple[str, int]:
            return 'store_coarse', 4

        async def stored() -> str:
            return 'store_coarse'

        async def nothing(*_a: Any, **_k: Any) -> None:
            return None

        async def walked(*_a: Any) -> location_purge.PageCounts:
            return location_purge.PageCounts(None, 0)

        async def record(_s: Any, project: uuid.UUID, *_a: Any) -> bool:
            self.calls.append(('recorded', project))
            return True

        async def project_record(_s: Any, _p: uuid.UUID) -> Any:
            return SimpleNamespace(lock_key=3)

        def delete(name: str) -> Any:
            async def call(project: uuid.UUID, project_key: int) -> int:
                if front_fails:
                    raise OSError('front down')
                self.calls.append((name, project, project_key))
                return 1

            return call

        monkeypatch.setattr(job, 'read_location_policy', policy)
        monkeypatch.setattr(job, '_stored_policy', stored)
        monkeypatch.setattr(job, 'settle', nothing)
        monkeypatch.setattr(job, '_interrupted', nothing)
        monkeypatch.setattr(job, 'purge_page', walked)
        monkeypatch.setattr(job, 'record_purged', record)
        monkeypatch.setattr(job, 'get_by_id', project_record)
        monkeypatch.setattr(location_purge.share_zip, 'delete_files', delete('share zips'))
        monkeypatch.setattr(location_purge.zip_export, 'delete_files', delete('library zips'))

    def run(self) -> Any:
        ctx = fake_job_context(SimpleNamespace(session=lambda: contextlib.nullcontext()))

        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield None

        cast('Any', ctx).session = session
        return asyncio.run(job._purge(ctx, job._State(), PROJECT))


def test_the_purge_removes_the_librarys_zips_before_it_records_itself_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _Purge(monkeypatch, front_fails=False)

    assert purge.run() is None

    assert purge.calls == [
        ('share zips', PROJECT, 3),
        ('library zips', PROJECT, 3),
        ('recorded', PROJECT),
    ]


def test_a_purge_that_cannot_remove_the_zips_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _Purge(monkeypatch, front_fails=True)

    with pytest.raises(OSError, match='front down'):
        purge.run()

    assert purge.calls == []
