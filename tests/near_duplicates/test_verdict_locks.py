"""Ruling 7 of lane S5: a verdict write locks both members of its pair before it reads the pair's
live verdict, so two concurrent writes on one pair queue up (the race itself is
``test_status_service.py::test_two_concurrent_decides_leave_one_live_verdict``, a db test)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import claims, duplicate_verdicts as verdicts, items, photo_locks, photos
from src.schemas.curation import near_duplicates as wire
from src.services.near_duplicates import status as service


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

pytestmark = pytest.mark.asyncio

A, Z = 'aa' * 16, 'ff' * 16
PROJECT = uuid.uuid4()


class Calls(list[str]):
    def record(self, name: str, result: Any = None) -> Any:
        async def call(*_args: Any, **_kwargs: Any) -> Any:
            self.append(name)
            return result

        return call


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    seen = Calls()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(service, 'project_tx', tx)
    for module, name, result in (
        (photos, 'photo_keys_by_image_id', {A: 1, Z: 2}),
        (photo_locks, 'lock_photos', [1, 2]),
        (items, 'item_keys_by_crop_id', {A: 7, Z: 9}),
        (items, 'lock_items', [7, 9]),
        (verdicts, 'verdicts_of_pair', []),
        (claims, 'append_claims', None),
        (service.pending, 'enqueue_keys', 2),
        (service.member_views, 'cache_keys', {A: 'a' * 12, Z: 'f' * 12}),
    ):
        monkeypatch.setattr(module, name, seen.record(name, result))
    return seen


def _row(level: str) -> verdicts.VerdictRow:
    return verdicts.VerdictRow(
        claim_id=5, verdict_id=uuid.uuid4(), level=level, first=A, second=Z,
        decision='same', actor='api', at=dt.datetime(2026, 11, 20, tzinfo=dt.UTC),
    )  # fmt: skip


@pytest.mark.parametrize(('level', 'lock'), [('image', 'lock_photos'), ('item', 'lock_items')])
async def test_decide_locks_the_pair_before_it_reads_the_live_verdict(
    calls: Calls, monkeypatch: pytest.MonkeyPatch, level: str, lock: str
) -> None:
    monkeypatch.setattr(verdicts, 'find_verdict', calls.record('find_verdict', _row(level)))
    body = wire.NearDupDecisionIn(level=level, a_id=Z, b_id=A, decision='same')
    await service.decide(object(), PROJECT, body)  # type: ignore[arg-type]
    assert calls.index(lock) < calls.index('verdicts_of_pair') < calls.index('append_claims')


@pytest.mark.parametrize(('level', 'keys'), [('image', [1, 2]), ('item', [7, 9])])
async def test_decide_marks_the_pair_pending_by_the_keys_it_locked(
    calls: Calls, monkeypatch: pytest.MonkeyPatch, level: str, keys: list[int]
) -> None:
    monkeypatch.setattr(verdicts, 'find_verdict', calls.record('find_verdict', _row(level)))
    marked: list[tuple[str, list[int]]] = []

    async def enqueue(_s: Any, _p: Any, lv: str, member_keys: Any, _reason: str) -> int:
        marked.append((lv, sorted(member_keys)))
        return 2

    monkeypatch.setattr(service.pending, 'enqueue_keys', enqueue)
    body = wire.NearDupDecisionIn(level=level, a_id=Z, b_id=A, decision='same')
    await service.decide(object(), PROJECT, body)  # type: ignore[arg-type]
    assert marked == [(level, keys)]
    assert sum(c.endswith(('_keys_by_image_id', '_by_crop_id')) for c in calls) == 1


async def test_decide_refuses_a_member_the_project_does_not_hold(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(photo_locks, 'lock_photos', calls.record('lock_photos', [1]))
    body = wire.NearDupDecisionIn(level='image', a_id=Z, b_id=A, decision='same')
    with pytest.raises(RequestRejectedError) as gone:
        await service.decide(object(), PROJECT, body)  # type: ignore[arg-type]
    assert gone.value.status_code == 404
    assert 'append_claims' not in calls


async def test_undecide_reads_the_verdict_again_once_the_pair_is_locked(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = iter([_row('item'), None])

    async def find(*_args: Any, **_kwargs: Any) -> verdicts.VerdictRow | None:
        calls.append('find_verdict')
        return next(reads)

    monkeypatch.setattr(verdicts, 'find_verdict', find)
    with pytest.raises(RequestRejectedError) as gone:
        await service.undecide(object(), PROJECT, uuid.uuid4())  # type: ignore[arg-type]
    assert gone.value.status_code == 404
    assert calls == ['find_verdict', 'item_keys_by_crop_id', 'lock_items', 'find_verdict']
