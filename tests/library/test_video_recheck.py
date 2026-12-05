"""An analysed video the analysis would refuse today goes back to waiting, so the next analysis refuses it in
plain words (w28: a clip of no duration was analysed before the facts check existed and still read done). The
statement is in ``tests/db/test_video_plans.py`` (V21b, pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.core.exceptions import RequestRejectedError
from src.db.repos import video_dispatch_reads as reads
from src.domain.video_analysis import (
    ANALYSIS_VERSION,
    MAX_DURATION_S,
    MAX_FRAME_SIDE_PX,
    refusal_from_facts,
)
from src.services.library.video import recheck


@pytest.mark.parametrize(
    ('duration', 'width', 'height', 'word'),
    [
        (0.0, 640, 360, 'video_unreadable'),
        (None, 640, 360, 'video_unreadable'),
        (MAX_DURATION_S + 1, 640, 360, 'video_too_long'),
        (2.0, MAX_FRAME_SIDE_PX + 1, 360, 'video_too_large'),
        (2.0, 360, MAX_FRAME_SIDE_PX + 1, 'video_too_large'),
        (2.0, MAX_FRAME_SIDE_PX, 360, None),
        (float(MAX_DURATION_S), 640, 360, None),
    ],
)
def test_the_facts_decide_the_refusal_without_the_engine(
    duration: float | None, width: int, height: int, word: str | None
) -> None:
    assert refusal_from_facts(duration, width, height) == word


def test_the_statement_selects_by_the_same_limits_the_check_uses() -> None:
    sql = ' '.join(reads.REFUSABLE_DONE_SQL.text.split())
    assert "l.state = 'done'" in sql
    assert 'COALESCE(v.duration_s, 0) <= 0' in sql
    assert 'v.duration_s > :max_duration' in sql
    assert 'greatest(p.width, p.height) > :max_side' in sql
    assert 'ORDER BY l.photo_key LIMIT :n' in sql


@pytest.mark.asyncio
async def test_the_videos_found_go_back_to_pending_a_page_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = {0: [5, 9], 9: [12], 12: []}
    asked: list[int] = []
    written: list[Any] = []

    async def page(_session: Any, _project: Any, after: int, _n: int) -> list[int]:
        asked.append(after)
        return pages[after]

    async def analyser(_session: Any) -> int:
        return 3

    async def record(_session: Any, _project: Any, entries: list[Any]) -> None:
        written.extend(entries)

    monkeypatch.setattr(recheck, 'refusable_done', page)
    monkeypatch.setattr(recheck, 'video_analyser', analyser)
    monkeypatch.setattr(recheck, 'record_ledger', record)
    ctx = FakeJobContext()
    assert await recheck.requeue_refusable(ctx, ctx.project_id, should_stop=lambda: False) == 3
    assert asked == [0, 9, 12]
    assert [(e.photo_key, e.kind, e.state, e.reason) for e in written] == [
        (5, 'video_analysis', 'pending', None),
        (9, 'video_analysis', 'pending', None),
        (12, 'video_analysis', 'pending', None),
    ]


@pytest.mark.asyncio
async def test_a_run_past_its_limit_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def page(*_a: Any) -> list[int]:
        raise AssertionError('read after the limit')

    monkeypatch.setattr(recheck, 'refusable_done', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_refusable(ctx, ctx.project_id, should_stop=lambda: True) == 0


def _refs(*keys: int) -> list[reads.VideoRef]:
    return [reads.VideoRef(k, uuid.UUID(int=k)) for k in keys]


@pytest.fixture
def reset(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """The videos reset in each transaction; the pages the statement is asked for are in ``asked``."""
    sent: list[list[int]] = []

    async def reset_to_pending(_s: Any, _p: Any, lock_key: int, videos: Any) -> None:
        assert lock_key == 9
        sent.append([v.photo_key for v in videos])

    monkeypatch.setattr(recheck, 'reset_to_pending', reset_to_pending)
    return sent


@pytest.mark.asyncio
async def test_videos_an_older_method_analysed_are_sent_back_to_the_start_a_page_at_a_time(
    monkeypatch: pytest.MonkeyPatch, reset: list[list[int]]
) -> None:
    pages = {0: _refs(5, 9), 9: _refs(12), 12: []}
    asked: list[tuple[str, int, int]] = []

    async def page(_s: Any, _p: Any, version: str, after: int, n: int) -> list[reads.VideoRef]:
        asked.append((version, after, n))
        return pages[after]

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, 9, should_stop=lambda: False) == 3
    assert asked == [
        (ANALYSIS_VERSION, 0, 20),
        (ANALYSIS_VERSION, 9, 20),
        (ANALYSIS_VERSION, 12, 20),
    ]
    assert reset == [[5, 9], [12]]


@pytest.mark.asyncio
async def test_a_night_opens_no_more_than_its_share_so_the_videos_stay_searchable(
    monkeypatch: pytest.MonkeyPatch, reset: list[list[int]]
) -> None:
    monkeypatch.setattr(recheck, 'OUTDATED_PER_NIGHT', 5)
    monkeypatch.setattr(recheck, 'OUTDATED_PAGE', 2)
    after_seen: list[int] = []

    async def page(_s: Any, _p: Any, _v: str, after: int, n: int) -> list[reads.VideoRef]:
        after_seen.append(n)
        return _refs(*range(after + 1, after + 1 + n))

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, 9, should_stop=lambda: False) == 5
    assert after_seen == [2, 2, 1]
    assert reset == [[1, 2], [3, 4], [5]]


@pytest.mark.asyncio
async def test_a_run_past_its_limit_opens_no_older_analysis(
    monkeypatch: pytest.MonkeyPatch, reset: list[list[int]]
) -> None:
    async def page(*_a: Any) -> list[reads.VideoRef]:
        raise AssertionError('read after the limit')

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, 9, should_stop=lambda: True) == 0
    assert reset == []


def test_the_outdated_statement_lists_analysed_videos_of_another_method_by_key() -> None:
    sql = ' '.join(reads.OUTDATED_SQL.text.split())
    assert 'v.analysed_at IS NOT NULL' in sql
    assert 'v.analysis_version IS DISTINCT FROM :version' in sql
    assert 'v.photo_key > :after' in sql
    assert 's.trashed_at IS NULL' in sql
    assert 'ORDER BY v.photo_key LIMIT :n' in sql


@pytest.mark.asyncio
async def test_the_check_starts_the_motion_read_as_its_follow_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []

    async def start_after_run(project: Any, run_id: Any) -> bool:
        started.append((project, run_id))
        return True

    monkeypatch.setattr(recheck.motion_photos, 'start_after_run', start_after_run)
    ctx = FakeJobContext()
    assert await recheck.start_motion_read(ctx, ctx.project_id)
    assert started == [(ctx.project_id, ctx.job_id)]


@pytest.mark.asyncio
async def test_a_motion_read_that_cannot_start_does_not_fail_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refused(*_a: Any) -> bool:
        raise RequestRejectedError(503, {'error': 'queue_unavailable'})

    monkeypatch.setattr(recheck.motion_photos, 'start_after_run', refused)
    ctx = FakeJobContext()
    assert not await recheck.start_motion_read(ctx, ctx.project_id)
